"""LLM-based requirement extraction and conflict/replacement detection."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.config import AppConfig
from src.graph_store import BaseGraphStore
from src.parsers import ParsedDocument


class ExtractedRequirement(BaseModel):
    """Single hardware requirement extracted from a specification or note."""

    id: str = Field(description="Short requirement ID like REQ-01, REQ-02, etc.")
    statement: str = Field(description="Clear, self-contained requirement statement.")
    metric: str = Field(default="", description="Quantitative target or limit if present (e.g. '<= 12W', '< 450g').")
    subsystem: str = Field(default="General", description="Engineering subsystem (e.g. Power, Thermal, Mechanical, RF, Firmware, Cost).")
    stakeholder: str = Field(default="Engineering", description="Person or team requesting this requirement.")
    stakeholder_role: str = Field(default="Engineer", description="Role of the stakeholder (e.g. Thermal Lead, Client PM).")


class ExtractionResult(BaseModel):
    requirements: list[ExtractedRequirement] = Field(default_factory=list)


class RequirementRelation(BaseModel):
    """Detected conflict or replacement between two requirements."""

    new_req_id: str = Field(description="ID of the newly ingested requirement.")
    existing_req_id: str = Field(description="ID of the existing (or peer) requirement.")
    relation: Literal["CONFLICTS_WITH", "REPLACES"] = Field(
        description=(
            "Use REPLACES when the new requirement explicitly revises/updates an older version "
            "of the same requirement. Use CONFLICTS_WITH when two active requirements contradict "
            "each other across constraints or subsystems."
        )
    )
    reason: str = Field(description="Concise technical explanation of the conflict or replacement.")


class RelationAnalysisResult(BaseModel):
    relations: list[RequirementRelation] = Field(default_factory=list)


@dataclass
class IngestionSummary:
    """Result returned after ingesting a document into the graph store."""

    source_title: str
    requirements_added: list[str] = field(default_factory=list)
    conflicts_detected: list[dict[str, str]] = field(default_factory=list)
    replacements_detected: list[dict[str, str]] = field(default_factory=list)


def build_gemini_llm(config: AppConfig) -> Any:
    """Instantiate the Gemini chat model from AppConfig."""
    if not config.gemini_api_key:
        raise ValueError("GEMINI_API_KEY is required for requirement extraction and conflict detection.")

    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=config.gemini_model,
        google_api_key=config.gemini_api_key,
        temperature=0,
    )


def _chunk_text(text: str, max_chars: int = 12000) -> list[str]:
    """Split long documents on line boundaries so each chunk fits comfortably in one LLM call."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for line in text.splitlines():
        line_len = len(line) + 1
        if current and current_len + line_len > max_chars:
            chunks.append("\n".join(current))
            current = [line]
            current_len = line_len
        else:
            current.append(line)
            current_len += line_len
    if current:
        chunks.append("\n".join(current))
    return chunks


def _next_req_id(used_ids: set[str]) -> str:
    idx = 1
    while f"REQ-{idx:02d}" in used_ids:
        idx += 1
    new_id = f"REQ-{idx:02d}"
    used_ids.add(new_id)
    return new_id


def _extract_chunk(
    chunk: str,
    doc: ParsedDocument,
    structured_llm: Any,
    existing_ids_hint: str,
) -> list[ExtractedRequirement]:
    prompt = (
        "You are a senior hardware systems engineer extracting atomic requirements from a document.\n"
        f"Document title: {doc.title}\n"
        f"Document type: {doc.doc_type}\n"
        f"Document date: {doc.date}\n"
        f"Already-used requirement IDs in the graph: {existing_ids_hint}\n\n"
        "Instructions:\n"
        "- Extract every concrete hardware, software, thermal, power, mechanical, RF, compliance, or cost requirement.\n"
        "- Preserve explicit requirement IDs from the document (e.g. REQ-01). If none are given, assign new sequential IDs not in the already-used list.\n"
        "- Capture any numeric metric/limit in `metric` (e.g. '<= 12W', '< 450g', '<= 180 EUR').\n"
        "- Ignore pure greetings, signatures, or non-requirement chatter.\n\n"
        f"Document text:\n{chunk}"
    )
    result: ExtractionResult = structured_llm.invoke(prompt)
    return result.requirements


def extract_requirements(
    doc: ParsedDocument,
    llm: Any,
    existing_ids: list[str] | None = None,
) -> list[ExtractedRequirement]:
    """Extract structured requirements from a ParsedDocument using an LLM."""
    chunks = _chunk_text(doc.content)
    if not chunks:
        return []

    structured_llm = llm.with_structured_output(ExtractionResult)
    used_ids = set(existing_ids or [])
    existing_ids_hint = ", ".join(sorted(used_ids)) if used_ids else "None"

    if len(chunks) == 1:
        raw_items = _extract_chunk(chunks[0], doc, structured_llm, existing_ids_hint)
    else:
        raw_items = []
        with ThreadPoolExecutor(max_workers=min(4, len(chunks))) as pool:
            futures = [
                pool.submit(_extract_chunk, chunk, doc, structured_llm, existing_ids_hint)
                for chunk in chunks
            ]
            for fut in futures:
                raw_items.extend(fut.result())

    # Ensure unique, clean IDs across chunks and against existing graph nodes
    cleaned: list[ExtractedRequirement] = []
    seen_in_doc: set[str] = set()
    for item in raw_items:
        stmt = item.statement.strip()
        if not stmt:
            continue
        req_id = item.id.strip()
        if not req_id or req_id in seen_in_doc or req_id in used_ids:
            req_id = _next_req_id(used_ids | seen_in_doc)
        seen_in_doc.add(req_id)
        cleaned.append(
            item.model_copy(
                update={
                    "id": req_id,
                    "statement": stmt,
                    "metric": item.metric.strip(),
                    "subsystem": item.subsystem.strip() or "General",
                    "stakeholder": item.stakeholder.strip() or "Engineering",
                    "stakeholder_role": item.stakeholder_role.strip() or "Engineer",
                }
            )
        )
    return cleaned


def analyze_relations(
    new_reqs: list[ExtractedRequirement],
    existing_reqs: list[dict[str, Any]],
    llm: Any,
    doc_date: str = "",
) -> list[RequirementRelation]:
    """Detect CONFLICTS_WITH and REPLACES relationships in one batched LLM call."""
    if not new_reqs or (not existing_reqs and len(new_reqs) < 2):
        return []

    new_lines = "\n".join(
        f"- {r.id} [{r.subsystem}] ({r.stakeholder}): {r.statement}"
        + (f" | metric: {r.metric}" if r.metric else "")
        for r in new_reqs
    )
    existing_lines = (
        "\n".join(
            f"- {r['id']}: {r.get('statement', '')}"
            + (f" | metric: {r['metric']}" if r.get("metric") else "")
            for r in existing_reqs
        )
        or "None"
    )

    prompt = (
        "You are a hardware systems engineering reviewer checking newly added requirements against existing active requirements.\n"
        f"New document date: {doc_date or 'Unknown'}\n\n"
        f"NEW REQUIREMENTS:\n{new_lines}\n\n"
        f"EXISTING ACTIVE REQUIREMENTS:\n{existing_lines}\n\n"
        "Instructions:\n"
        "- Identify pairs where a NEW requirement either:\n"
        "  1. REPLACES an existing requirement (it explicitly updates, revises, or replaces an earlier target for the same constraint).\n"
        "  2. CONFLICTS_WITH an existing requirement (or another new requirement) because both cannot physically, thermally, electrically, or financially be satisfied together.\n"
        "- Only report clear, well-reasoned engineering conflicts or replacements. Do not invent weak or speculative conflicts.\n"
        "- Use exact requirement IDs from the lists above.\n"
    )
    structured_llm = llm.with_structured_output(RelationAnalysisResult)
    result: RelationAnalysisResult = structured_llm.invoke(prompt)
    return result.relations


def ingest_document(
    doc: ParsedDocument,
    store: BaseGraphStore,
    llm: Any,
) -> IngestionSummary:
    """Extract requirements from a document, persist them to the graph, and link conflicts/replacements."""
    existing_active = store.get_requirements(active_only=True)
    existing_all_ids = [r["id"] for r in store.get_requirements(active_only=False)]

    extracted = extract_requirements(doc, llm=llm, existing_ids=existing_all_ids)
    summary = IngestionSummary(source_title=doc.title)

    with store.batch_session():
        store.merge_source(doc.title, doc.doc_type, doc.date, content=doc.content)
        for item in extracted:
            store.merge_subsystem(item.subsystem, domain="Hardware")
            store.merge_stakeholder(item.stakeholder, role=item.stakeholder_role)
            store.merge_requirement(item.id, statement=item.statement, metric=item.metric)
            store.link_belongs_to(item.stakeholder, item.subsystem)
            store.link_requested(item.stakeholder, item.id)
            store.link_extracted_from(item.id, doc.title)
            summary.requirements_added.append(item.id)

        relations = analyze_relations(extracted, existing_active, llm=llm, doc_date=doc.date)
        valid_ids = {r["id"] for r in existing_active} | set(summary.requirements_added)
        replaced_ids: set[str] = set()

        # Apply replacements first so newly-retired requirements don't get marked as active conflicts
        for rel in relations:
            if rel.relation != "REPLACES":
                continue
            if rel.new_req_id == rel.existing_req_id:
                continue
            if rel.new_req_id not in valid_ids or rel.existing_req_id not in valid_ids:
                continue
            store.link_replaces(rel.new_req_id, rel.existing_req_id, reason=rel.reason)
            replaced_ids.add(rel.existing_req_id)
            summary.replacements_detected.append(
                {"new": rel.new_req_id, "old": rel.existing_req_id, "reason": rel.reason}
            )

        for rel in relations:
            if rel.relation != "CONFLICTS_WITH":
                continue
            if rel.new_req_id == rel.existing_req_id:
                continue
            if rel.new_req_id not in valid_ids or rel.existing_req_id not in valid_ids:
                continue
            if rel.new_req_id in replaced_ids or rel.existing_req_id in replaced_ids:
                continue
            store.link_conflicts_with(rel.new_req_id, rel.existing_req_id, reason=rel.reason)
            summary.conflicts_detected.append(
                {"req_a": rel.new_req_id, "req_b": rel.existing_req_id, "reason": rel.reason}
            )

    return summary
