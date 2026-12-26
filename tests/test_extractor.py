from __future__ import annotations

from typing import Any

import pytest

from src.config import AppConfig
from src.extractor import (
    ExtractedRequirement,
    ExtractionResult,
    RelationAnalysisResult,
    RequirementRelation,
    build_gemini_llm,
    ingest_document,
)
from src.graph_store import InMemoryGraphStore
from src.parsers import ParsedDocument


class _FakeStructuredLLM:
    def __init__(self, schema: type, responses: dict[type, list[Any]]) -> None:
        self._schema = schema
        self._responses = responses

    def invoke(self, prompt: str) -> Any:
        queue = self._responses.get(self._schema, [])
        if not queue:
            return self._schema()
        return queue.pop(0)


class _FakeLLM:
    def __init__(self, responses: dict[type, list[Any]]) -> None:
        self._responses = {k: list(v) for k, v in responses.items()}

    def with_structured_output(self, schema: type) -> _FakeStructuredLLM:
        return _FakeStructuredLLM(schema, self._responses)


def test_build_gemini_llm_requires_api_key() -> None:
    cfg = AppConfig(gemini_api_key="")
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        build_gemini_llm(cfg)


def test_ingest_document_extracts_and_detects_conflict() -> None:
    store = InMemoryGraphStore()
    store.merge_requirement("REQ-01", "Total BOM cost <= 180 EUR", metric="<= 180 EUR")

    fake_llm = _FakeLLM(
        {
            ExtractionResult: [
                ExtractionResult(
                    requirements=[
                        ExtractedRequirement(
                            id="REQ-02",
                            statement="Integrate 5G modem adding 65 EUR to 150 EUR base BOM",
                            metric="215 EUR",
                            subsystem="RF",
                            stakeholder="Sarah",
                            stakeholder_role="Client PM",
                        )
                    ]
                )
            ],
            RelationAnalysisResult: [
                RelationAnalysisResult(
                    relations=[
                        RequirementRelation(
                            new_req_id="REQ-02",
                            existing_req_id="REQ-01",
                            relation="CONFLICTS_WITH",
                            reason="215 EUR BOM exceeds 180 EUR budget.",
                        )
                    ]
                )
            ],
        }
    )

    doc = ParsedDocument(
        title="client_request.txt",
        doc_type="TXT",
        date="2026-10-12",
        content="Add 5G modem (+65 EUR on 150 EUR base).",
    )
    summary = ingest_document(doc, store=store, llm=fake_llm)

    assert summary.requirements_added == ["REQ-02"]
    assert len(summary.conflicts_detected) == 1
    assert summary.replacements_detected == []

    conflicts = store.get_conflicts()
    assert len(conflicts) == 1
    assert conflicts[0]["reason"] == "215 EUR BOM exceeds 180 EUR budget."

    ctx = store.get_requirement_context("REQ-02")
    assert ctx["stakeholders"] == ["Sarah"]
    assert ctx["subsystems"] == ["RF"]
    assert ctx["sources"] == ["client_request.txt"]


def test_ingest_document_handles_replacement_and_ignores_hallucinated_ids() -> None:
    store = InMemoryGraphStore()
    store.merge_requirement("REQ-01", "Battery life >= 8 hours", metric=">= 8h")

    fake_llm = _FakeLLM(
        {
            ExtractionResult: [
                ExtractionResult(
                    requirements=[
                        ExtractedRequirement(
                            id="REQ-02",
                            statement="Update battery life target to >= 12 hours",
                            metric=">= 12h",
                            subsystem="Power",
                            stakeholder="Marcus",
                            stakeholder_role="Power Lead",
                        )
                    ]
                )
            ],
            RelationAnalysisResult: [
                RelationAnalysisResult(
                    relations=[
                        RequirementRelation(
                            new_req_id="REQ-02",
                            existing_req_id="REQ-01",
                            relation="REPLACES",
                            reason="Spec v2 increases battery target from 8h to 12h.",
                        ),
                        # Should be ignored because REQ-999 does not exist
                        RequirementRelation(
                            new_req_id="REQ-02",
                            existing_req_id="REQ-999",
                            relation="CONFLICTS_WITH",
                            reason="Hallucinated ID",
                        ),
                    ]
                )
            ],
        }
    )

    doc = ParsedDocument(
        title="spec_v2.pdf",
        doc_type="PDF",
        date="2026-11-01",
        content="Battery life requirement updated to >= 12 hours.",
    )
    summary = ingest_document(doc, store=store, llm=fake_llm)

    assert summary.requirements_added == ["REQ-02"]
    assert len(summary.replacements_detected) == 1
    assert summary.conflicts_detected == []

    statuses = {r["id"]: r["status"] for r in store.get_requirements()}
    assert statuses == {"REQ-01": "Replaced", "REQ-02": "Active"}
