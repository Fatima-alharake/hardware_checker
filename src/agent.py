"""LangGraph ReAct chat agent for querying and updating the requirements graph."""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool, tool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from src.extractor import ExtractedRequirement, apply_relations, next_req_id
from src.graph_store import BaseGraphStore
from src.llm import extract_text

CHAT_SOURCE_TITLE = "Chat Session"
MUTATING_TOOLS = frozenset(
    {"add_requirement", "update_requirement", "delete_requirement", "resolve_conflict"}
)

SYSTEM_PROMPT = (
    "You are Hardware_Checker, a hardware systems engineering assistant backed by a live "
    "requirements knowledge graph.\n"
    "Rules:\n"
    "- Always inspect the graph with your tools before answering questions about requirements, "
    "conflicts, stakeholders, or subsystems.\n"
    "- When the user asks to add, update, delete a requirement, or resolve a conflict, call "
    "the appropriate tool and report any newly detected conflicts or replacements.\n"
    "- If a tool returns an error (for example, a requirement ID or conflict was not found), "
    "clearly inform the user of the error and do not claim the action succeeded.\n"
    "- Cite exact requirement IDs (e.g. REQ-01) and keep answers concise and technical."
)


def _to_json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False)


def _did_mutate(messages: list[BaseMessage]) -> bool:
    for msg in messages:
        if not isinstance(msg, ToolMessage) or msg.name not in MUTATING_TOOLS:
            continue
        try:
            payload = json.loads(extract_text(msg.content))
        except (ValueError, TypeError):
            continue
        if not isinstance(payload, dict) or "error" in payload:
            continue
        if msg.name == "delete_requirement" and not payload.get("deleted"):
            continue
        return True
    return False


@dataclass
class AgentResponse:
    """Structured response returned by HardwareCheckerAgent.ask()."""

    answer: str
    tool_calls: list[str] = field(default_factory=list)
    graph_mutated: bool = False


class HardwareCheckerAgent:
    """LangGraph-powered chat agent that inspects and updates the requirements graph."""

    def __init__(self, store: BaseGraphStore, llm: Any, max_steps: int = 12) -> None:
        self._store = store
        self._llm = llm
        self._max_steps = max_steps
        self._graph = self._compile_graph()

    def _build_tools(self) -> list[BaseTool]:
        store = self._store
        llm = self._llm

        @tool
        def list_requirements(active_only: bool = True) -> str:
            """List requirements in the graph. Set active_only=False to include replaced ones."""
            reqs = store.get_requirements(active_only=active_only)
            compact = [
                {
                    "id": r.get("id"),
                    "status": r.get("status"),
                    "metric": r.get("metric", ""),
                    "statement": r.get("statement", ""),
                }
                for r in sorted(reqs, key=lambda x: x.get("id", ""))
            ]
            return _to_json(compact)

        @tool
        def get_conflicts() -> str:
            """Return all active CONFLICTS_WITH pairs and their technical reasons."""
            return _to_json(store.get_conflicts())

        @tool
        def get_requirement_context(req_id: str) -> str:
            """Return stakeholders, subsystems, sources, and conflicts for one requirement ID."""
            ctx = store.get_requirement_context(req_id)
            return _to_json(ctx or {"error": f"Requirement '{req_id}' not found."})

        @tool
        def add_requirement(
            statement: str,
            subsystem: str = "General",
            subsystem_domain: str = "Hardware",
            stakeholder: str = "User",
            stakeholder_role: str = "Engineer",
            metric: str = "",
        ) -> str:
            """Add a new requirement to the graph and check it for conflicts or replacements."""
            all_reqs = store.get_requirements(active_only=False)
            existing_active = [r for r in all_reqs if r.get("status") != "Replaced"]
            req_id = next_req_id({r["id"] for r in all_reqs})
            today = dt.date.today().isoformat()
            item = ExtractedRequirement(
                id=req_id,
                statement=statement.strip(),
                metric=metric.strip(),
                subsystem=subsystem.strip() or "General",
                subsystem_domain=subsystem_domain.strip() or "Hardware",
                stakeholder=stakeholder.strip() or "User",
                stakeholder_role=stakeholder_role.strip() or "Engineer",
            )
            with store.batch_session():
                store.merge_source(CHAT_SOURCE_TITLE, "CHAT", today)
                store.merge_subsystem(item.subsystem, domain=item.subsystem_domain)
                store.merge_stakeholder(item.stakeholder, role=item.stakeholder_role)
                store.merge_requirement(item.id, statement=item.statement, metric=item.metric)
                store.link_belongs_to(item.stakeholder, item.subsystem)
                store.link_requested(item.stakeholder, item.id)
                store.link_extracted_from(item.id, CHAT_SOURCE_TITLE)
                conflicts, replacements = apply_relations([item], existing_active, store, llm, today)

            return _to_json({"added": req_id, "conflicts": conflicts, "replacements": replacements})

        @tool
        def update_requirement(req_id: str, new_statement: str, metric: str = "") -> str:
            """Update an existing requirement's statement/metric and re-check for conflicts."""
            ctx = store.get_requirement_context(req_id)
            if not ctx:
                return _to_json({"error": f"Requirement '{req_id}' not found."})

            existing_active = [r for r in store.get_requirements(active_only=True) if r.get("id") != req_id]
            resolved_metric = metric.strip() or ctx["requirement"].get("metric", "")
            item = ExtractedRequirement(
                id=req_id,
                statement=new_statement.strip(),
                metric=resolved_metric,
                subsystem=(ctx.get("subsystems") or ["General"])[0],
                stakeholder=(ctx.get("stakeholders") or ["User"])[0],
            )
            with store.batch_session():
                store.merge_requirement(req_id, statement=item.statement, metric=item.metric)
                conflicts, replacements = apply_relations(
                    [item], existing_active, store, llm, dt.date.today().isoformat()
                )

            return _to_json({"updated": req_id, "conflicts": conflicts, "replacements": replacements})

        @tool
        def delete_requirement(req_id: str) -> str:
            """Delete a requirement from the graph by ID."""
            deleted = store.delete_requirement(req_id)
            if not deleted:
                return _to_json({"deleted": False, "req_id": req_id, "error": f"Requirement '{req_id}' not found."})
            return _to_json({"deleted": True, "req_id": req_id})

        @tool
        def resolve_conflict(req_id_a: str, req_id_b: str) -> str:
            """Mark the conflict between two requirement IDs as resolved."""
            pair = {req_id_a, req_id_b}
            exists = any({c["req_a"], c["req_b"]} == pair for c in store.get_conflicts())
            if not exists:
                return _to_json({"error": f"No active conflict found between '{req_id_a}' and '{req_id_b}'."})
            store.resolve_conflict(req_id_a, req_id_b)
            return _to_json({"resolved": True, "req_a": req_id_a, "req_b": req_id_b})

        return [
            list_requirements,
            get_conflicts,
            get_requirement_context,
            add_requirement,
            update_requirement,
            delete_requirement,
            resolve_conflict,
        ]

    def _compile_graph(self) -> Any:
        tools = self._build_tools()
        bound_llm = self._llm.bind_tools(tools)

        def call_model(state: MessagesState) -> dict[str, list[BaseMessage]]:
            return {"messages": [bound_llm.invoke([SystemMessage(content=SYSTEM_PROMPT), *state["messages"]])]}

        builder = StateGraph(MessagesState)
        builder.add_node("agent", call_model)
        builder.add_node("tools", ToolNode(tools))
        builder.add_edge(START, "agent")
        builder.add_conditional_edges("agent", tools_condition)
        builder.add_edge("tools", "agent")
        return builder.compile()

    def ask(
        self,
        message: str,
        history: list[dict[str, str]] | None = None,
    ) -> AgentResponse:
        """Invoke the compiled LangGraph agent and return the final answer and metadata."""
        messages: list[BaseMessage] = []
        for turn in (history or [])[-10:]:
            content = (turn.get("content") or "").strip()
            if not content:
                continue
            if turn.get("role") == "user":
                messages.append(HumanMessage(content=content))
            elif turn.get("role") == "assistant":
                messages.append(AIMessage(content=content))
        messages.append(HumanMessage(content=message.strip()))

        prior_len = len(messages)
        result = self._graph.invoke({"messages": messages}, config={"recursion_limit": self._max_steps})
        new_messages: list[BaseMessage] = result["messages"][prior_len:]

        called_tools = [m.name for m in new_messages if isinstance(m, ToolMessage) and m.name]
        final_ai = next((m for m in reversed(new_messages) if isinstance(m, AIMessage)), None)
        return AgentResponse(
            answer=extract_text(final_ai.content) if final_ai else "",
            tool_calls=called_tools,
            graph_mutated=_did_mutate(new_messages),
        )
