from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from src.agent import HardwareCheckerAgent
from src.extractor import RelationAnalysisResult, RequirementRelation
from src.graph_store import InMemoryGraphStore
from tests.conftest import FakeLLM


def test_agent_runs_read_tools() -> None:
    store = InMemoryGraphStore()
    store.merge_requirement("REQ-01", "Total BOM <= 180 EUR", metric="<= 180 EUR")
    store.merge_requirement("REQ-02", "Include 5G modem (+65 EUR on 150 EUR base)")
    store.link_conflicts_with("REQ-01", "REQ-02", reason="Exceeds BOM budget")

    llm = FakeLLM(
        chat_responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "c1", "name": "get_conflicts", "args": {}},
                    {"id": "c2", "name": "get_requirement_context", "args": {"req_id": "REQ-01"}},
                ],
            ),
            AIMessage(content="REQ-01 and REQ-02 conflict because the 5G modem exceeds the 180 EUR BOM."),
        ]
    )

    result = HardwareCheckerAgent(store=store, llm=llm).ask("Can we ship 5G under 180 EUR?")
    assert "REQ-01" in result.answer
    assert result.tool_calls == ["get_conflicts", "get_requirement_context"]
    assert result.graph_mutated is False


def test_agent_add_requirement_mutates_graph_and_links_conflict() -> None:
    store = InMemoryGraphStore()
    store.merge_requirement("REQ-01", "Fanless passive cooling <= 65C", metric="<= 65C")

    llm = FakeLLM(
        responses={
            RelationAnalysisResult: [
                RelationAnalysisResult(
                    relations=[
                        RequirementRelation(
                            new_req_id="REQ-02",
                            existing_req_id="REQ-01",
                            relation="CONFLICTS_WITH",
                            reason="IP69K sealed enclosure traps heat above 65C.",
                        )
                    ]
                )
            ]
        },
        chat_responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "c1",
                        "name": "add_requirement",
                        "args": {
                            "statement": "Device must operate in IP69K washdown environments.",
                            "subsystem": "Enclosure",
                            "subsystem_domain": "Mechanical",
                            "stakeholder": "Sarah",
                            "stakeholder_role": "Product Manager",
                            "metric": "IP69K",
                        },
                    }
                ],
            ),
            AIMessage(content="Added REQ-02 and flagged a thermal conflict with REQ-01."),
        ],
    )

    result = HardwareCheckerAgent(store=store, llm=llm).ask(
        "Add requirement: Device must operate in IP69K washdown environments."
    )
    assert result.graph_mutated is True
    assert result.tool_calls == ["add_requirement"]
    assert len(store.get_requirements()) == 2
    assert len(store.get_conflicts()) == 1
    nodes = store.get_snapshot().nodes
    stakeholders = [n for n in nodes if n["label"] == "Stakeholder"]
    subsystems = [n for n in nodes if n["label"] == "Subsystem"]
    assert stakeholders == [{"key": "Stakeholder:Sarah", "label": "Stakeholder", "name": "Sarah", "role": "Product Manager"}]
    assert subsystems == [{"key": "Subsystem:Enclosure", "label": "Subsystem", "name": "Enclosure", "domain": "Mechanical"}]


def test_agent_resolve_and_delete_tools() -> None:
    store = InMemoryGraphStore()
    store.merge_requirement("REQ-01", "Max 12W")
    store.merge_requirement("REQ-02", "20W radio")
    store.link_conflicts_with("REQ-01", "REQ-02", reason="Over power budget")

    llm = FakeLLM(
        chat_responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "c1", "name": "resolve_conflict", "args": {"req_id_a": "REQ-01", "req_id_b": "REQ-02"}},
                    {"id": "c2", "name": "delete_requirement", "args": {"req_id": "REQ-02"}},
                ],
            ),
            AIMessage(content="Resolved conflict and deleted REQ-02."),
        ]
    )

    result = HardwareCheckerAgent(store=store, llm=llm).ask("Resolve and remove REQ-02")
    assert result.graph_mutated is True
    assert store.get_conflicts() == []
    assert [r["id"] for r in store.get_requirements()] == ["REQ-01"]


def test_agent_update_requirement_preserves_existing_metric() -> None:
    store = InMemoryGraphStore()
    store.merge_requirement("REQ-01", "Total BOM <= 180 EUR", metric="<= 180 EUR")

    llm = FakeLLM(
        chat_responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "c1",
                        "name": "update_requirement",
                        "args": {"req_id": "REQ-01", "new_statement": "Total BOM <= 180 EUR excluding packaging"},
                    }
                ],
            ),
            AIMessage(content="Updated REQ-01."),
        ]
    )

    result = HardwareCheckerAgent(store=store, llm=llm).ask("Clarify REQ-01 excludes packaging")
    assert result.graph_mutated is True
    req = store.get_requirement_context("REQ-01")["requirement"]
    assert req["statement"] == "Total BOM <= 180 EUR excluding packaging"
    assert req["metric"] == "<= 180 EUR"


@pytest.mark.parametrize(
    ("tool_name", "tool_args", "expected_error_substr"),
    [
        ("update_requirement", {"req_id": "REQ-99", "new_statement": "Max 5W"}, "REQ-99"),
        ("delete_requirement", {"req_id": "REQ-99"}, "REQ-99"),
        ("resolve_conflict", {"req_id_a": "REQ-01", "req_id_b": "REQ-02"}, "No active conflict"),
    ],
)
def test_agent_invalid_mutations_return_tool_error_and_do_not_mutate(
    tool_name: str,
    tool_args: dict[str, str],
    expected_error_substr: str,
) -> None:
    store = InMemoryGraphStore()
    store.merge_requirement("REQ-01", "Total BOM <= 180 EUR", metric="<= 180 EUR")
    store.merge_requirement("REQ-02", "Weight < 450g", metric="< 450g")

    llm = FakeLLM(
        chat_responses=[
            AIMessage(content="", tool_calls=[{"id": "c1", "name": tool_name, "args": tool_args}]),
            AIMessage(content="Could not complete the requested change."),
        ]
    )

    result = HardwareCheckerAgent(store=store, llm=llm).ask(f"Run {tool_name}")

    assert result.graph_mutated is False
    assert result.tool_calls == [tool_name]
    assert [r["id"] for r in store.get_requirements()] == ["REQ-01", "REQ-02"]

    # Verify the actual ToolMessage fed back to the LLM contains an error payload
    tool_msgs = [m for m in llm.seen_messages[-1] if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1
    payload = json.loads(tool_msgs[0].content)
    assert "error" in payload
    assert expected_error_substr in payload["error"]
