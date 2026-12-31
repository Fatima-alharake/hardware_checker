from __future__ import annotations

from langchain_core.messages import AIMessage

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
                            "subsystem": "Mechanical",
                            "stakeholder": "PM",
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
