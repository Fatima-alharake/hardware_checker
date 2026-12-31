from __future__ import annotations

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from src.api import create_app
from src.config import AppConfig
from src.graph_store import InMemoryGraphStore
from tests.conftest import FakeLLM


def test_root_serves_html_ui() -> None:
    store = InMemoryGraphStore()
    client = TestClient(create_app(config=AppConfig(gemini_api_key=""), store=store))
    res = client.get("/")
    assert res.status_code == 200
    assert "text/html" in res.headers["content-type"]
    assert "Hardware_Checker" in res.text
    assert "/static/app.js" in res.text

    for asset in ("/static/styles.css", "/static/api.js", "/static/graph.js", "/static/app.js"):
        asset_res = client.get(asset)
        assert asset_res.status_code == 200


def test_health_reports_backend_and_gemini_flag() -> None:
    store = InMemoryGraphStore()
    app_no_key = create_app(config=AppConfig(gemini_api_key=""), store=store)
    res = TestClient(app_no_key).get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["backend"] == "memory"
    assert body["gemini_configured"] is False

    app_with_key = create_app(config=AppConfig(gemini_api_key="test-key"), store=store)
    res2 = TestClient(app_with_key).get("/api/health")
    assert res2.status_code == 200
    assert res2.json()["gemini_configured"] is True


def test_get_graph_returns_nodes_edges_conflicts_and_summary() -> None:
    store = InMemoryGraphStore()
    store.merge_subsystem("BOM", "Hardware")
    store.merge_stakeholder("Sarah", "Client PM")
    store.merge_source("spec_v1.txt", "TXT", "2026-10-01", content="BOM <= 180 EUR")
    store.merge_requirement("REQ-01", "Total BOM <= 180 EUR", metric="<= 180 EUR")
    store.merge_requirement("REQ-02", "Include 5G modem (+65 EUR)", metric="215 EUR")
    store.link_belongs_to("Sarah", "BOM")
    store.link_requested("Sarah", "REQ-01")
    store.link_extracted_from("REQ-01", "spec_v1.txt")
    store.link_conflicts_with("REQ-01", "REQ-02", reason="Exceeds BOM cap")

    client = TestClient(create_app(config=AppConfig(gemini_api_key=""), store=store))
    res = client.get("/api/graph")
    assert res.status_code == 200
    body = res.json()

    assert body["backend"] == "memory"
    assert len(body["conflicts"]) == 1
    assert body["conflicts"][0]["reason"] == "Exceeds BOM cap"
    assert body["summary"] == {
        "nodes": 5,
        "edges": 4,
        "requirements": 2,
        "active_requirements": 2,
        "sources": 1,
        "stakeholders": 1,
        "subsystems": 1,
        "conflicts": 1,
    }


def test_ingest_parses_upload_and_persists_to_graph(bom_conflict_llm: FakeLLM) -> None:
    store = InMemoryGraphStore()
    store.merge_requirement("REQ-01", "Total BOM <= 180 EUR", metric="<= 180 EUR")

    client = TestClient(
        create_app(config=AppConfig(gemini_api_key=""), store=store, llm=bom_conflict_llm)
    )
    res = client.post(
        "/api/ingest",
        files={"file": ("change_request.txt", b"Add 5G modem (+65 EUR).", "text/plain")},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["source_title"] == "change_request.txt"
    assert body["requirements_added"] == ["REQ-02"]
    assert len(body["conflicts_detected"]) == 1
    assert body["replacements_detected"] == []

    graph = client.get("/api/graph").json()
    assert graph["summary"]["requirements"] == 2
    assert graph["summary"]["conflicts"] == 1


def test_ingest_rejects_empty_file_and_missing_api_key() -> None:
    store = InMemoryGraphStore()
    client = TestClient(create_app(config=AppConfig(gemini_api_key=""), store=store))

    empty_res = client.post(
        "/api/ingest",
        files={"file": ("empty.txt", b"", "text/plain")},
    )
    assert empty_res.status_code == 400

    no_key_res = client.post(
        "/api/ingest",
        files={"file": ("spec.txt", b"Device weight <= 450g.", "text/plain")},
    )
    assert no_key_res.status_code == 503


def test_resolve_conflict_endpoint() -> None:
    store = InMemoryGraphStore()
    store.merge_requirement("REQ-01", "BOM <= 180 EUR")
    store.merge_requirement("REQ-02", "Add 5G modem")
    store.link_conflicts_with("REQ-01", "REQ-02", reason="Over budget")

    client = TestClient(create_app(config=AppConfig(gemini_api_key=""), store=store))
    res = client.post("/api/conflicts/resolve", json={"req_a": "REQ-01", "req_b": "REQ-02"})
    assert res.status_code == 200
    assert res.json()["status"] == "resolved"

    graph = client.get("/api/graph").json()
    assert graph["summary"]["conflicts"] == 0
    statuses = {n["id"]: n["status"] for n in graph["nodes"] if n["label"] == "Requirement"}
    assert statuses == {"REQ-01": "Active", "REQ-02": "Active"}


def test_delete_requirement_endpoint() -> None:
    store = InMemoryGraphStore()
    store.merge_requirement("REQ-01", "Weight <= 450g")

    client = TestClient(create_app(config=AppConfig(gemini_api_key=""), store=store))
    res = client.delete("/api/requirements/REQ-01")
    assert res.status_code == 200
    assert res.json() == {"status": "deleted", "req_id": "REQ-01"}

    missing = client.delete("/api/requirements/REQ-999")
    assert missing.status_code == 404


def test_clear_graph_endpoint() -> None:
    store = InMemoryGraphStore()
    store.merge_requirement("REQ-01", "Weight <= 450g")
    store.merge_source("spec.txt", "TXT", "2026-10-01")

    client = TestClient(create_app(config=AppConfig(gemini_api_key=""), store=store))
    res = client.post("/api/graph/clear")
    assert res.status_code == 200
    assert res.json() == {"status": "cleared"}

    graph = client.get("/api/graph").json()
    assert graph["summary"]["nodes"] == 0
    assert graph["summary"]["edges"] == 0


def test_query_endpoint_runs_agent_and_validates_config() -> None:
    store = InMemoryGraphStore()
    store.merge_requirement("REQ-01", "Weight <= 450g", metric="<= 450g")

    no_key_client = TestClient(create_app(config=AppConfig(gemini_api_key=""), store=store))
    assert no_key_client.post("/api/query", json={"message": "List requirements"}).status_code == 503
    assert no_key_client.post("/api/query", json={"message": "   "}).status_code == 422

    fake_llm = FakeLLM(
        chat_responses=[
            AIMessage(
                content="",
                tool_calls=[{"id": "c1", "name": "list_requirements", "args": {"active_only": True}}],
            ),
            AIMessage(content="There is 1 active requirement: REQ-01 (<= 450g)."),
        ]
    )
    client = TestClient(create_app(config=AppConfig(gemini_api_key=""), store=store, llm=fake_llm))
    res = client.post(
        "/api/query",
        json={
            "message": "What are the active requirements?",
            "history": [{"role": "user", "content": "Hello"}],
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert "REQ-01" in body["answer"]
    assert body["tool_calls"] == ["list_requirements"]
    assert body["graph_mutated"] is False
