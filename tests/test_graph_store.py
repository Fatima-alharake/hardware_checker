from __future__ import annotations

from src.graph_store import InMemoryGraphStore, create_graph_store


def test_merge_and_context_roundtrip() -> None:
    store = InMemoryGraphStore()
    store.merge_subsystem("Thermal", "Hardware")
    store.merge_stakeholder("Elena", "Thermal Lead")
    store.merge_source("spec_v1.pdf", "PDF", "2026-10-01")
    store.merge_requirement("REQ-01", "Surface temperature <= 65C", metric="65C")

    store.link_belongs_to("Elena", "Thermal")
    store.link_requested("Elena", "REQ-01")
    store.link_extracted_from("REQ-01", "spec_v1.pdf")

    ctx = store.get_requirement_context("REQ-01")
    assert ctx["requirement"]["status"] == "Active"
    assert ctx["stakeholders"] == ["Elena"]
    assert ctx["subsystems"] == ["Thermal"]
    assert ctx["sources"] == ["spec_v1.pdf"]


def test_conflict_and_resolve_updates_status() -> None:
    store = InMemoryGraphStore()
    store.merge_requirement("REQ-01", "BOM <= 180 EUR", metric="180 EUR")
    store.merge_requirement("REQ-02", "Include 5G modem (+65 EUR on 150 EUR base)")
    store.link_conflicts_with("REQ-01", "REQ-02", reason="Total BOM 215 EUR exceeds 180 EUR")

    conflicts = store.get_conflicts()
    assert len(conflicts) == 1
    assert conflicts[0]["reason"] == "Total BOM 215 EUR exceeds 180 EUR"

    reqs = {r["id"]: r["status"] for r in store.get_requirements()}
    assert reqs == {"REQ-01": "Conflict", "REQ-02": "Conflict"}

    store.resolve_conflict("REQ-01", "REQ-02")
    assert store.get_conflicts() == []
    reqs = {r["id"]: r["status"] for r in store.get_requirements()}
    assert reqs == {"REQ-01": "Active", "REQ-02": "Active"}


def test_replaces_marks_old_requirement_and_clears_old_conflicts() -> None:
    store = InMemoryGraphStore()
    store.merge_requirement("REQ-01", "Battery life >= 8h")
    store.merge_requirement("REQ-02", "Weight < 200g")
    store.link_conflicts_with("REQ-01", "REQ-02", reason="Cell mass")

    store.merge_requirement("REQ-03", "Battery life >= 12h")
    store.link_replaces("REQ-03", "REQ-01", reason="Updated in Spec v2")

    all_reqs = {r["id"]: r["status"] for r in store.get_requirements()}
    assert all_reqs["REQ-01"] == "Replaced"
    assert all_reqs["REQ-02"] == "Active"
    assert all_reqs["REQ-03"] == "Active"

    active_ids = {r["id"] for r in store.get_requirements(active_only=True)}
    assert active_ids == {"REQ-02", "REQ-03"}


def test_delete_requirement_cleans_up_neighbor_status() -> None:
    store = InMemoryGraphStore()
    store.merge_requirement("REQ-01", "Max 12W")
    store.merge_requirement("REQ-02", "20W transmitter")
    store.link_conflicts_with("REQ-01", "REQ-02", reason="Power budget exceeded")

    assert store.delete_requirement("REQ-02") is True
    assert store.delete_requirement("REQ-999") is False
    reqs = {r["id"]: r["status"] for r in store.get_requirements()}
    assert reqs == {"REQ-01": "Active"}


def test_factory_force_memory() -> None:
    store, err = create_graph_store("bolt://localhost:7687", "neo4j", "pw", force_memory=True)
    assert isinstance(store, InMemoryGraphStore)
    assert err is None