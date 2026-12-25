
from __future__ import annotations

from typing import Any

from .base import BaseGraphStore, GraphSnapshot


class InMemoryGraphStore(BaseGraphStore):
    """Lightweight in-memory graph store for tests and offline fallback."""

    backend_name = "memory"

    def __init__(self) -> None:
        self._nodes: dict[str, dict[str, Any]] = {}
        self._edges: dict[tuple[str, str, str], dict[str, Any]] = {}

    def clear_all(self) -> None:
        self._nodes.clear()
        self._edges.clear()

    def merge_stakeholder(self, name: str, role: str) -> None:
        key = f"Stakeholder:{name}"
        self._nodes[key] = {"key": key, "label": "Stakeholder", "name": name, "role": role}

    def merge_subsystem(self, name: str, domain: str) -> None:
        key = f"Subsystem:{name}"
        self._nodes[key] = {"key": key, "label": "Subsystem", "name": name, "domain": domain}

    def merge_requirement(
        self,
        req_id: str,
        statement: str,
        metric: str = "",
        status: str = "Active",
    ) -> None:
        key = f"Requirement:{req_id}"
        existing = self._nodes.get(key)
        resolved_status = status
        if existing and existing.get("status") == "Conflict" and status == "Active":
            resolved_status = "Conflict"
        self._nodes[key] = {
            "key": key,
            "label": "Requirement",
            "id": req_id,
            "statement": statement,
            "metric": metric,
            "status": resolved_status,
        }

    def merge_source(self, title: str, source_type: str, date: str, content: str = "") -> None:
        key = f"Source:{title}"
        self._nodes[key] = {
            "key": key,
            "label": "Source",
            "title": title,
            "type": source_type,
            "date": date,
            "content": content,
        }

    def _add_edge(self, src: str, etype: str, tgt: str, **props: Any) -> None:
        self._edges[(src, etype, tgt)] = {"source": src, "type": etype, "target": tgt, **props}

    def link_belongs_to(self, stakeholder_name: str, subsystem_name: str) -> None:
        self._add_edge(f"Stakeholder:{stakeholder_name}", "BELONGS_TO", f"Subsystem:{subsystem_name}")

    def link_requested(self, stakeholder_name: str, req_id: str) -> None:
        self._add_edge(f"Stakeholder:{stakeholder_name}", "REQUESTED", f"Requirement:{req_id}")

    def link_extracted_from(self, req_id: str, source_title: str) -> None:
        self._add_edge(f"Requirement:{req_id}", "EXTRACTED_FROM", f"Source:{source_title}")

    def link_conflicts_with(self, req_id_a: str, req_id_b: str, reason: str = "") -> None:
        if req_id_a == req_id_b:
            return
        a, b = sorted((req_id_a, req_id_b))
        key_a, key_b = f"Requirement:{a}", f"Requirement:{b}"
        self._add_edge(key_a, "CONFLICTS_WITH", key_b, reason=reason)
        for k in (key_a, key_b):
            if k in self._nodes:
                self._nodes[k]["status"] = "Conflict"

    def _refresh_conflict_status(self, req_key: str) -> None:
        node = self._nodes.get(req_key)
        if not node or node.get("status") == "Replaced":
            return
        still_conflicted = any(
            etype == "CONFLICTS_WITH" and (src == req_key or tgt == req_key)
            for (src, etype, tgt) in self._edges
        )
        node["status"] = "Conflict" if still_conflicted else "Active"

    def _remove_edges(self, req_key: str, only_conflicts: bool = False) -> None:
        neighbors: set[str] = set()
        for edge_key in list(self._edges):
            src, etype, tgt = edge_key
            if src != req_key and tgt != req_key:
                continue
            if only_conflicts and etype != "CONFLICTS_WITH":
                continue
            if etype == "CONFLICTS_WITH":
                neighbors.add(tgt if src == req_key else src)
            del self._edges[edge_key]
        for neighbor in neighbors:
            self._refresh_conflict_status(neighbor)

    def link_replaces(self, new_req_id: str, old_req_id: str, reason: str = "") -> None:
        if new_req_id == old_req_id:
            return
        new_key, old_key = f"Requirement:{new_req_id}", f"Requirement:{old_req_id}"
        self._add_edge(new_key, "REPLACES", old_key, reason=reason)
        if old_key in self._nodes:
            self._nodes[old_key]["status"] = "Replaced"
        self._remove_edges(old_key, only_conflicts=True)

    def resolve_conflict(self, req_id_a: str, req_id_b: str) -> None:
        a, b = sorted((req_id_a, req_id_b))
        key_a, key_b = f"Requirement:{a}", f"Requirement:{b}"
        self._edges.pop((key_a, "CONFLICTS_WITH", key_b), None)
        self._refresh_conflict_status(key_a)
        self._refresh_conflict_status(key_b)

    def delete_requirement(self, req_id: str) -> bool:
        req_key = f"Requirement:{req_id}"
        if req_key not in self._nodes:
            return False
        del self._nodes[req_key]
        self._remove_edges(req_key)
        return True

    def get_snapshot(self) -> GraphSnapshot:
        return GraphSnapshot(
            nodes=[dict(n) for n in self._nodes.values()],
            edges=[dict(e) for e in self._edges.values()],
            backend=self.backend_name,
        )
