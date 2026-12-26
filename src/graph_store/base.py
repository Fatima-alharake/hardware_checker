from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any


@dataclass
class GraphSnapshot:
    """Serializable view of the current knowledge graph."""

    nodes: list[dict[str, Any]] = field(default_factory=list)
    edges: list[dict[str, Any]] = field(default_factory=list)
    backend: str = "memory"


class BaseGraphStore(ABC):
    """Common interface and read helpers shared by all graph backends."""

    backend_name: str = "memory"

    def close(self) -> None:
        """Release any open database resources."""

    @contextmanager
    def batch_session(self) -> Generator[None, None, None]:
        """Optional context manager to reuse a session across multiple writes."""
        yield

    @abstractmethod
    def clear_all(self) -> None: ...

    @abstractmethod
    def merge_stakeholder(self, name: str, role: str) -> None: ...

    @abstractmethod
    def merge_subsystem(self, name: str, domain: str) -> None: ...

    @abstractmethod
    def merge_requirement(
        self,
        req_id: str,
        statement: str,
        metric: str = "",
        status: str = "Active",
    ) -> None: ...

    @abstractmethod
    def merge_source(self, title: str, source_type: str, date: str, content: str = "") -> None: ...

    @abstractmethod
    def link_belongs_to(self, stakeholder_name: str, subsystem_name: str) -> None: ...

    @abstractmethod
    def link_requested(self, stakeholder_name: str, req_id: str) -> None: ...

    @abstractmethod
    def link_extracted_from(self, req_id: str, source_title: str) -> None: ...

    @abstractmethod
    def link_conflicts_with(self, req_id_a: str, req_id_b: str, reason: str = "") -> None: ...

    @abstractmethod
    def link_replaces(self, new_req_id: str, old_req_id: str, reason: str = "") -> None: ...

    @abstractmethod
    def resolve_conflict(self, req_id_a: str, req_id_b: str) -> None: ...

    @abstractmethod
    def delete_requirement(self, req_id: str) -> bool: ...

    @abstractmethod
    def get_snapshot(self) -> GraphSnapshot: ...

    # ---- Shared read helpers built on get_snapshot() ----

    def get_requirements(self, active_only: bool = False) -> list[dict[str, Any]]:
        snap = self.get_snapshot()
        reqs = [n for n in snap.nodes if n.get("label") == "Requirement"]
        if active_only:
            reqs = [r for r in reqs if r.get("status") != "Replaced"]
        return reqs

    @staticmethod
    def conflicts_from_snapshot(snap: GraphSnapshot) -> list[dict[str, Any]]:
        nodes_by_key = {n["key"]: n for n in snap.nodes}
        conflicts: list[dict[str, Any]] = []
        for edge in snap.edges:
            if edge.get("type") != "CONFLICTS_WITH":
                continue
            src = nodes_by_key.get(edge["source"], {})
            tgt = nodes_by_key.get(edge["target"], {})
            conflicts.append(
                {
                    "req_a": src.get("id", edge["source"]),
                    "statement_a": src.get("statement", ""),
                    "req_b": tgt.get("id", edge["target"]),
                    "statement_b": tgt.get("statement", ""),
                    "reason": edge.get("reason", ""),
                }
            )
        return conflicts

    def get_conflicts(self) -> list[dict[str, Any]]:
        return self.conflicts_from_snapshot(self.get_snapshot())

    @staticmethod
    def requirement_context_from_snapshot(snap: GraphSnapshot, req_id: str) -> dict[str, Any]:
        req_key = f"Requirement:{req_id}"
        nodes_by_key = {n["key"]: n for n in snap.nodes}
        req_node = nodes_by_key.get(req_key)
        if not req_node:
            return {}

        stakeholders: list[str] = []
        subsystems: list[str] = []
        sources: list[str] = []
        conflicts: list[dict[str, str]] = []
        replaces: list[str] = []

        for edge in snap.edges:
            etype = edge.get("type")
            src, tgt = edge["source"], edge["target"]
            if etype == "REQUESTED" and tgt == req_key:
                st_node = nodes_by_key.get(src, {})
                if name := st_node.get("name"):
                    stakeholders.append(name)
            elif etype == "EXTRACTED_FROM" and src == req_key:
                src_node = nodes_by_key.get(tgt, {})
                if title := src_node.get("title"):
                    sources.append(title)
            elif etype == "CONFLICTS_WITH" and (src == req_key or tgt == req_key):
                other_key = tgt if src == req_key else src
                other = nodes_by_key.get(other_key, {})
                conflicts.append(
                    {
                        "id": other.get("id", other_key),
                        "statement": other.get("statement", ""),
                        "reason": edge.get("reason", ""),
                    }
                )
            elif etype == "REPLACES" and src == req_key:
                old = nodes_by_key.get(tgt, {})
                if old_id := old.get("id"):
                    replaces.append(old_id)

        stakeholder_keys = {f"Stakeholder:{s}" for s in stakeholders}
        if stakeholder_keys:
            for edge in snap.edges:
                if edge.get("type") == "BELONGS_TO" and edge["source"] in stakeholder_keys:
                    sub = nodes_by_key.get(edge["target"], {})
                    if sub_name := sub.get("name"):
                        subsystems.append(sub_name)

        return {
            "requirement": req_node,
            "stakeholders": sorted(set(stakeholders)),
            "subsystems": sorted(set(subsystems)),
            "sources": sorted(set(sources)),
            "conflicts": conflicts,
            "replaces": sorted(set(replaces)),
        }

    def get_requirement_context(self, req_id: str) -> dict[str, Any]:
        return self.requirement_context_from_snapshot(self.get_snapshot(), req_id)

