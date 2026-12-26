from __future__ import annotations

from .base import BaseGraphStore, GraphSnapshot
from .memory import InMemoryGraphStore
from .neo4j import Neo4jGraphStore


def create_graph_store(
    uri: str,
    user: str,
    password: str,
    force_memory: bool = False,
) -> tuple[BaseGraphStore, str | None]:
    """Connect to Neo4j or fall back to InMemoryGraphStore. Returns (store, fallback_error)."""
    if force_memory or not uri:
        return InMemoryGraphStore(), None
    try:
        return Neo4jGraphStore(uri=uri, user=user, password=password), None
    except Exception as exc:  # noqa: BLE001
        return InMemoryGraphStore(), str(exc)


__all__ = [
    "BaseGraphStore",
    "GraphSnapshot",
    "InMemoryGraphStore",
    "Neo4jGraphStore",
    "create_graph_store",
]