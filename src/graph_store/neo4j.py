"""Neo4j-backed graph store implementation."""
from __future__ import annotations

import os
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

from .base import BaseGraphStore, GraphSnapshot


class Neo4jGraphStore(BaseGraphStore):

    backend_name = "neo4j"

    def __init__(self, uri: str, user: str, password: str) -> None:
        from neo4j import GraphDatabase

        try:
            import certifi

            os.environ.setdefault("SSL_CERT_FILE", certifi.where())
        except ImportError:
            pass

        self._driver = GraphDatabase.driver(uri, auth=(user, password), connection_timeout=5.0)
        self._driver.verify_connectivity()
        self._active_session: Any = None
        self.ensure_constraints()

    def close(self) -> None:
        if self._driver is not None:
            self._driver.close()
            self._driver = None

    @contextmanager
    def batch_session(self) -> Generator[None, None, None]:
        with self._driver.session() as session:
            self._active_session = session
            try:
                yield
            finally:
                self._active_session = None

    def _run_write(self, query: str, **params: Any) -> None:
        if self._active_session is not None:
            self._active_session.run(query, **params).consume()
        else:
            with self._driver.session() as session:
                session.run(query, **params).consume()

    def ensure_constraints(self) -> None:
        constraints = [
            "CREATE CONSTRAINT stakeholder_name IF NOT EXISTS FOR (n:Stakeholder) REQUIRE n.name IS UNIQUE",
            "CREATE CONSTRAINT subsystem_name IF NOT EXISTS FOR (n:Subsystem) REQUIRE n.name IS UNIQUE",
            "CREATE CONSTRAINT requirement_id IF NOT EXISTS FOR (n:Requirement) REQUIRE n.id IS UNIQUE",
            "CREATE CONSTRAINT source_title IF NOT EXISTS FOR (n:Source) REQUIRE n.title IS UNIQUE",
        ]
        with self.batch_session():
            for cypher in constraints:
                self._run_write(cypher)

    def clear_all(self) -> None:
        self._run_write("MATCH (n) DETACH DELETE n")

    def merge_stakeholder(self, name: str, role: str) -> None:
        self._run_write(
            "MERGE (s:Stakeholder {name: $name}) SET s.role = $role",
            name=name,
            role=role,
        )

    def merge_subsystem(self, name: str, domain: str) -> None:
        self._run_write(
            "MERGE (sub:Subsystem {name: $name}) SET sub.domain = $domain",
            name=name,
            domain=domain,
        )

    def merge_requirement(
        self,
        req_id: str,
        statement: str,
        metric: str = "",
        status: str = "Active",
    ) -> None:
        self._run_write(
            """
            MERGE (r:Requirement {id: $id})
            SET r.statement = $statement,
                r.metric = $metric,
                r.status = CASE
                    WHEN r.status = 'Conflict' AND $status = 'Active' THEN 'Conflict'
                    ELSE $status
                END
            """,
            id=req_id,
            statement=statement,
            metric=metric,
            status=status,
        )

    def merge_source(self, title: str, source_type: str, date: str, content: str = "") -> None:
        self._run_write(
            """
            MERGE (src:Source {title: $title})
            SET src.type = $type, src.date = $date, src.content = $content
            """,
            title=title,
            type=source_type,
            date=date,
            content=content,
        )

    def link_belongs_to(self, stakeholder_name: str, subsystem_name: str) -> None:
        self._run_write(
            """
            MATCH (s:Stakeholder {name: $stakeholder}), (sub:Subsystem {name: $subsystem})
            MERGE (s)-[:BELONGS_TO]->(sub)
            """,
            stakeholder=stakeholder_name,
            subsystem=subsystem_name,
        )

    def link_requested(self, stakeholder_name: str, req_id: str) -> None:
        self._run_write(
            """
            MATCH (s:Stakeholder {name: $stakeholder}), (r:Requirement {id: $req_id})
            MERGE (s)-[:REQUESTED]->(r)
            """,
            stakeholder=stakeholder_name,
            req_id=req_id,
        )

    def link_extracted_from(self, req_id: str, source_title: str) -> None:
        self._run_write(
            """
            MATCH (r:Requirement {id: $req_id}), (src:Source {title: $source})
            MERGE (r)-[:EXTRACTED_FROM]->(src)
            """,
            req_id=req_id,
            source=source_title,
        )

    def link_conflicts_with(self, req_id_a: str, req_id_b: str, reason: str = "") -> None:
        if req_id_a == req_id_b:
            return
        a, b = sorted((req_id_a, req_id_b))
        self._run_write(
            """
            MATCH (a:Requirement {id: $a}), (b:Requirement {id: $b})
            MERGE (a)-[c:CONFLICTS_WITH]->(b)
            SET c.reason = $reason, a.status = 'Conflict', b.status = 'Conflict'
            """,
            a=a,
            b=b,
            reason=reason,
        )

    def link_replaces(self, new_req_id: str, old_req_id: str, reason: str = "") -> None:
        if new_req_id == old_req_id:
            return
        self._run_write(
            """
            MATCH (n:Requirement {id: $new_id}), (o:Requirement {id: $old_id})
            MERGE (n)-[s:REPLACES]->(o)
            SET s.reason = $reason, o.status = 'Replaced'
            WITH o
            OPTIONAL MATCH (o)-[c:CONFLICTS_WITH]-(other:Requirement)
            DELETE c
            WITH other WHERE other IS NOT NULL AND other.status <> 'Replaced'
            SET other.status = CASE
                WHEN EXISTS { (other)-[:CONFLICTS_WITH]-(:Requirement) } THEN 'Conflict'
                ELSE 'Active'
            END
            """,
            new_id=new_req_id,
            old_id=old_req_id,
            reason=reason,
        )

    def resolve_conflict(self, req_id_a: str, req_id_b: str) -> None:
        self._run_write(
            """
            MATCH (a:Requirement {id: $a})-[c:CONFLICTS_WITH]-(b:Requirement {id: $b})
            DELETE c
            WITH [a, b] AS pair
            UNWIND pair AS r
            WITH r WHERE r.status <> 'Replaced'
            SET r.status = CASE
                WHEN EXISTS { (r)-[:CONFLICTS_WITH]-(:Requirement) } THEN 'Conflict'
                ELSE 'Active'
            END
            """,
            a=req_id_a,
            b=req_id_b,
        )

    def delete_requirement(self, req_id: str) -> bool:
        with self._driver.session() as session:
            rec = session.run(
                """
                MATCH (r:Requirement {id: $id})
                OPTIONAL MATCH (r)-[:CONFLICTS_WITH]-(other:Requirement)
                WITH r, collect(DISTINCT other) AS neighbors
                DETACH DELETE r
                WITH neighbors
                OPTIONAL MATCH (n:Requirement)
                WHERE n IN neighbors AND n.status <> 'Replaced'
                SET n.status = CASE
                    WHEN EXISTS { (n)-[:CONFLICTS_WITH]-(:Requirement) } THEN 'Conflict'
                    ELSE 'Active'
                END
                RETURN 1 AS deleted
                """,
                id=req_id,
            ).single()
            return rec is not None

    @staticmethod
    def _node_key(labels: list[str], props: dict[str, Any]) -> tuple[str, str]:
        label = labels[0] if labels else "Node"
        ident = props.get("id") or props.get("name") or props.get("title") or "unknown"
        return label, f"{label}:{ident}"

    def get_snapshot(self) -> GraphSnapshot:
        nodes: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []
        with self._driver.session() as session:
            for rec in session.run("MATCH (n) RETURN labels(n) AS labels, properties(n) AS props"):
                label, key = self._node_key(rec["labels"], rec["props"])
                nodes.append({"key": key, "label": label, **rec["props"]})
            for rec in session.run(
                """
                MATCH (a)-[r]->(b)
                RETURN labels(a) AS la, properties(a) AS pa,
                       type(r) AS etype, properties(r) AS rp,
                       labels(b) AS lb, properties(b) AS pb
                """
            ):
                _, src_key = self._node_key(rec["la"], rec["pa"])
                _, tgt_key = self._node_key(rec["lb"], rec["pb"])
                edges.append({"source": src_key, "type": rec["etype"], "target": tgt_key, **rec["rp"]})
        return GraphSnapshot(nodes=nodes, edges=edges, backend=self.backend_name)
