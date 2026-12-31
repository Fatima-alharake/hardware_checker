"""FastAPI backend for Hardware_Checker graph management and document ingestion."""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints

from src.agent import HardwareCheckerAgent
from src.config import AppConfig
from src.extractor import ingest_document
from src.graph_store import BaseGraphStore, create_graph_store
from src.llm import build_gemini_llm
from src.parsers import parse_bytes

STATIC_DIR = Path(__file__).resolve().parent / "static"
NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class ResolveConflictRequest(BaseModel):
    req_a: NonEmptyStr = Field(description="First requirement ID in the conflict pair.")
    req_b: NonEmptyStr = Field(description="Second requirement ID in the conflict pair.")


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: NonEmptyStr


class QueryRequest(BaseModel):
    message: NonEmptyStr = Field(description="User question or graph update instruction.")
    history: list[ChatMessage] = Field(default_factory=list)


def create_app(
    config: AppConfig | None = None,
    store: BaseGraphStore | None = None,
    llm: Any | None = None,
) -> FastAPI:
    """Build and configure the FastAPI application."""
    cfg = config or AppConfig()
    owns_store = store is None
    state: dict[str, Any] = {
        "store": store,
        "fallback_error": None,
        "llm": llm,
        "agent": None,
    }

    def get_store() -> BaseGraphStore:
        if state["store"] is None:
            created, err = create_graph_store(
                uri=cfg.neo4j_uri,
                user=cfg.neo4j_user,
                password=cfg.neo4j_password,
            )
            state["store"] = created
            state["fallback_error"] = err
        return state["store"]

    def get_llm() -> Any:
        if state["llm"] is None:
            try:
                state["llm"] = build_gemini_llm(cfg)
            except ValueError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
        return state["llm"]

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        if owns_store and state["store"] is not None:
            state["store"].close()

    app = FastAPI(title="Hardware_Checker API", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def serve_ui() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        graph_store = get_store()
        return {
            "status": "ok",
            "backend": graph_store.backend_name,
            "fallback_error": state["fallback_error"],
            "gemini_configured": bool(cfg.gemini_api_key),
            "gemini_model": cfg.gemini_model,
        }

    @app.get("/api/graph")
    def get_graph() -> dict[str, Any]:
        graph_store = get_store()
        snap = graph_store.get_snapshot()
        conflicts = BaseGraphStore.conflicts_from_snapshot(snap)

        requirements = [n for n in snap.nodes if n.get("label") == "Requirement"]
        active_requirements = [r for r in requirements if r.get("status") != "Replaced"]

        return {
            "backend": snap.backend,
            "nodes": snap.nodes,
            "edges": snap.edges,
            "conflicts": conflicts,
            "summary": {
                "nodes": len(snap.nodes),
                "edges": len(snap.edges),
                "requirements": len(requirements),
                "active_requirements": len(active_requirements),
                "sources": sum(1 for n in snap.nodes if n.get("label") == "Source"),
                "stakeholders": sum(1 for n in snap.nodes if n.get("label") == "Stakeholder"),
                "subsystems": sum(1 for n in snap.nodes if n.get("label") == "Subsystem"),
                "conflicts": len(conflicts),
            },
        }

    @app.post("/api/ingest")
    async def ingest(file: Annotated[UploadFile, File()]) -> dict[str, Any]:
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        filename = file.filename or "upload.txt"
        doc = parse_bytes(data, filename)
        if not doc.content:
            raise HTTPException(status_code=400, detail=f"No readable text found in '{filename}'.")

        summary = ingest_document(doc, store=get_store(), llm=get_llm())
        return asdict(summary)

    @app.post("/api/conflicts/resolve")
    def resolve_conflict(payload: ResolveConflictRequest) -> dict[str, str]:
        get_store().resolve_conflict(payload.req_a, payload.req_b)
        return {"status": "resolved", "req_a": payload.req_a, "req_b": payload.req_b}

    @app.delete("/api/requirements/{req_id}")
    def delete_requirement(req_id: str) -> dict[str, str]:
        if not get_store().delete_requirement(req_id):
            raise HTTPException(status_code=404, detail=f"Requirement '{req_id}' not found.")
        return {"status": "deleted", "req_id": req_id}

    @app.post("/api/graph/clear")
    def clear_graph() -> dict[str, str]:
        get_store().clear_all()
        return {"status": "cleared"}

    def get_agent() -> HardwareCheckerAgent:
        if state["agent"] is None:
            state["agent"] = HardwareCheckerAgent(store=get_store(), llm=get_llm())
        return state["agent"]

    @app.post("/api/query")
    def query_agent(payload: QueryRequest) -> dict[str, Any]:
        history = [m.model_dump() for m in payload.history]
        result = get_agent().ask(payload.message, history=history)
        return asdict(result)

    return app


app = create_app()
