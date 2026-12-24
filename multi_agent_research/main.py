"""Single FastAPI gateway serving the static UI and all /api/* endpoints."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field, field_validator

from agents import CourtOrchestrator, ResearchOrchestrator
from db import DEFAULT_DB_PATH, delete_run, get_run, get_stats, init_db, list_runs, save_run
from ml import FEATURE_NAMES, load_ranker
from retriever import MarkdownRetriever

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "data" / "docs"
MODEL_PATH = BASE_DIR / "models" / "ranker.joblib"
STATIC_INDEX = BASE_DIR / "static" / "index.html"


class ResearchRequest(BaseModel):
    """Validated input schema for POST /api/research."""

    query: str = Field(..., min_length=2, max_length=1000, description="Research question.")
    top_k: int = Field(default=5, ge=1, le=10, description="Max number of cited sources.")
    mode: Literal["court", "research"] = Field(
        default="court",
        description="Orchestration mode: 'court' (ProLawyer + ConLawyer -> Judge, default) or 'research'.",
    )

    @field_validator("query")
    @classmethod
    def validate_non_blank(cls, value: str) -> str:
        stripped = value.strip()
        if len(stripped) < 2:
            raise ValueError("Query must contain at least 2 non-whitespace characters.")
        return stripped


class DocumentCreateRequest(BaseModel):
    """Validated schema for adding or updating a Markdown knowledge base file."""

    filename: str = Field(..., min_length=3, max_length=120)
    content: str = Field(..., min_length=20, max_length=200_000)

    @field_validator("filename")
    @classmethod
    def sanitize_filename(cls, value: str) -> str:
        raw = value.strip()
        if "/" in raw or "\\" in raw or ".." in raw:
            raise ValueError("Filename must not contain path separators or '..'.")
        stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw.removesuffix(".md")).strip("_").lower()
        if not stem:
            raise ValueError("Filename must contain alphanumeric characters.")
        return f"{stem}.md"

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        stripped = value.strip()
        if len(stripped) < 20:
            raise ValueError("Document content must be at least 20 characters.")
        return stripped


def _resolve_doc_path(docs_dir: Path, filename: str) -> Path:
    if "/" in filename or "\\" in filename or ".." in filename or not filename.endswith(".md"):
        raise HTTPException(status_code=400, detail="Invalid Markdown filename.")
    resolved_dir = docs_dir.resolve()
    target = (resolved_dir / filename).resolve()
    if target.parent != resolved_dir:
        raise HTTPException(status_code=400, detail="Invalid document path.")
    return target


def create_app(
    docs_dir: Path = DOCS_DIR,
    model_path: Path = MODEL_PATH,
    db_path: Path = DEFAULT_DB_PATH,
) -> FastAPI:
    """Factory creating the FastAPI app with configurable paths for testing."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        init_db(db_path)
        model: Any = None
        model_error: str | None = None
        try:
            model = load_ranker(model_path)
        except Exception as exc:  # pragma: no cover - defensive startup fallback
            model_error = str(exc)

        retriever = MarkdownRetriever(docs_dir=docs_dir, model=model)
        orchestrator = ResearchOrchestrator(retriever=retriever, max_retries=1)
        court_orchestrator = CourtOrchestrator(retriever=retriever, max_retries=1)

        app.state.db_path = db_path
        app.state.model_path = model_path
        app.state.model_loaded = model is not None
        app.state.model_error = model_error
        app.state.retriever = retriever
        app.state.orchestrator = orchestrator
        app.state.court_orchestrator = court_orchestrator
        yield

    app = FastAPI(
        title="Multi-Agent Research Assistant",
        description="Local Planner-Retriever-Critic research engine with ML ranking and SQLite traces.",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.get("/", include_in_schema=False)
    async def serve_index() -> FileResponse:
        if not STATIC_INDEX.exists():
            raise HTTPException(status_code=404, detail="Frontend index.html not found.")
        return FileResponse(STATIC_INDEX, media_type="text/html")

    @app.get("/favicon.ico", include_in_schema=False)
    async def serve_favicon() -> Response:
        svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
  <rect x="2" y="2" width="60" height="60" rx="2" fill="#010101"/>
  <rect x="8" y="8" width="12" height="12" fill="#D9381E"/>
  <path d="M16 48 V26 L32 39 L48 26 V48" fill="none" stroke="#FFFFFF" stroke-width="4.5" stroke-linecap="square" stroke-linejoin="miter"/>
  <line x1="32" y1="12" x2="54" y2="12" stroke="#C4C7C7" stroke-width="2.5"/>
  <circle cx="52" cy="12" r="3" fill="#D9381E"/>
</svg>"""
        return Response(content=svg, media_type="image/svg+xml")

    @app.get("/api/health")
    async def health_check() -> dict[str, Any]:
        retriever: MarkdownRetriever = app.state.retriever
        return {
            "status": "ok",
            "model_loaded": bool(app.state.model_loaded),
            "model_path": str(app.state.model_path.name),
            "model_error": app.state.model_error,
            "doc_count": len(retriever.doc_summaries),
            "chunk_count": len(retriever.chunks),
            "db_ready": Path(app.state.db_path).exists(),
        }

    @app.get("/api/docs")
    async def list_docs() -> dict[str, Any]:
        retriever: MarkdownRetriever = app.state.retriever
        return {
            "doc_count": len(retriever.doc_summaries),
            "chunk_count": len(retriever.chunks),
            "documents": retriever.doc_summaries,
        }

    @app.get("/api/docs/{filename}")
    async def get_doc(filename: str) -> dict[str, Any]:
        retriever: MarkdownRetriever = app.state.retriever
        target = _resolve_doc_path(retriever.docs_dir, filename)
        if not target.exists():
            raise HTTPException(status_code=404, detail=f"Document '{filename}' not found.")
        chunks = [
            {
                "section": c.section,
                "citation": c.citation,
                "content": c.content,
            }
            for c in retriever.chunks
            if c.filename == filename
        ]
        return {
            "filename": filename,
            "content": target.read_text(encoding="utf-8"),
            "chunk_count": len(chunks),
            "sections": chunks,
        }

    @app.post("/api/docs")
    async def add_doc(payload: DocumentCreateRequest) -> dict[str, Any]:
        retriever: MarkdownRetriever = app.state.retriever
        target = _resolve_doc_path(retriever.docs_dir, payload.filename)
        target.parent.mkdir(parents=True, exist_ok=True)
        content = payload.content
        if "## " not in content:
            title = payload.filename.removesuffix(".md").replace("_", " ").title()
            content = f"# {title}\n\n## Overview\n{content}\n"
        target.write_text(content.rstrip() + "\n", encoding="utf-8")
        total_chunks = retriever.reload()
        return {
            "saved": True,
            "filename": payload.filename,
            "doc_count": len(retriever.doc_summaries),
            "chunk_count": total_chunks,
            "documents": retriever.doc_summaries,
        }

    @app.delete("/api/docs/{filename}")
    async def remove_doc(filename: str) -> dict[str, Any]:
        retriever: MarkdownRetriever = app.state.retriever
        target = _resolve_doc_path(retriever.docs_dir, filename)
        if not target.exists():
            raise HTTPException(status_code=404, detail=f"Document '{filename}' not found.")
        target.unlink()
        total_chunks = retriever.reload()
        return {
            "deleted": True,
            "filename": filename,
            "doc_count": len(retriever.doc_summaries),
            "chunk_count": total_chunks,
        }

    @app.get("/api/model/info")
    async def model_info() -> dict[str, Any]:
        retriever: MarkdownRetriever = app.state.retriever
        model = retriever.model
        weights: dict[str, float] = {}
        intercept = 0.0
        model_type = "HeuristicFallback"
        if model is not None:
            clf = getattr(model, "named_steps", {}).get("classifier", model)
            model_type = type(clf).__name__
            if hasattr(clf, "coef_") and len(clf.coef_) > 0:
                weights = {
                    name: round(float(val), 4)
                    for name, val in zip(FEATURE_NAMES, clf.coef_[0])
                }
            if hasattr(clf, "intercept_") and len(clf.intercept_) > 0:
                intercept = round(float(clf.intercept_[0]), 4)
        return {
            "model_loaded": bool(app.state.model_loaded),
            "model_path": str(app.state.model_path.name),
            "model_type": model_type,
            "features": list(FEATURE_NAMES),
            "weights": weights,
            "intercept": intercept,
        }

    @app.get("/api/stats")
    async def research_stats() -> dict[str, Any]:
        return get_stats(db_path=app.state.db_path)

    @app.post("/api/research")
    async def run_research(payload: ResearchRequest) -> dict[str, Any]:
        engine = (
            app.state.court_orchestrator
            if payload.mode == "court"
            else app.state.orchestrator
        )
        result = engine.run(query=payload.query, top_k=payload.top_k)
        result["created_at"] = datetime.now(timezone.utc).isoformat()
        run_id = save_run(result, db_path=app.state.db_path)
        result["run_id"] = run_id
        result["id"] = run_id
        return result

    @app.get("/api/runs")
    async def get_runs(limit: int = Query(default=25, ge=1, le=100)) -> dict[str, Any]:
        runs = list_runs(limit=limit, db_path=app.state.db_path)
        return {"runs": runs, "count": len(runs)}

    @app.get("/api/runs/{run_id}")
    async def get_run_detail(run_id: str) -> dict[str, Any]:
        run = get_run(run_id=run_id, db_path=app.state.db_path)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        return run

    @app.delete("/api/runs/{run_id}")
    async def remove_run(run_id: str) -> dict[str, Any]:
        deleted = delete_run(run_id=run_id, db_path=app.state.db_path)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        return {"deleted": True, "run_id": run_id}

    return app


app = create_app()
