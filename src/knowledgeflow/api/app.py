"""FastAPI service: upload documents, list/delete them, ask questions."""

from __future__ import annotations

import logging
import secrets
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from pydantic import BaseModel, Field

from .. import __version__
from ..config import Settings
from ..ingestion.loaders import UnsupportedFileType
from ..pipeline import KnowledgeFlow, PipelineConfig

log = logging.getLogger(__name__)


class Turn(BaseModel):
    question: str
    answer: str


class QueryRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    history: list[Turn] = Field(default_factory=list, max_length=10)
    top_k: int = Field(default=5, ge=1, le=20)
    adaptive: bool = True
    rerank: bool = True
    compress: bool = True
    verify: bool = True


def create_app(settings: Settings | None = None, flow: KnowledgeFlow | None = None) -> FastAPI:
    settings = settings or (flow.settings if flow else Settings.from_env())
    state: dict[str, KnowledgeFlow] = {}
    if flow:
        state["flow"] = flow

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if "flow" not in state:
            built = KnowledgeFlow(settings)
            loaded = built.index.load()
            log.info(
                "KnowledgeFlow ready: %d chunks loaded, embedder=%s, reranker=%s, llm=%s",
                loaded,
                built.index.embedder.name,
                built.reranker.name,
                built.llm.name if built.llm else "extractive",
            )
            state["flow"] = built
        yield

    app = FastAPI(
        title="KnowledgeFlow",
        version=__version__,
        lifespan=lifespan,
        description="Adaptive RAG over your documents: hybrid retrieval, reranking, compression, citations.",
    )

    def require_key(x_api_key: str | None = Header(default=None)) -> None:
        if settings.api_key and not (x_api_key and secrets.compare_digest(x_api_key, settings.api_key)):
            raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key")

    def get_flow() -> KnowledgeFlow:
        return state["flow"]

    @app.get("/api/health")
    def health(kf: KnowledgeFlow = Depends(get_flow)) -> dict[str, object]:
        return {
            "status": "ok",
            "version": __version__,
            "documents": len(kf.index.docs),
            "chunks": len(kf.index),
            "embedder": kf.index.embedder.name,
            "reranker": kf.reranker.name,
            "llm": kf.llm.name if kf.llm else "extractive",
        }

    @app.get("/api/documents", dependencies=[Depends(require_key)])
    def list_documents(kf: KnowledgeFlow = Depends(get_flow)) -> list[dict[str, object]]:
        return [asdict(r) for r in kf.index.list_documents()]

    @app.post("/api/documents", dependencies=[Depends(require_key)], status_code=201)
    def upload(files: list[UploadFile] = File(...), kf: KnowledgeFlow = Depends(get_flow)) -> dict[str, list]:
        limit = settings.max_upload_mb * 1024 * 1024
        indexed, errors = [], []
        for upload_file in files:
            name = Path(upload_file.filename or "upload").name
            if Path(name).suffix.lower() not in settings.allowed_extensions:
                errors.append(
                    {
                        "file": name,
                        "error": f"Unsupported type. Allowed: {', '.join(settings.allowed_extensions)}",
                    }
                )
                continue
            data = upload_file.file.read(limit + 1)
            if len(data) > limit:
                errors.append({"file": name, "error": f"File exceeds {settings.max_upload_mb} MB"})
                continue
            try:
                indexed.append(asdict(kf.ingest_bytes(name, data)))
            except (UnsupportedFileType, ValueError) as exc:
                errors.append({"file": name, "error": str(exc)})
            except Exception:
                log.exception("failed to ingest %s", name)
                errors.append({"file": name, "error": "Could not parse this file"})
        if indexed:
            kf.index.save()
        if not indexed and errors:
            raise HTTPException(status_code=422, detail=errors)
        return {"indexed": indexed, "errors": errors}

    @app.delete("/api/documents/{doc_id}", dependencies=[Depends(require_key)])
    def delete_document(doc_id: str, kf: KnowledgeFlow = Depends(get_flow)) -> dict[str, str]:
        if not kf.index.remove_document(doc_id):
            raise HTTPException(status_code=404, detail="Document not found")
        kf.index.save()
        return {"deleted": doc_id}

    @app.post("/api/query", dependencies=[Depends(require_key)])
    def query(body: QueryRequest, kf: KnowledgeFlow = Depends(get_flow)) -> dict[str, object]:
        cfg = PipelineConfig(
            top_k=body.top_k,
            adaptive=body.adaptive,
            rerank=body.rerank,
            compress=body.compress,
            verify=body.verify,
        )
        history = [(t.question, t.answer) for t in body.history]
        return kf.query(body.question, history, cfg).to_dict()

    return app


app = create_app()
