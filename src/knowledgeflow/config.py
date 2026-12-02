"""Runtime configuration, read from ``KF_*`` environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _int(name: str, default: int) -> int:
    raw = _env(name)
    return int(raw) if raw else default


def _float(name: str, default: float) -> float:
    raw = _env(name)
    return float(raw) if raw else default


@dataclass
class Settings:
    # storage
    data_dir: Path = Path("./storage")
    qdrant_url: str = ""
    qdrant_path: str = ""  # "" = in-memory (tests); the CLI/API default to <data_dir>/qdrant
    collection: str = "knowledgeflow"

    # models
    embedding_backend: str = "auto"  # auto | bge | lsa | hashing
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_backend: str = "auto"  # auto | bge | lexical | none
    reranker_model: str = "BAAI/bge-reranker-base"

    # llm
    llm_backend: str = "auto"  # auto | anthropic | openai | ollama | extractive
    anthropic_model: str = "claude-sonnet-5-5"
    openai_model: str = "gpt-4o-mini"
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1"

    # pipeline
    chunking: str = "recursive"  # fixed | recursive | semantic
    chunk_words: int = 110
    chunk_overlap_words: int = 20
    top_k: int = 5
    faithfulness_threshold: float = 0.5
    abstain_coverage: float = 0.05

    # api
    api_key: str = ""
    max_upload_mb: int = 25
    allowed_extensions: tuple[str, ...] = field(default=(".pdf", ".docx", ".txt", ".md"))

    @classmethod
    def from_env(cls) -> Settings:
        data_dir = Path(_env("KF_DATA_DIR", "./storage"))
        return cls(
            data_dir=data_dir,
            qdrant_url=_env("KF_QDRANT_URL"),
            qdrant_path=_env("KF_QDRANT_PATH", str(data_dir / "qdrant")),
            collection=_env("KF_COLLECTION", "knowledgeflow"),
            embedding_backend=_env("KF_EMBEDDING_BACKEND", "auto"),
            embedding_model=_env("KF_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
            reranker_backend=_env("KF_RERANKER_BACKEND", "auto"),
            reranker_model=_env("KF_RERANKER_MODEL", "BAAI/bge-reranker-base"),
            llm_backend=_env("KF_LLM_BACKEND", "auto"),
            anthropic_model=_env("KF_ANTHROPIC_MODEL", "claude-sonnet-5-5"),
            openai_model=_env("KF_OPENAI_MODEL", "gpt-4o-mini"),
            ollama_url=_env("KF_OLLAMA_URL", "http://localhost:11434"),
            ollama_model=_env("KF_OLLAMA_MODEL", "llama3.1"),
            chunking=_env("KF_CHUNKING", "recursive"),
            chunk_words=_int("KF_CHUNK_WORDS", 110),
            chunk_overlap_words=_int("KF_CHUNK_OVERLAP_WORDS", 20),
            top_k=_int("KF_TOP_K", 5),
            faithfulness_threshold=_float("KF_FAITHFULNESS_THRESHOLD", 0.5),
            abstain_coverage=_float("KF_ABSTAIN_COVERAGE", 0.05),
            api_key=_env("KF_API_KEY"),
            max_upload_mb=_int("KF_MAX_UPLOAD_MB", 25),
        )
