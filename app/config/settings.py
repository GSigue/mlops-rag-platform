"""Centralized, versioned configuration.

All tunables (model names, retrieval params, eval thresholds, feature flags)
live here and are overridable via environment variables. This is the seed of
the Step 5 "config registry" — version this file and you version the system.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict


def _flag(name: str, default: str = "false") -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


def _f(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _i(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


@dataclass
class Config:
    # --- versioning ---
    config_version: str = os.getenv("CONFIG_VERSION", "1.0.0")

    # --- models ---
    llm_model: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    reranker_model: str = os.getenv(
        "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )

    # --- retrieval ---
    chunk_size: int = _i("CHUNK_SIZE", 1000)
    chunk_overlap: int = _i("CHUNK_OVERLAP", 150)
    top_k: int = _i("TOP_K", 5)
    rerank_top_n: int = _i("RERANK_TOP_N", 3)
    use_reranker: bool = field(default_factory=lambda: _flag("USE_RERANKER", "true"))

    # --- eval loop thresholds (handoff defaults) ---
    groundedness_threshold: float = _f("GROUNDEDNESS_THRESHOLD", 0.7)
    precision_threshold: float = _f("PRECISION_THRESHOLD", 0.7)
    max_iterations: int = _i("MAX_ITERATIONS", 3)

    # --- storage ---
    chroma_dir: str = os.getenv("CHROMA_DIR", "/data/chroma")
    collection_name: str = os.getenv("COLLECTION_NAME", "nutritional_db")
    pdf_source_dir: str = os.getenv("PDF_SOURCE_DIR", "/data/pdfs")

    # --- optional features (stubbed in slim build) ---
    enable_llama_guard: bool = field(
        default_factory=lambda: _flag("ENABLE_LLAMA_GUARD")
    )
    enable_mem0: bool = field(default_factory=lambda: _flag("ENABLE_MEM0"))
    enable_llamaparse: bool = field(default_factory=lambda: _flag("ENABLE_LLAMAPARSE"))

    # --- observability (Step 4) ---
    enable_langfuse: bool = field(default_factory=lambda: _flag("ENABLE_LANGFUSE"))

    def public_dict(self) -> dict:
        """Config safe to expose on /health and in logs (no secrets)."""
        d = asdict(self)
        return d


config = Config()
