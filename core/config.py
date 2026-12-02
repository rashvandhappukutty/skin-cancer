"""Central configuration for SKIN-FUSE Net.

All paths are absolute and derived from the repository root. Environment
variables may override any setting (see docs/INTERFACE_CONTRACTS.md).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # python-dotenv is optional at import time
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - dependency is installed in the venv
    load_dotenv = None

ROOT_DIR = Path(__file__).resolve().parent.parent

if load_dotenv is not None:
    load_dotenv(ROOT_DIR / ".env")


def _env_str(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value.strip() if value and value.strip() else default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings."""

    root_dir: Path = ROOT_DIR
    data_dir: Path = field(default_factory=lambda: ROOT_DIR / "data")
    corpus_path: Path = field(default_factory=lambda: ROOT_DIR / "data" / "knowledge.jsonl")
    corpus_manifest_path: Path = field(
        default_factory=lambda: ROOT_DIR / "data" / "corpus_manifest.json"
    )
    corpus_sources_path: Path = field(
        default_factory=lambda: ROOT_DIR / "data" / "sources.json"
    )
    raw_corpus_dir: Path = field(default_factory=lambda: ROOT_DIR / "data" / "raw")
    embeddings_cache_path: Path = field(
        default_factory=lambda: ROOT_DIR / "data" / "embeddings.npz"
    )
    log_dir: Path = field(default_factory=lambda: ROOT_DIR / "logs")
    retrieval_log_dir: Path = field(
        default_factory=lambda: ROOT_DIR / "logs" / "retrieval"
    )
    model_dir: Path = field(default_factory=lambda: ROOT_DIR / "models" / "checkpoint")
    checkpoint_path: Path = field(
        default_factory=lambda: ROOT_DIR / "models" / "checkpoint" / "skinfuse_net.pth"
    )
    metadata_schema_path: Path = field(
        default_factory=lambda: ROOT_DIR / "models" / "checkpoint" / "metadata_schema.json"
    )
    decision_threshold_path: Path = field(
        default_factory=lambda: ROOT_DIR / "models" / "checkpoint" / "decision_threshold.json"
    )
    evaluation_dir: Path = field(default_factory=lambda: ROOT_DIR / "evaluation")
    evidence_dir: Path = field(default_factory=lambda: ROOT_DIR / "evidence")

    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"
    ollama_timeout_s: int = 180
    embedding_model: str = "all-MiniLM-L6-v2"
    top_k: int = 4
    similarity_threshold: float = 0.35
    decision_threshold: float | None = None
    image_size: int = 224
    max_upload_mb: int = 10
    log_level: str = "INFO"
    log_json: bool = False

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            data_dir=Path(_env_str("SKINFUSE_DATA_DIR", str(ROOT_DIR / "data"))),
            corpus_path=Path(
                _env_str("SKINFUSE_CORPUS_PATH", str(ROOT_DIR / "data" / "knowledge.jsonl"))
            ),
            corpus_manifest_path=Path(
                _env_str(
                    "SKINFUSE_CORPUS_MANIFEST",
                    str(ROOT_DIR / "data" / "corpus_manifest.json"),
                )
            ),
            corpus_sources_path=Path(
                _env_str("SKINFUSE_SOURCES_PATH", str(ROOT_DIR / "data" / "sources.json"))
            ),
            raw_corpus_dir=Path(
                _env_str("SKINFUSE_RAW_CORPUS_DIR", str(ROOT_DIR / "data" / "raw"))
            ),
            embeddings_cache_path=Path(
                _env_str(
                    "SKINFUSE_EMBEDDINGS_CACHE",
                    str(ROOT_DIR / "data" / "embeddings.npz"),
                )
            ),
            log_dir=Path(_env_str("SKINFUSE_LOG_DIR", str(ROOT_DIR / "logs"))),
            retrieval_log_dir=Path(
                _env_str("SKINFUSE_RETRIEVAL_LOG_DIR", str(ROOT_DIR / "logs" / "retrieval"))
            ),
            model_dir=Path(
                _env_str("SKINFUSE_MODEL_DIR", str(ROOT_DIR / "models" / "checkpoint"))
            ),
            checkpoint_path=Path(
                _env_str(
                    "SKINFUSE_CHECKPOINT",
                    str(ROOT_DIR / "models" / "checkpoint" / "skinfuse_net.pth"),
                )
            ),
            metadata_schema_path=Path(
                _env_str(
                    "SKINFUSE_METADATA_SCHEMA",
                    str(ROOT_DIR / "models" / "checkpoint" / "metadata_schema.json"),
                )
            ),
            decision_threshold_path=Path(
                _env_str(
                    "SKINFUSE_DECISION_THRESHOLD",
                    str(ROOT_DIR / "models" / "checkpoint" / "decision_threshold.json"),
                )
            ),
            evaluation_dir=Path(
                _env_str("SKINFUSE_EVALUATION_DIR", str(ROOT_DIR / "evaluation"))
            ),
            evidence_dir=Path(_env_str("SKINFUSE_EVIDENCE_DIR", str(ROOT_DIR / "evidence"))),
            ollama_host=_env_str("OLLAMA_HOST", "http://localhost:11434").rstrip("/"),
            ollama_model=_env_str("SKINFUSE_OLLAMA_MODEL", "llama3.2"),
            ollama_timeout_s=_env_int("SKINFUSE_OLLAMA_TIMEOUT", 180),
            embedding_model=_env_str("SKINFUSE_EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
            top_k=_env_int("SKINFUSE_TOP_K", 4),
            similarity_threshold=_env_float("SKINFUSE_SIMILARITY_THRESHOLD", 0.35),
            decision_threshold=(
                _env_float("SKINFUSE_DECISION_THRESHOLD", 0.5)
                if os.environ.get("SKINFUSE_DECISION_THRESHOLD")
                else None
            ),
            log_level=_env_str("SKINFUSE_LOG_LEVEL", "INFO").upper(),
            log_json=_env_bool("SKINFUSE_LOG_JSON", False),
        )

    def ensure_runtime_dirs(self) -> None:
        """Create directories that are safe to create on demand."""
        for path in (
            self.log_dir,
            self.retrieval_log_dir,
            self.model_dir,
            self.raw_corpus_dir,
            self.evidence_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


settings = Settings.from_env()
