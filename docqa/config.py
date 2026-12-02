from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    return int(value) if value else default


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    return float(value) if value else default


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _load_api_key() -> str | None:
    configured_file = os.getenv("LLM_API_KEY_FILE")
    key_file = (
        Path(configured_file)
        if configured_file
        else PROJECT_ROOT / "deepseek_api_key"
    )
    if key_file.is_file():
        value = key_file.read_text(encoding="utf-8").strip()
        if value:
            return value

    for env_name in ("OPENAI_API_KEY", "DEEPSEEK_API_KEY"):
        value = os.getenv(env_name)
        if value and value.strip():
            return value.strip()
    return None


@dataclass(slots=True)
class Settings:
    """Runtime configuration loaded from environment variables."""

    docs_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "docs")
    storage_dir: Path | None = field(
        default_factory=lambda: (
            Path(value)
            if (value := os.getenv("LLAMA_INDEX_STORAGE_DIR"))
            else None
        )
    )
    api_key: str | None = field(default_factory=_load_api_key)
    base_url: str | None = field(default_factory=lambda: os.getenv("OPENAI_BASE_URL"))
    llm_model: str = field(
        default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    )
    embedding_model: str = field(
        default_factory=lambda: os.getenv(
            "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"
        )
    )
    embedding_enabled: bool = field(
        default_factory=lambda: _env_bool("OPENAI_EMBEDDING_ENABLED", True)
    )
    llm_context_window: int = field(
        default_factory=lambda: _env_int("OPENAI_CONTEXT_WINDOW", 65536)
    )
    default_top_k: int = field(
        default_factory=lambda: _env_int("DEFAULT_TOP_K", 4)
    )
    candidate_top_k: int = field(
        default_factory=lambda: _env_int("CANDIDATE_TOP_K", 10)
    )
    window_size: int = field(default_factory=lambda: _env_int("WINDOW_SIZE", 3))
    similarity_cutoff: float = field(
        default_factory=lambda: _env_float("SIMILARITY_CUTOFF", 0.01)
    )
    workflow_timeout: float = field(
        default_factory=lambda: _env_float("WORKFLOW_TIMEOUT", 90.0)
    )
    max_upload_mb: int = field(
        default_factory=lambda: _env_int("MAX_UPLOAD_MB", 20)
    )
    max_history_turns: int = field(
        default_factory=lambda: _env_int("MAX_HISTORY_TURNS", 6)
    )

    @property
    def llm_enabled(self) -> bool:
        return bool(self.api_key)
