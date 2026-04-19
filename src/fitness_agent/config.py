from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_ENV_PATH = _PROJECT_ROOT / ".env"

# override=True ensures our local .env wins over any variables already set by a
# parent-directory .env loaded elsewhere (or by the shell). Safe no-op if missing.
load_dotenv(dotenv_path=_ENV_PATH, override=True)


class ConfigError(RuntimeError):
    """Raised when required configuration is missing."""


@dataclass(frozen=True)
class Config:
    # Stage 1
    cf_account_id: str
    cf_api_token: str
    chat_model: str

    # Stage 3
    embedding_model: str
    vectorize_index: str

    # Stage 4
    checkpoint_db_path: Path

    # Stage 5
    memory_db_path: Path
    profile_enabled: bool

    # Stage 6
    workouts_db_path: Path

    # Stage 7
    tavily_api_key: str | None
    web_search_enabled: bool
    ingest_max_bytes: int

    # ---- Lifecycle helpers ----

    def ensure_data_dirs(self) -> None:
        """Create parent directories for on-disk artefacts.

        Called once at startup so first-run users don't get FileNotFoundError
        when the SQLite checkpointer / store tries to open its DB file.
        """
        self.checkpoint_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.memory_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.workouts_db_path.parent.mkdir(parents=True, exist_ok=True)

    # ---- URL helpers ----

    @property
    def chat_url(self) -> str:
        """Full Workers AI REST endpoint for the chat model."""
        return (
            "https://api.cloudflare.com/client/v4/accounts/"
            f"{self.cf_account_id}/ai/run/{self.chat_model}"
        )

    @property
    def embedding_url(self) -> str:
        """Workers AI REST endpoint for the embedding model."""
        return (
            "https://api.cloudflare.com/client/v4/accounts/"
            f"{self.cf_account_id}/ai/run/{self.embedding_model}"
        )

    @property
    def vectorize_base_url(self) -> str:
        """Base URL for the Vectorize index. Append /upsert, /query, etc."""
        return (
            "https://api.cloudflare.com/client/v4/accounts/"
            f"{self.cf_account_id}/vectorize/v2/indexes/{self.vectorize_index}"
        )


def load_config() -> Config:
    """Read config from the environment. Fails fast with a helpful message."""
    account_id = os.getenv("CF_ACCOUNT_ID", "").strip()
    api_token = os.getenv("CF_API_TOKEN", "").strip()
    chat_model = os.getenv(
        "CF_CHAT_MODEL", "@cf/meta/llama-3.3-70b-instruct-fp8-fast"
    ).strip()
    embedding_model = os.getenv(
        "CF_EMBEDDING_MODEL", "@cf/baai/bge-base-en-v1.5"
    ).strip()
    vectorize_index = os.getenv("CF_VECTORIZE_INDEX", "fitness-wiki").strip()

    # Checkpoint DB path — always anchored to the project root so relative
    # CWDs don't accidentally create checkpoint files elsewhere.
    checkpoint_db_path = Path(
        os.getenv("CHECKPOINT_DB_PATH", str(_PROJECT_ROOT / "data" / "checkpoints.db"))
    )

    # Stage 5 — long-term memory (user profile).
    memory_db_path = Path(
        os.getenv("MEMORY_DB_PATH", str(_PROJECT_ROOT / "data" / "memory.db"))
    )
    # Disable with PROFILE_ENABLED=0 / false / no.
    profile_enabled = os.getenv("PROFILE_ENABLED", "1").strip().lower() not in {
        "0",
        "false",
        "no",
    }

    # Stage 6 — workout log.
    workouts_db_path = Path(
        os.getenv("WORKOUTS_DB_PATH", str(_PROJECT_ROOT / "data" / "workouts.db"))
    )

    # Stage 7 — web search + ingest tools.
    tavily_api_key = os.getenv("TAVILY_API_KEY", "").strip() or None
    web_search_enabled = os.getenv("WEB_SEARCH_ENABLED", "1").strip().lower() not in {
        "0",
        "false",
        "no",
    }
    # 2 MB cap on any single ingested document (post-extraction). Catches
    # runaway pages / very long transcripts before they hit the embed API.
    try:
        ingest_max_bytes = int(os.getenv("INGEST_MAX_BYTES", "2000000"))
    except ValueError:
        ingest_max_bytes = 2_000_000

    missing = [
        name
        for name, value in (("CF_ACCOUNT_ID", account_id), ("CF_API_TOKEN", api_token))
        if not value
    ]
    if missing:
        raise ConfigError(
            "Missing required environment variable(s): "
            + ", ".join(missing)
            + f". Check {_ENV_PATH} — copy .env.example to .env if needed."
        )

    return Config(
        cf_account_id=account_id,
        cf_api_token=api_token,
        chat_model=chat_model,
        embedding_model=embedding_model,
        vectorize_index=vectorize_index,
        checkpoint_db_path=checkpoint_db_path,
        memory_db_path=memory_db_path,
        profile_enabled=profile_enabled,
        workouts_db_path=workouts_db_path,
        tavily_api_key=tavily_api_key,
        web_search_enabled=web_search_enabled,
        ingest_max_bytes=ingest_max_bytes,
    )
