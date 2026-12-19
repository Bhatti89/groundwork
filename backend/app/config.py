"""Runtime settings, read once from the environment (and backend/.env)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = BACKEND_DIR.parent
load_dotenv(BACKEND_DIR / ".env")


def _f(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "").strip()
    # Answers: a capable model. Query rewriting and eval judging: the cheap one.
    answer_model: str = os.getenv("ANSWER_MODEL", "gemini-3.5-flash-lite")
    fast_model: str = os.getenv("FAST_MODEL", "gemini-3.5-flash-lite")
    embed_model: str = os.getenv("EMBED_MODEL", "gemini-embedding-001")
    embed_dim: int = int(os.getenv("EMBED_DIM", "768"))
    # Force the offline hashing embedder even when a key is present (tests, CI).
    offline: bool = os.getenv("GROUNDWORK_OFFLINE", "0") == "1"

    data_dir: Path = Path(os.getenv("DATA_DIR", BACKEND_DIR / "data"))
    corpus_dir: Path = ROOT_DIR / "corpus" / "docs"
    frontend_dist: Path = ROOT_DIR / "frontend" / "dist"

    # Retrieval
    top_k: int = int(os.getenv("TOP_K", "6"))
    candidates: int = int(os.getenv("CANDIDATES", "30"))
    # Below this cosine similarity (and with no keyword hit) we refuse without
    # calling the LLM. Calibrated by the eval suite; see README.
    abstain_sim: float = _f("ABSTAIN_SIM", 0.60)
    abstain_sim_offline: float = _f("ABSTAIN_SIM_OFFLINE", 0.12)

    @property
    def llm_enabled(self) -> bool:
        return bool(self.gemini_api_key) and not self.offline

    @property
    def db_path(self) -> Path:
        return self.data_dir / "groundwork.sqlite3"

    @property
    def embedder_name(self) -> str:
        return f"gemini:{self.embed_model}:{self.embed_dim}" if self.llm_enabled else "local:hash-v1:2048"


settings = Settings()
settings.data_dir.mkdir(parents=True, exist_ok=True)
