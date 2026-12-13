"""Central configuration for the RAG-Based Dataset Chatbot."""

from dataclasses import dataclass
import os
from pathlib import Path
from dotenv import load_dotenv

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_ENV_PATH = _PROJECT_ROOT / ".env"
load_dotenv(dotenv_path=_ENV_PATH, override=True)

FALLBACK_RESPONSE = "I could not find this information in the provided dataset."

SUPPORTED_GROQ_MODELS: tuple[str, ...] = (
    "llama-3.1-8b-instant",
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
)


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables."""

    groq_api_key: str
    groq_model: str = "llama-3.1-8b-instant"
    embedding_model: str = "all-MiniLM-L6-v2"
    top_k: int = 5
    similarity_threshold: float = 0.45
    default_dataset_path: Path = Path("data/kiet_cleaned_dataset.csv")
    max_chunk_chars: int = 1500
    chunk_overlap_chars: int = 120


def load_settings() -> Settings:
    """Load application settings from environment variables with safe defaults."""
    load_dotenv(dotenv_path=_ENV_PATH, override=True)

    def _parse_int(name: str, default: int) -> int:
        raw = os.getenv(name)
        if not raw:
            return default
        try:
            return int(raw)
        except ValueError:
            return default

    def _parse_float(name: str, default: float) -> float:
        raw = os.getenv(name)
        if not raw:
            return default
        try:
            return float(raw)
        except ValueError:
            return default

    return Settings(
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant").strip() or "llama-3.1-8b-instant",
        embedding_model=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip() or "all-MiniLM-L6-v2",
        top_k=_parse_int("TOP_K", 5),
        similarity_threshold=_parse_float("SIMILARITY_THRESHOLD", 0.45),
    )
