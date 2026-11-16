"""Runtime settings, read from environment / .env."""
import json
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent

# USD per 1M tokens (input, output). Override with PRICES_JSON in .env.
DEFAULT_PRICES = {
    "claude-haiku-4-5": [1.00, 5.00],
    "claude-sonnet-4-5": [3.00, 15.00],
    "gemini-2.5-flash": [0.30, 2.50],
    "gemini-2.5-flash-lite": [0.10, 0.40],
    "gpt-4o-mini": [0.15, 0.60],
}


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes"}


class Settings:
    LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5")
    GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
    OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE")) if os.getenv("LLM_TEMPERATURE") else None
    LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "4"))
    LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "60"))

    DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
    DB_PATH = Path(os.getenv("DB_PATH", ROOT / "runs.db"))

    MAX_ZIP_MB = int(os.getenv("MAX_ZIP_MB", "25"))
    MAX_FILES = int(os.getenv("MAX_FILES", "50"))
    MAX_FILE_MB = int(os.getenv("MAX_FILE_MB", "10"))
    AGENT_MAX_STEPS = int(os.getenv("AGENT_MAX_STEPS", "12"))
    OCR_ENABLED = _bool("OCR_ENABLED", True)
    SCREEN_RESIGNED_OFFICERS = _bool("SCREEN_RESIGNED_OFFICERS", False)
    # Fixed screening date for reproducible runs (YYYY-MM-DD); default = today.
    SCREENING_DATE = os.getenv("SCREENING_DATE", "")

    PRICES = {**DEFAULT_PRICES, **json.loads(os.getenv("PRICES_JSON", "{}"))}

    @classmethod
    def model_name(cls) -> str:
        return {
            "anthropic": cls.ANTHROPIC_MODEL,
            "gemini": cls.GEMINI_MODEL,
            "openai": cls.OPENAI_MODEL,
        }.get(cls.LLM_PROVIDER, "unknown")


settings = Settings()
