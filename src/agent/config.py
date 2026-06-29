"""
Centralized configuration for the blog-writer agent.

All environment variables are read once, here, so the rest of the
codebase never calls os.getenv() directly. Makes it trivial to see
every knob the app depends on, and to override them in tests.
"""
from __future__ import annotations

import logging
import os

from dotenv import load_dotenv

load_dotenv()


def _get_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _get_int(name: str, default: int) -> int:
    val = os.getenv(name)
    if val is None:
        return default
    try:
        return int(val)
    except ValueError:
        return default


class Settings:
    """App-wide settings, populated from environment variables / .env."""

    # --- API keys ---
    GROQ_API_KEY: str | None = os.getenv("GROQ_API_KEY")
    TAVILY_API_KEY: str | None = os.getenv("TAVILY_API_KEY")

    # --- LLM ---
    GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0"))
    LLM_TIMEOUT_SECONDS: int = _get_int("LLM_TIMEOUT_SECONDS", 60)
    LLM_MAX_RETRIES: int = _get_int("LLM_MAX_RETRIES", 2)

    # --- Rate-limit-aware retry helper ---
    BACKOFF_MAX_ATTEMPTS: int = _get_int("BACKOFF_MAX_ATTEMPTS", 6)
    BACKOFF_DEFAULT_WAIT_SECONDS: float = float(os.getenv("BACKOFF_DEFAULT_WAIT_SECONDS", "8.0"))

    # --- Research (Tavily) ---
    RESEARCH_MAX_QUERIES: int = _get_int("RESEARCH_MAX_QUERIES", 5)
    RESEARCH_MAX_RESULTS_PER_QUERY: int = _get_int("RESEARCH_MAX_RESULTS_PER_QUERY", 4)
    RESEARCH_MAX_RESULTS_FOR_LLM: int = _get_int("RESEARCH_MAX_RESULTS_FOR_LLM", 20)
    RESEARCH_SNIPPET_CHARS: int = _get_int("RESEARCH_SNIPPET_CHARS", 300)

    # --- Graph ---
    RECURSION_LIMIT: int = _get_int("RECURSION_LIMIT", 50)
    WORKER_STAGGER_SECONDS: float = float(os.getenv("WORKER_STAGGER_SECONDS", "1.5"))
    WORKER_STAGGER_MAX_STEPS: int = _get_int("WORKER_STAGGER_MAX_STEPS", 8)

    # --- Output ---
    OUTPUT_DIR: str = os.getenv("OUTPUT_DIR", "output")

    # --- Logging ---
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

    @classmethod
    def validate(cls) -> None:
        """Fail fast (and loudly) if required config is missing."""
        if not cls.GROQ_API_KEY:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Create a .env file (see .env.example) "
                "or export it in your shell before running the agent."
            )
        if not cls.TAVILY_API_KEY:
            logging.getLogger(__name__).warning(
                "TAVILY_API_KEY is not set. Research mode will gracefully "
                "return zero results instead of crashing."
            )
        os.makedirs(cls.OUTPUT_DIR, exist_ok=True)


def configure_logging() -> None:
    logging.basicConfig(
        level=getattr(logging, Settings.LOG_LEVEL.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


settings = Settings()
