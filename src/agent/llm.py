"""
Shared LLM client and a rate-limit-aware invoke helper.

Why this exists (see README for the full incident writeup):
- ChatGroq with no timeout/max_retries can hang "forever" on a slow or
  rate-limited call instead of raising a catchable error.
- Groq enforces a tokens-per-minute (TPM) budget shared across the whole
  pipeline. LangGraph's `Send`-based fan-out runs worker calls
  concurrently, so several small calls can still blow the per-minute
  budget together even though no single call is "too large".
- `invoke_with_backoff` retries 429s using the server's own
  "try again in Ns" hint instead of a fixed/blind backoff.
"""
from __future__ import annotations

import logging
import random
import re
import time

from langchain_groq import ChatGroq

from .config import settings

logger = logging.getLogger(__name__)

try:
    from groq import RateLimitError
except ImportError:  # pragma: no cover - groq is a hard dependency, but degrade gracefully
    class RateLimitError(Exception):
        ...


def build_llm() -> ChatGroq:
    """Construct the shared ChatGroq client with safe defaults.

    timeout + max_retries are set explicitly so a slow/rate-limited call
    fails fast with a catchable error instead of hanging indefinitely.
    """
    return ChatGroq(
        model=settings.GROQ_MODEL,
        temperature=settings.LLM_TEMPERATURE,
        timeout=settings.LLM_TIMEOUT_SECONDS,
        max_retries=settings.LLM_MAX_RETRIES,
    )


def _extract_retry_after_seconds(exc: Exception, default: float) -> float:
    msg = str(exc)
    m = re.search(r"try again in ([\d.]+)s", msg)
    if m:
        try:
            return float(m.group(1)) + 1.0  # small safety margin
        except ValueError:
            pass
    return default


def invoke_with_backoff(runnable, messages, max_attempts: int | None = None, label: str = ""):
    """Call `runnable.invoke(messages)`, retrying on Groq 429 rate limits
    with a backoff informed by the server's suggested wait time, and on
    other transient errors with a small fixed backoff.
    """
    max_attempts = max_attempts or settings.BACKOFF_MAX_ATTEMPTS
    attempt = 0
    while True:
        attempt += 1
        try:
            return runnable.invoke(messages)
        except RateLimitError as e:
            if attempt >= max_attempts:
                raise
            wait_s = _extract_retry_after_seconds(
                e, settings.BACKOFF_DEFAULT_WAIT_SECONDS
            ) + random.uniform(0, 1.5)
            logger.warning(
                "[rate-limit%s] hit 429, waiting %.1fs (attempt %d/%d)...",
                f" {label}" if label else "", wait_s, attempt, max_attempts,
            )
            time.sleep(wait_s)
        except Exception as e:  # noqa: BLE001 - intentionally broad: network/timeout/5xx
            if attempt >= max_attempts:
                raise
            logger.warning(
                "[retry%s] %r, retrying (attempt %d/%d)...",
                f" {label}" if label else "", e, attempt, max_attempts,
            )
            time.sleep(3.0)


# Single shared LLM instance for the whole app.
llm = build_llm()
