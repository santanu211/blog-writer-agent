"""High-level `run()` entry point used by the CLI (and importable for
notebooks / other scripts).
"""
from __future__ import annotations

import logging
from datetime import date
from typing import Optional

from .config import settings
from .graph import app
from .schemas import Plan

logger = logging.getLogger(__name__)


def run(topic: str, as_of: Optional[str] = None) -> dict:
    """Run the full pipeline for a given topic and return the final state.

    Args:
        topic: The blog topic / prompt, e.g. "Write a blog on Self Attention".
        as_of: ISO date string to anchor recency decisions. Defaults to today.

    Returns:
        The final LangGraph state dict (includes `plan`, `final`, etc.).
    """
    if as_of is None:
        as_of = date.today().isoformat()

    out = app.invoke(
        {
            "topic": topic,
            "mode": "",
            "needs_research": False,
            "queries": [],
            "evidence": [],
            "plan": None,
            "as_of": as_of,
            "recency_days": 7,  # router may overwrite
            "sections": [],
            "final": "",
        },
        config={"recursion_limit": settings.RECURSION_LIMIT},
    )

    plan: Plan = out["plan"]
    logger.info("=" * 100)
    logger.info("TOPIC: %s", topic)
    logger.info("AS_OF: %s  RECENCY_DAYS: %s", out.get("as_of"), out.get("recency_days"))
    logger.info("MODE: %s", out.get("mode"))
    logger.info("BLOG_KIND: %s", plan.blog_kind)
    logger.info("NEEDS_RESEARCH: %s", out.get("needs_research"))
    logger.info("QUERIES: %s", (out.get("queries") or [])[:6])
    logger.info("EVIDENCE_COUNT: %d", len(out.get("evidence", [])))
    if out.get("evidence"):
        logger.info("EVIDENCE_SAMPLE: %s", [e.model_dump() for e in out["evidence"][:2]])
    logger.info("TASKS: %d", len(plan.tasks))
    logger.info("SAVED_MD_CHARS: %d", len(out.get("final", "")))
    logger.info("=" * 100)

    return out
