"""Reducer node: merges all section markdown into one document and
writes it to disk under a sanitized filename.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

from ..config import settings
from ..schemas import GraphState

logger = logging.getLogger(__name__)


def safe_filename(name: str) -> str:
    """Sanitize an LLM-generated title for use as a filename.

    Blog titles can contain characters illegal in filenames
    (':', '/', '?', '"', etc.), which would otherwise crash the run
    right at the very end of a long pipeline.
    """
    cleaned = re.sub(r'[\\/:*?"<>|]+', "", name).strip()
    cleaned = re.sub(r"\s+", "_", cleaned)
    return cleaned[:120] or "blog_post"


def reducer_node(state: GraphState) -> dict:
    plan = state["plan"]
    if plan is None:
        raise ValueError("Reducer called without a plan.")

    ordered_sections = [md for _, md in sorted(state["sections"], key=lambda x: x[0])]
    body = "\n\n".join(ordered_sections).strip()
    final_md = f"# {plan.blog_title}\n\n{body}\n"

    out_dir = Path(settings.OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    filepath = out_dir / f"{safe_filename(plan.blog_title)}.md"
    filepath.write_text(final_md, encoding="utf-8")
    logger.info("[reducer] saved %s (%d chars)", filepath, len(final_md))

    return {"final": final_md}
