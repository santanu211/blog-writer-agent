"""Research node: runs Tavily web search and synthesizes EvidenceItems.

Hardened against:
- Missing TAVILY_API_KEY (degrades to zero results instead of crashing).
- Per-query failures/timeouts (caught individually, don't stall the batch).
- Sending too much raw text to the LLM in one call, which can exceed
  Groq's tokens-per-minute (TPM) limit (we hit a real 413 / rate-limit
  error in production from this).
"""
from __future__ import annotations

import logging
import time
from datetime import date, timedelta
from typing import List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from ..config import settings
from ..llm import invoke_with_backoff, llm
from ..schemas import EvidenceItem, EvidencePack, GraphState

logger = logging.getLogger(__name__)

RESEARCH_SYSTEM = """You are a research synthesizer for technical writing.

Given raw web search results, produce a deduplicated list of EvidenceItem objects.

Rules:
- Only include items with a non-empty url.
- Prefer relevant + authoritative sources (company blogs, docs, reputable outlets).
- Extract/normalize published_at as ISO (YYYY-MM-DD) if you can infer it from title/snippet.
  If you can't infer a date reliably, set published_at=null (do NOT guess).
- Keep snippets short.
- Deduplicate by URL.
"""


def _tavily_search(query: str, max_results: int) -> List[dict]:
    """Run one Tavily query. Returns [] on any failure (missing key,
    network error, Tavily-side error) instead of raising, so one bad
    query can't crash the whole research step.
    """
    if not settings.TAVILY_API_KEY:
        logger.info("[research] skipping query (no TAVILY_API_KEY): %r", query)
        return []

    try:
        from langchain_community.tools.tavily_search import TavilySearchResults
        tool = TavilySearchResults(max_results=max_results)
        results = tool.invoke({"query": query})
    except Exception as e:  # noqa: BLE001
        logger.warning("[research] query failed (%r): %r", query, e)
        return []

    normalized: List[dict] = []
    for r in results or []:
        # Truncate aggressively: untruncated Tavily snippets across many
        # queries/results can blow past the model's TPM budget.
        snippet = (r.get("content") or r.get("snippet") or "")[: settings.RESEARCH_SNIPPET_CHARS]
        normalized.append(
            {
                "title": (r.get("title") or "")[:200],
                "url": r.get("url") or "",
                "snippet": snippet,
                "published_at": r.get("published_date") or r.get("published_at"),
                "source": r.get("source"),
            }
        )
    return normalized


def _iso_to_date(s: Optional[str]) -> Optional[date]:
    if not s:
        return None
    try:
        return date.fromisoformat(s[:10])
    except Exception:  # noqa: BLE001
        return None


def research_node(state: GraphState) -> dict:
    queries = (state.get("queries", []) or [])[: settings.RESEARCH_MAX_QUERIES]
    max_results = settings.RESEARCH_MAX_RESULTS_PER_QUERY

    logger.info("[research] running %d queries...", len(queries))
    t0 = time.time()
    raw_results: List[dict] = []
    for q in queries:
        raw_results.extend(_tavily_search(q, max_results=max_results))
    logger.info("[research] %d raw results in %.1fs", len(raw_results), time.time() - t0)

    if not raw_results:
        return {"evidence": []}

    # Second line of defense against TPM limits regardless of how many
    # queries/results were configured above.
    raw_results = raw_results[: settings.RESEARCH_MAX_RESULTS_FOR_LLM]

    extractor = llm.with_structured_output(EvidencePack)
    try:
        pack: EvidencePack = invoke_with_backoff(
            extractor,
            [
                SystemMessage(content=RESEARCH_SYSTEM),
                HumanMessage(
                    content=(
                        f"As-of date: {state['as_of']}\n"
                        f"Recency days: {state['recency_days']}\n\n"
                        f"Raw results:\n{raw_results}"
                    )
                ),
            ],
            label="research",
        )
        evidence_candidates = pack.evidence
    except Exception as e:  # noqa: BLE001
        # If synthesis still fails (rate limit, timeout, etc.), fall back
        # to a direct, LLM-free normalization so the pipeline can proceed.
        logger.warning("[research] LLM synthesis failed (%r); falling back to raw normalization", e)
        evidence_candidates = [
            EvidenceItem(
                title=r["title"] or r["url"],
                url=r["url"],
                published_at=r.get("published_at") if _iso_to_date(r.get("published_at")) else None,
                snippet=r.get("snippet"),
                source=r.get("source"),
            )
            for r in raw_results
            if r.get("url")
        ]

    # Deduplicate by URL.
    dedup = {}
    for e in evidence_candidates:
        if e.url:
            dedup[e.url] = e
    evidence = list(dedup.values())

    # Hard recency filter for open_book weekly roundup: keep only items
    # with a parseable ISO date inside the recency window.
    mode = state.get("mode", "closed_book")
    if mode == "open_book":
        as_of = date.fromisoformat(state["as_of"])
        cutoff = as_of - timedelta(days=int(state["recency_days"]))
        evidence = [e for e in evidence if (d := _iso_to_date(e.published_at)) and d >= cutoff]

    logger.info("[research] %d evidence items after dedup/filter", len(evidence))
    return {"evidence": evidence}
