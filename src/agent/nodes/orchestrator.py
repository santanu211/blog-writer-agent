"""Orchestrator node: turns topic + evidence into a structured Plan,
plus the `fanout` conditional-edge function that dispatches one
LangGraph `Send` per planned section to the worker node.
"""
from __future__ import annotations

import logging
import time

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Send

from ..llm import invoke_with_backoff, llm
from ..schemas import GraphState, Plan

logger = logging.getLogger(__name__)

ORCH_SYSTEM = """You are a senior technical writer and developer advocate.
Your job is to produce a highly actionable outline for a technical blog post.

Hard requirements:
- Create 5-9 sections (tasks) suitable for the topic and audience.
- Each task must include:
  1) goal (1 sentence)
  2) 3-6 bullets that are concrete, specific, and non-overlapping
  3) target word count (120-550)

Flexibility:
- Do NOT use a fixed taxonomy unless it naturally fits.
- You may tag tasks (tags field), but tags are flexible.

Quality bar:
- Assume the reader is a developer; use correct terminology.
- Bullets must be actionable: build/compare/measure/verify/debug.
- Ensure the overall plan includes at least 2 of these somewhere:
  * minimal code sketch / MWE (set requires_code=True for that section)
  * edge cases / failure modes
  * performance/cost considerations
  * security/privacy considerations (if relevant)
  * debugging/observability tips

Grounding rules:
- Mode closed_book: keep it evergreen; do not depend on evidence.
- Mode hybrid:
  - Use evidence for up-to-date examples (models/tools/releases) in bullets.
  - Mark sections using fresh info as requires_research=True and requires_citations=True.
- Mode open_book (weekly news roundup):
  - Set blog_kind = "news_roundup".
  - Every section is about summarizing events + implications.
  - DO NOT include tutorial/how-to sections (no scraping/RSS/how to fetch news) unless user explicitly asked for that.
  - If evidence is empty or insufficient, create a plan that transparently says "insufficient fresh sources"
    and includes only what can be supported.

Output must strictly match the Plan schema.
"""


def orchestrator_node(state: GraphState) -> dict:
    logger.info("[orchestrator] building plan...")
    t0 = time.time()
    planner = llm.with_structured_output(Plan)
    evidence = state.get("evidence", [])
    mode = state.get("mode", "closed_book")

    forced_kind = "news_roundup" if mode == "open_book" else None

    plan: Plan = invoke_with_backoff(
        planner,
        [
            SystemMessage(content=ORCH_SYSTEM),
            HumanMessage(
                content=(
                    f"Topic: {state['topic']}\n"
                    f"Mode: {mode}\n"
                    f"As-of: {state['as_of']} (recency_days={state['recency_days']})\n"
                    f"{'Force blog_kind=news_roundup' if forced_kind else ''}\n\n"
                    f"Evidence (ONLY use for fresh claims; may be empty):\n"
                    f"{[e.model_dump() for e in evidence][:16]}\n\n"
                    f"Instruction: If mode=open_book, your plan must NOT drift into a tutorial."
                )
            ),
        ],
        label="orchestrator",
    )

    if forced_kind:
        plan.blog_kind = "news_roundup"

    logger.info("[orchestrator] plan with %d sections in %.1fs", len(plan.tasks), time.time() - t0)
    return {"plan": plan}


def fanout(state: GraphState):
    """Conditional edge: dispatch one `Send("worker", ...)` per task.

    LangGraph executes all `Send` targets from one fanout call in the
    same superstep (concurrently), which is why the worker node staggers
    itself (see nodes/worker.py) to stay under shared rate limits.
    """
    assert state["plan"] is not None
    logger.info("[fanout] dispatching %d worker(s)...", len(state["plan"].tasks))
    return [
        Send(
            "worker",
            {
                "task": task.model_dump(),
                "topic": state["topic"],
                "mode": state["mode"],
                "as_of": state["as_of"],
                "recency_days": state["recency_days"],
                "plan": state["plan"].model_dump(),
                "evidence": [e.model_dump() for e in state.get("evidence", [])],
            },
        )
        for task in state["plan"].tasks
    ]
