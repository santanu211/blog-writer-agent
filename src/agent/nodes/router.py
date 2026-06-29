"""Router node: decides upfront whether web research is needed."""
from __future__ import annotations

import logging
import time

from langchain_core.messages import HumanMessage, SystemMessage

from ..llm import invoke_with_backoff, llm
from ..schemas import GraphState, RouterDecision

logger = logging.getLogger(__name__)

ROUTER_SYSTEM = """You are a routing module for a technical blog planner.

Decide whether web research is needed BEFORE planning.

Modes:
- closed_book (needs_research=false):
  Evergreen topics where correctness does not depend on recent facts (concepts, fundamentals).
- hybrid (needs_research=true):
  Mostly evergreen but needs up-to-date examples/tools/models to be useful.
- open_book (needs_research=true):
  Mostly volatile: weekly roundups, "this week", "latest", rankings, pricing, policy/regulation.

If needs_research=true:
- Output 3-10 high-signal queries.
- Queries should be scoped and specific (avoid generic queries like just "AI" or "LLM").
- For open_book weekly roundup, include queries that reflect the last 7 days constraint.
"""


def router_node(state: GraphState) -> dict:
    logger.info("[router] deciding research mode...")
    t0 = time.time()
    topic = state["topic"]
    decider = llm.with_structured_output(RouterDecision)
    decision: RouterDecision = invoke_with_backoff(
        decider,
        [
            SystemMessage(content=ROUTER_SYSTEM),
            HumanMessage(content=f"Topic: {topic}\nAs-of date: {state['as_of']}"),
        ],
        label="router",
    )

    if decision.mode == "open_book":
        recency_days = 7
    elif decision.mode == "hybrid":
        recency_days = 45
    else:
        recency_days = 3650

    logger.info(
        "[router] mode=%s needs_research=%s queries=%d (%.1fs)",
        decision.mode, decision.needs_research, len(decision.queries), time.time() - t0,
    )

    return {
        "needs_research": decision.needs_research,
        "mode": decision.mode,
        "queries": decision.queries,
        "recency_days": recency_days,
    }


def route_next(state: GraphState) -> str:
    return "research" if state["needs_research"] else "orchestrator"
