"""
Pydantic models for structured LLM outputs, and the LangGraph
TypedDict state that flows through the graph.
"""
from __future__ import annotations

import operator
from typing import Annotated, List, Literal, Optional, TypedDict

from pydantic import BaseModel, Field


class Task(BaseModel):
    """A single planned section of the blog post."""

    id: int
    title: str
    goal: str = Field(
        ...,
        description="One sentence describing what the reader should be able to "
        "do/understand after this section.",
    )
    bullets: List[str] = Field(
        ...,
        min_length=3,
        max_length=6,
        description="3-6 concrete, non-overlapping subpoints to cover in this section.",
    )
    target_words: int = Field(..., description="Target word count for this section (120-550).")

    tags: List[str] = Field(default_factory=list)
    requires_research: bool = False
    requires_citations: bool = False
    requires_code: bool = False


class Plan(BaseModel):
    """The full outline produced by the orchestrator node."""

    blog_title: str
    audience: str
    tone: str

    # Tells workers what genre this is (prevents drift).
    blog_kind: Literal[
        "explainer", "tutorial", "news_roundup", "comparison", "system_design"
    ] = "explainer"

    constraints: List[str] = Field(default_factory=list)
    tasks: List[Task]


class EvidenceItem(BaseModel):
    """A single piece of (web) evidence usable for grounded claims."""

    title: str
    url: str
    published_at: Optional[str] = None  # prefer ISO "YYYY-MM-DD"
    snippet: Optional[str] = None
    source: Optional[str] = None


class EvidencePack(BaseModel):
    evidence: List[EvidenceItem] = Field(default_factory=list)


class RouterDecision(BaseModel):
    """Output of the router node: decides whether/how to research."""

    needs_research: bool
    mode: Literal["closed_book", "hybrid", "open_book"]
    reason: str
    queries: List[str] = Field(default_factory=list)
    max_results_per_query: int = Field(5, description="How many results to fetch per query (3-8).")


class GraphState(TypedDict):
    """Shared state threaded through every LangGraph node."""

    topic: str

    # Routing / research
    mode: str
    needs_research: bool
    queries: List[str]
    evidence: List[EvidenceItem]
    plan: Optional[Plan]

    # Recency control
    as_of: str          # ISO date, e.g. "2026-01-29"
    recency_days: int   # 7 for weekly news, 45 for hybrid, etc.

    # Workers (fan-out / fan-in)
    sections: Annotated[List[tuple], operator.add]  # (task_id, section_md)
    final: str
