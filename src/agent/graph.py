"""Builds and compiles the LangGraph pipeline:

START -> router -> (conditional) research? -> orchestrator
       -> fanout -> worker (parallel, fan-out/fan-in) -> reducer -> END
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from .nodes.orchestrator import fanout, orchestrator_node
from .nodes.reducer import reducer_node
from .nodes.research import research_node
from .nodes.router import route_next, router_node
from .nodes.worker import worker_node
from .schemas import GraphState


def build_graph():
    g = StateGraph(GraphState)

    g.add_node("router", router_node)
    g.add_node("research", research_node)
    g.add_node("orchestrator", orchestrator_node)
    g.add_node("worker", worker_node)
    g.add_node("reducer", reducer_node)

    g.add_edge(START, "router")
    g.add_conditional_edges(
        "router", route_next, {"research": "research", "orchestrator": "orchestrator"}
    )
    g.add_edge("research", "orchestrator")
    g.add_conditional_edges("orchestrator", fanout, ["worker"])
    g.add_edge("worker", "reducer")
    g.add_edge("reducer", END)

    return g.compile()


# Compiled once at import time; reused across calls to `run()`.
app = build_graph()
