#!/usr/bin/env python3
"""
CLI entry point for the multi-agent blog writer.

Usage:
    python main.py "Write a blog on Self Attention"
    python main.py "Latest AI news this week" --as-of 2026-06-29
"""
from __future__ import annotations

import argparse
import logging
import sys

from src.agent.config import configure_logging, settings
from src.agent.runner import run

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-agent blog writer (LangGraph + Groq).")
    parser.add_argument("topic", help="Blog topic / prompt, e.g. 'Write a blog on Self Attention'.")
    parser.add_argument(
        "--as-of",
        default=None,
        help="ISO date (YYYY-MM-DD) to anchor recency decisions. Defaults to today.",
    )
    return parser.parse_args()


def main() -> int:
    configure_logging()
    try:
        settings.validate()
    except RuntimeError as e:
        logger.error(str(e))
        return 1

    args = parse_args()
    try:
        run(args.topic, as_of=args.as_of)
    except Exception:
        logger.exception("Run failed.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
