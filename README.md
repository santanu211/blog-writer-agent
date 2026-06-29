# Blog Writer Agent

A production-ready, multi-agent technical blog writer built with **LangGraph** and **Groq**.

It takes a single topic string (`"Write a blog on Self Attention"`, `"Latest AI news this week"`, ...) and runs it through a graph of cooperating agents that decide whether research is needed, plan an outline, write every section in parallel, and merge the result into a saved Markdown file.

```
START → router → (research?) → orchestrator → fan-out → worker(s) → reducer → END
```

## Architecture

| Node | Responsibility |
|---|---|
| **router** | Classifies the topic as `closed_book` (evergreen), `hybrid` (evergreen + fresh examples), or `open_book` (news/volatile) and generates search queries if needed. |
| **research** | Runs Tavily web search for the router's queries, synthesizes results into deduplicated, dated `EvidenceItem`s, and filters by recency for news mode. |
| **orchestrator** | Produces a structured `Plan` (5–9 sections) grounded in the topic, mode, and evidence. |
| **fanout → worker** | Each planned section is dispatched as a parallel LangGraph `Send`; each worker writes one section in Markdown, citing evidence where required. |
| **reducer** | Merges all sections in order, writes the final post to `output/<title>.md`. |

State is shared between nodes via a `TypedDict` (`GraphState`); sections are fanned-in using LangGraph's `operator.add` reducer on a list of `(task_id, markdown)` tuples, then sorted back into order — so result ordering is deterministic regardless of which worker finishes first.

## Why this is "hardened" (lessons baked into the code)

This project started as a notebook prototype that intermittently **hung forever** and later threw a hard-to-debug `413 / rate_limit_exceeded` error. Both issues are fixed at the architecture level, not patched over:

1. **Bounded LLM calls** — `ChatGroq` is built with an explicit `timeout` and `max_retries` (`src/agent/llm.py`), so a slow or rate-limited call raises a catchable error instead of hanging silently.
2. **Rate-limit-aware retries** — `invoke_with_backoff()` parses Groq's `"try again in Ns"` hint from 429 errors and waits exactly that long (plus jitter), instead of a blind fixed backoff.
3. **Token-budget safety on research** — search snippets are truncated, query count and results-per-query are capped, and there's a second hard cap on how many raw results are ever sent to the LLM in one call. This is what fixed a real production incident where one `extractor.invoke()` call alone was ~16.8k tokens against Groq's 12k TPM limit.
4. **Concurrency-aware staggering** — LangGraph fires every `Send("worker", ...)` in the same superstep (i.e., concurrently). Workers stagger their own start time deterministically (keyed by section id) so they don't all hit the shared per-minute token budget at once.
5. **Graceful degradation** — missing `TAVILY_API_KEY`, a failed search query, or a failed evidence-synthesis call all degrade to "fewer/no results" instead of crashing the whole run.
6. **Safety nets** — `recursion_limit` is set explicitly on `app.invoke(...)`, and the final filename is sanitized (`safe_filename()`) so an LLM-generated title with `:`/`/`/`?` can't crash the save step.
7. **Observability** — every node logs what it's doing and how long it took, so a slow run is visibly progressing instead of looking hung.

## Project structure

```
blog-writer-agent/
├── main.py                  # CLI entry point
├── src/agent/
│   ├── config.py            # all env vars / settings, in one place
│   ├── schemas.py           # Pydantic models + LangGraph state
│   ├── llm.py                # ChatGroq client + rate-limit-aware retry helper
│   ├── graph.py              # builds & compiles the LangGraph pipeline
│   ├── runner.py             # run(topic, as_of) high-level entry point
│   └── nodes/
│       ├── router.py
│       ├── research.py
│       ├── orchestrator.py
│       ├── worker.py
│       └── reducer.py
├── examples/
│   └── research_notebook.ipynb   # original prototyping notebook (for reference)
├── output/                   # generated blog posts (.md) land here
├── requirements.txt
├── pyproject.toml
├── .env.example
└── .gitignore
```

## Setup

### 1. Clone & create environment

```bash
git clone <your-repo-url>
cd blog-writer-agent

conda create -n agent python=3.11 -y
conda activate agent
# or: python -m venv agent && source agent/bin/activate   (Linux/macOS)
#     python -m venv agent && agent\Scripts\activate        (Windows)

pip install -r requirements.txt
```

### 2. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` and set at minimum:

```
GROQ_API_KEY=your_groq_api_key_here
```

Get a key at [console.groq.com](https://console.groq.com/keys).

`TAVILY_API_KEY` is optional — without it, research mode simply returns zero evidence instead of failing (get one free at [tavily.com](https://tavily.com) if you want hybrid/news modes to actually cite live sources).

All other variables in `.env.example` are optional tuning knobs (timeouts, retry budgets, rate-limit guards) with sensible defaults already applied in `src/agent/config.py`.

### 3. Run

```bash
python main.py "Write a blog on Self Attention"
```

```bash
python main.py "Latest AI news this week" --as-of 2026-06-29
```

The finished post is written to `output/<sanitized-blog-title>.md`, and progress is logged per node (`[router]`, `[research]`, `[orchestrator]`, `[fanout]`, `[worker:N]`, `[reducer]`).

### Using it from Python / a notebook

```python
from src.agent.runner import run

result = run("Write a blog on Self Attention")
print(result["final"])       # full markdown
print(result["plan"])        # structured outline (Pydantic model)
```

## Configuration reference

All settings are environment variables (see `.env.example`), read once in `src/agent/config.py`. Notable ones:

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Model used for every node. |
| `LLM_TIMEOUT_SECONDS` | `60` | Per-request timeout — fail fast instead of hanging. |
| `RESEARCH_MAX_QUERIES` | `5` | Cap on search queries per run. |
| `RESEARCH_MAX_RESULTS_FOR_LLM` | `20` | Hard cap on raw search results sent to the LLM in one call (TPM safety). |
| `WORKER_STAGGER_SECONDS` | `1.5` | Per-section delay multiplier to spread concurrent worker calls. |
| `RECURSION_LIMIT` | `50` | LangGraph safety net on total graph steps. |
| `OUTPUT_DIR` | `output` | Where finished `.md` posts are saved. |

## Modes at a glance

| Mode | When | Behavior |
|---|---|---|
| `closed_book` | Evergreen concepts/fundamentals | No research; sections are written from model knowledge. |
| `hybrid` | Mostly evergreen but needs fresh examples | Research runs with a ~45-day recency window; relevant sections cite evidence. |
| `open_book` | News/"latest"/"this week"/pricing/policy | Research runs with a strict 7-day recency window; every claim must cite an evidence URL or be marked as unsupported. |

## Extending

- **Swap the LLM provider**: change `build_llm()` in `src/agent/llm.py`.
- **Add a new node**: drop a file in `src/agent/nodes/`, wire it into `src/agent/graph.py`.
- **Change output format**: edit `reducer_node` in `src/agent/nodes/reducer.py`.
- **Add tests**: the package is plain, side-effect-free functions taking a `GraphState`/payload dict and returning a partial state dict — easy to unit test by importing directly from `src.agent.nodes.*`.

## License

MIT — see `LICENSE` (add one if you intend to open-source this).
