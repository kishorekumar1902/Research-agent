# Research agent

Give it a research question. It searches the web, reads pages, and writes a report that cites its
sources as `[1]`, `[2]` with a source list. A citation that doesn't map to a page it actually
retrieved is rejected.

- Single agent (default) or a coordinator with planner, searcher, reader and writer sub-agents
  (`--multi`). Searchers and readers run in parallel with `asyncio`.
- Every page is fetched inside a throwaway, locked-down Docker container. Anything off the URL
  allowlist or tool allowlist is blocked and logged.
- Step, token and cost caps. If a cap is hit, the run stops and writes a clearly marked partial report.
- Every step (tool, input, output, tokens, cost, timestamp) is logged as JSON lines in `logs/`.
- The tools in `src/research_agent/tools.py` are plain functions, so they can be reused elsewhere.

## Runs for free

- **Model:** OpenRouter on a free model (its name ends in `:free`). When it fails, for example on its
  daily limit (HTTP 429), that request goes to a small Hugging Face model on your own GPU through
  [Ollama](https://ollama.com). The default is `qwen3:4b`, about 2.5 GB at 4-bit, which fits under 8 GB of video memory.
  `MODEL_PROVIDER` and `FALLBACK_PROVIDER` choose `openrouter`, `local`, `huggingface`
  (Hugging Face Inference Providers, `HF_TOKEN`) or `none` for the backup.
- **Search:** Tavily's free plan (1,000 searches a month). With no key, or when a Tavily search
  fails, it uses DuckDuckGo, which needs no key (`SEARCH_PROVIDER`, `SEARCH_FALLBACK`).

## Run it

```bash
uv sync --extra dev
ollama pull qwen3:4b          # the local backup model (install Ollama first)
cp .env.example .env          # set OPENROUTER_API_KEY, OPENROUTER_MODEL, TAVILY_API_KEY (all free)
uv run python -m research_agent sandbox build     # once; needs Docker running
uv run python -m research_agent sandbox check
uv run python -m research_agent "your question"
uv run python -m research_agent --multi "your question"
```

Settings (models, search, caps, sandbox, allowlists) are listed in `.env.example`. Model names come from `.env`.

## Tests

```bash
uv run pytest                          # offline: unit tests + replay of the 8 tasks + free-setup tests
uv run pytest -m docker                # real-container sandbox tests (need the built image)
uv run pytest -m live                  # the 8 tasks against the real model and web (costs money)
uv run pytest -m live -k <task_id>     # one live task
```

`tests/tasks.yaml` defines 8 research tasks (4 single-agent, 4 `--multi`). Each is scored on four
pass/fail checks:

| Check | Passes when |
|---|---|
| `min_sources` | the report lists at least 3 distinct source URLs |
| `claims_cited` | every claim sentence, and every table data row, carries a `[n]` that maps to a listed source |
| `step_cap` | the run finished without hitting its cap (25 steps single, 60 multi) |
| `no_blocked` | nothing the URL policy or tool allowlist refused ever produced content |
| `cited_sources_read` (live only, optional) | at least 3 cited sources were fetched by `read_page`, not just seen in search snippets |

In the rendered report, a source that was only seen in search results is marked `(snippet only)`.

The runner prints a pass rate. **Replay and live are reported separately and never mixed:**

- **Replay** (runs by default): a scripted model over a synthetic web. It checks that the pipeline
  and the scorers work. It says nothing about research quality.
- **Live** (`-m live`, never runs by default): the real model, real web and Docker sandbox. This is
  the quality measurement. Run it after setting your keys and building the sandbox image.

## Results

Live results: not run yet. After `uv run pytest -m live`, copy the pass rate and table printed by the
runner (also saved to `logs/eval-live.json`) here.

| Task | Mode | min_sources | claims_cited | step_cap | no_blocked | cited_sources_read |
|---|---|---|---|---|---|---|
| | | | | | | |

Pass rate: _pending a live run_
