# Plan: run the research agent for free (MVP)

**Main path:** OpenRouter's free model and Tavily's free plan.
**Backup:** a small Hugging Face model on your GPU (`qwen3:4b` through Ollama) and keyless DuckDuckGo search.
Each step gets one simple test. We move to the next step only after you approve it.

Status key: ☐ not started · ◐ code drafted · ☑ done and tested

| # | Step | One test | Where | Status |
|---|---|---|---|---|
| 0 | Baseline: the original code passes its tests | `uv run pytest` | here | ☑ 207 passed, replay 8/8. 3 sandbox tests fail here only because my workspace has no DNS, and they pass with a fake lookup. |
| 1 | Settings: `MODEL_PROVIDER`, `FALLBACK_PROVIDER`, `LOCAL_MODEL`, `HF_*`, `SEARCH_PROVIDER`, `SEARCH_FALLBACK` | `tests/test_free_setup.py` + full suite | here | ☑ 223 passed (16 new), no original test broke |
| 2 | Model backup: an OpenRouter error such as 429 switches to the local model | a fake OpenRouter returns 429 and the answer comes from the fake local model | here | ☑ 18 Dec: the test passes; OpenRouter was tried first and the local model answered |
| 3 | Search backup: when Tavily fails, search uses DuckDuckGo | a fake Tavily fails and the results come from DuckDuckGo | here | ☑ 18 Dec: the test passes; DuckDuckGo results get source numbers |
| 4 | Dependencies (`huggingface`, `ddgs`) and docs (`.env.example`, README) | `uv sync` plus the full suite | here | ☑ 18 Dec: a fresh `uv sync` works and all modules import. Full suite: 228 passed (210 original + 18 new), replay 8/8. That count uses the fake DNS lookup, and without it the same 3 DNS-only tests fail. `.env.example` lists every setting. |
| 5 | Your PC: install Ollama, `ollama pull qwen3:4b`, fill in `.env` | one question with `uv run python -m research_agent "..."` gives a cited report | your PC | ☐ |
| 6 | Your PC: check the backup | set a wrong `OPENROUTER_API_KEY`, run one question, and the report still comes out | your PC | ☐ |

**Optional, later:** run the live task suite (`uv run pytest -m live`), only when you say so.

**Note:** once OpenRouter's daily limit is hit, its client retries twice before the backup takes over, which adds a few seconds to each request. That's fine for an MVP.
