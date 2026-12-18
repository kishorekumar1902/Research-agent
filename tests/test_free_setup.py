"""Free setup (PLAN.md): main/backup model and search settings. Offline."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock

import httpx
import pytest
from pydantic import ValidationError
from pydantic_ai import Agent

from research_agent import tools
from research_agent.agent import make_model
from research_agent.config import Settings
from research_agent.models import SearchInput

KEYS = [
    "MODEL_PROVIDER", "FALLBACK_PROVIDER", "OPENROUTER_API_KEY", "OPENROUTER_MODEL",
    "LOCAL_BASE_URL", "LOCAL_MODEL", "HF_TOKEN", "HF_MODEL", "HF_INFERENCE_PROVIDER",
    "SEARCH_PROVIDER", "SEARCH_FALLBACK", "TAVILY_API_KEY",
]


@pytest.fixture
def env(monkeypatch, tmp_path):
    """A clean environment with no .env file, so only what a test sets is seen."""
    monkeypatch.chdir(tmp_path)
    for key in KEYS:
        monkeypatch.delenv(key, raising=False)

    def set_env(**values):
        for key, value in values.items():
            monkeypatch.setenv(key, value)

    return set_env


OPENROUTER = {"OPENROUTER_API_KEY": "k", "OPENROUTER_MODEL": "some/model:free"}


# --- Step 1: settings ---

def test_defaults(env):
    env(**OPENROUTER)
    s = Settings()
    assert s.model_provider == "openrouter"
    assert s.fallback_provider == "local"
    assert s.local_model == "qwen3:4b"
    assert s.local_base_url == "http://localhost:11434/v1"
    assert s.hf_inference_provider == "auto"
    assert s.search_provider == "auto"
    assert s.search_fallback is True


@pytest.mark.parametrize(
    "values, missing",
    [
        ({}, ["OPENROUTER_API_KEY", "OPENROUTER_MODEL"]),
        ({"OPENROUTER_API_KEY": "k"}, ["OPENROUTER_MODEL"]),
        ({"MODEL_PROVIDER": "huggingface", "FALLBACK_PROVIDER": "none"}, ["HF_TOKEN", "HF_MODEL"]),
        ({**OPENROUTER, "FALLBACK_PROVIDER": "huggingface"}, ["HF_TOKEN", "HF_MODEL"]),
        ({**OPENROUTER, "LOCAL_MODEL": ""}, ["LOCAL_MODEL"]),
        ({**OPENROUTER, "SEARCH_PROVIDER": "tavily"}, ["TAVILY_API_KEY"]),
    ],
)
def test_missing_keys_are_named(env, values, missing):
    env(**values)
    with pytest.raises(ValidationError) as exc:
        Settings()
    message = str(exc.value)
    for key in missing:
        assert key in message
    for key in {"OPENROUTER_API_KEY", "OPENROUTER_MODEL", "HF_TOKEN", "HF_MODEL", "LOCAL_MODEL",
                "TAVILY_API_KEY"} - set(missing):
        assert f" {key}" not in message.split("need these set in .env:")[-1]


@pytest.mark.parametrize(
    "values",
    [
        OPENROUTER,  # openrouter + local backup: local needs no key
        {"MODEL_PROVIDER": "local", "FALLBACK_PROVIDER": "none"},  # fully keyless
        {"MODEL_PROVIDER": "huggingface", "HF_TOKEN": "hf_x", "HF_MODEL": "Qwen/Qwen2.5-7B-Instruct"},
    ],
)
def test_only_chosen_backends_need_keys(env, values):
    env(**values)
    Settings()  # does not raise


def test_bad_provider_name_rejected(env):
    env(**OPENROUTER, MODEL_PROVIDER="gpt")
    with pytest.raises(ValidationError):
        Settings()


@pytest.mark.parametrize(
    "values, expected",
    [
        ({}, "duckduckgo"),
        ({"TAVILY_API_KEY": "t"}, "tavily"),
        ({"TAVILY_API_KEY": "t", "SEARCH_PROVIDER": "duckduckgo"}, "duckduckgo"),
        ({"TAVILY_API_KEY": "t", "SEARCH_PROVIDER": "tavily"}, "tavily"),
    ],
)
def test_search_choice(env, values, expected):
    env(**OPENROUTER, **values)
    assert Settings().resolved_search == expected


def test_env_file_is_read(env, tmp_path):
    (tmp_path / ".env").write_text(
        "MODEL_PROVIDER=local\nFALLBACK_PROVIDER=none\nLOCAL_MODEL=llama3.2:3b\nSEARCH_FALLBACK=false\n"
    )
    s = Settings()
    assert (s.model_provider, s.local_model, s.search_fallback) == ("local", "llama3.2:3b", False)


# --- Step 2: model backup ---

def _fake_chat_server(status: int, answer: str, calls: list):
    """A tiny OpenAI-compatible server on 127.0.0.1 that returns `status` or one chat answer."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            calls.append(answer)
            body = json.dumps(
                {"error": {"message": "rate limited"}} if status != 200 else {
                    "id": "x", "object": "chat.completion", "created": 0, "model": "m",
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": answer}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                }
            ).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("retry-after", "0")
            self.end_headers()
            self.wfile.write(body)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_port}/v1"


def test_openrouter_429_falls_back_to_local_model(env, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    calls: list[str] = []
    openrouter, openrouter_url = _fake_chat_server(429, "from openrouter", calls)
    local, local_url = _fake_chat_server(200, "from local", calls)
    try:
        env(**OPENROUTER, OPENROUTER_BASE_URL=openrouter_url, LOCAL_BASE_URL=local_url)
        result = Agent(make_model(Settings())).run_sync("hi")
    finally:
        openrouter.shutdown()
        local.shutdown()
    assert result.output == "from local"
    assert "from openrouter" in calls  # OpenRouter was tried first


# --- Step 3: search backup ---

async def test_tavily_failure_falls_back_to_duckduckgo():
    tavily_down = httpx.MockTransport(lambda request: httpx.Response(432, json={"detail": "limit"}))
    async with httpx.AsyncClient(transport=tavily_down) as client:
        deps = tools.Deps(client=client, tavily_api_key="t", search_fallback=True)
        with mock.patch("ddgs.DDGS") as ddgs:
            ddgs.return_value.text.return_value = [
                {"href": "https://example.org/a", "title": "A", "body": "snippet"}
            ]
            out = await tools.search(deps, SearchInput(query="q"))
    assert out.error is None
    assert [(r.source_id, r.url) for r in out.results] == [(1, "https://example.org/a")]
