import json

import httpx
import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

import research_agent.tools as tools_mod
from research_agent.agent import RunLimitError, run_research
from research_agent.config import Settings


def make_settings(tmp_path, **kw) -> Settings:
    base = dict(
        openrouter_api_key="k",
        openrouter_model="m",
        tavily_api_key="t",
        log_dir=str(tmp_path),
        _env_file=None,
    )
    return Settings(**{**base, **kw})


@pytest.fixture(autouse=True)
def mock_http(monkeypatch):
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"results": [{"title": "T", "url": "http://a", "content": "snip"}]}
        )

    real = httpx.AsyncClient

    def factory(*a, **kw):
        kw["transport"] = httpx.MockTransport(handler)
        return real(*a, **kw)

    monkeypatch.setattr("research_agent.agent.httpx.AsyncClient", factory)


def looping_model(usage: RequestUsage, final_body="Fact [1]."):
    """Searches forever; when called without tools (forced final), returns a report."""

    def fn(messages, info: AgentInfo) -> ModelResponse:
        if not info.function_tools:  # the tool-less forced-final agent
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        info.output_tools[0].name, {"title": "Partial", "body": final_body}
                    )
                ],
                usage=usage,
            )
        return ModelResponse(
            parts=[ToolCallPart("search", {"inp": {"query": "q"}})], usage=usage
        )

    return FunctionModel(fn)


def read_log(result):
    return [json.loads(line) for line in open(result.log_path, encoding="utf-8")]


async def test_max_steps_stops_and_forces_partial_report(tmp_path):
    settings = make_settings(tmp_path, max_steps=3)
    result = await run_research(
        "q", settings, model=looping_model(RequestUsage(input_tokens=10, output_tokens=5))
    )
    assert "Partial report" in result.text
    assert "[1] T - http://a" in result.text
    assert result.stopped_by
    kinds = [r["kind"] for r in read_log(result)]
    assert "cap" in kinds and kinds[-1] == "final_report"


async def test_forced_report_goes_through_citation_check(tmp_path):
    settings = make_settings(tmp_path, max_steps=2)
    model = looping_model(RequestUsage(input_tokens=1, output_tokens=1), final_body="Bad [9].")
    with pytest.raises(RunLimitError, match="citation"):
        await run_research("q", settings, model=model)


async def test_token_cap_trips_without_cost(tmp_path):
    settings = make_settings(tmp_path, max_total_tokens=100)
    result = await run_research(
        "q", settings, model=looping_model(RequestUsage(input_tokens=40, output_tokens=20))
    )
    assert result.stopped_by and "token" in result.stopped_by.lower()


async def test_estimated_cost_budget_trips(tmp_path):
    settings = make_settings(
        tmp_path, budget_usd=0.3, price_in_per_m=1000, price_out_per_m=1000
    )
    result = await run_research(
        "q", settings, model=looping_model(RequestUsage(input_tokens=100, output_tokens=100))
    )
    assert "budget" in result.stopped_by
    model_rows = [r for r in read_log(result) if r["kind"] == "model"]
    assert model_rows[0]["cost_source"] == "estimated"


async def test_unknown_cost_is_logged_as_unknown(tmp_path):
    settings = make_settings(tmp_path, max_steps=2)
    result = await run_research(
        "q", settings, model=looping_model(RequestUsage(input_tokens=1, output_tokens=1))
    )
    model_rows = [r for r in read_log(result) if r["kind"] == "model"]
    assert model_rows and all(r["cost"] is None and r["cost_source"] == "unknown" for r in model_rows)
