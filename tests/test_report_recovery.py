"""The single agent must end with a valid report even when the model answers in plain text."""

import json

import httpx
import pytest
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.usage import RequestUsage

from research_agent.agent import REMINDER, ReportNotProducedError, run_research, strip_model_framing
from research_agent.config import Settings

USAGE = RequestUsage(input_tokens=10, output_tokens=5)


@pytest.fixture(autouse=True)
def mock_web(monkeypatch):
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"results": [{"title": "T", "url": "http://a", "content": "snippet"}]}
        )

    real = httpx.AsyncClient

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real(*args, **kwargs)

    monkeypatch.setattr("research_agent.agent.httpx.AsyncClient", factory)


def settings(tmp_path, **kw) -> Settings:
    base = dict(
        openrouter_api_key="k", openrouter_model="m", tavily_api_key="t",
        log_dir=str(tmp_path), _env_file=None,
    )
    return Settings(**{**base, **kw})


def search(info):
    return ModelResponse(parts=[ToolCallPart("search", {"inp": {"query": "q"}})], usage=USAGE)


def text(content):
    return lambda info: ModelResponse(parts=[TextPart(content)], usage=USAGE)


def report(body):
    return lambda info: ModelResponse(
        parts=[ToolCallPart(info.output_tools[0].name, {"title": "R", "body": body})], usage=USAGE
    )


def scripted(steps, seen=None):
    remaining = iter(steps)

    def fn(messages, info):
        if seen is not None:
            seen.append(messages)
        return next(remaining)(info)

    return FunctionModel(fn)


def log_rows(result_or_dir):
    path = max(result_or_dir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


async def test_text_ending_gets_one_reminder_and_then_succeeds(tmp_path):
    seen = []
    long_text = "Here is my full report in chat. " * 50
    model = scripted([search, text(long_text), report("Fact from the page [1].")], seen)
    result = await run_research("q", settings(tmp_path), model=model)

    assert "Fact from the page [1]." in result.text and "[1] T - http://a" in result.text
    assert result.stopped_by is None and result.steps == 3  # search, text, reminded report
    prompts = [
        p.content for m in seen[-1] for p in m.parts if isinstance(p, UserPromptPart)
    ]
    assert REMINDER in prompts  # the model really was reminded, with its history intact

    rows = log_rows(tmp_path)
    reminder = next(r for r in rows if r["kind"] == "report_reminder")
    assert reminder["final_text"] == long_text and reminder["tools_called"] == {"search": 1}
    assert not [r for r in rows if r["kind"] == "report_failed"]


async def test_text_twice_raises_with_the_final_text_and_tools_called(tmp_path):
    model = scripted([search, text("First attempt text."), text("Second attempt, still no citations.")])
    with pytest.raises(ReportNotProducedError) as caught:
        await run_research("q", settings(tmp_path), model=model)

    err = caught.value
    assert err.final_text == "Second attempt, still no citations."
    assert err.tools_called == {"search": 1}
    message = str(err)
    assert "Second attempt, still no citations." in message
    assert "search x1" in message and "citation" in message

    failed = next(r for r in log_rows(tmp_path) if r["kind"] == "report_failed")
    assert failed["final_text"] == "Second attempt, still no citations."
    assert failed["tools_called"] == {"search": 1}


async def test_text_after_reminder_is_accepted_if_it_passes_the_citation_check(tmp_path):
    cited = "Findings:\n- The page states a sourced claim [1]."
    model = scripted([search, text("First attempt, no citations."), text(cited)])
    result = await run_research("q", settings(tmp_path), model=model)
    assert "The page states a sourced claim [1]." in result.text
    kinds = {r["kind"] for r in log_rows(tmp_path)}
    assert "report_reminder" in kinds and "report_failed" not in kinds


FRAMED = (
    "# My Own Title\n\n"
    "Findings:\n"
    "- The page states a sourced claim [1].\n\n"
    "## Sources\n"
    "[1] T - http://a\n"
)


async def test_fallback_text_gets_one_title_and_one_source_list(tmp_path):
    model = scripted([search, text("First attempt, no citations."), text(FRAMED)])
    result = await run_research("q", settings(tmp_path), model=model)
    lines = result.text.splitlines()
    assert [ln for ln in lines if ln.startswith("# ")] == ["# My Own Title"]  # one title, the model's
    assert lines.count("## Sources") == 1
    assert result.text.count("http://a") == 1  # the model's own list was replaced by the registry's
    assert "The page states a sourced claim [1]." in result.text


@pytest.mark.parametrize(
    "heading", ["## Sources", "### References", "**Sources**", "**References:**", "Sources:", "# Source"]
)
def test_strip_model_framing_removes_trailing_source_sections(heading):
    title, body = strip_model_framing(f"# T\n\nClaim one is made here [1].\n\n{heading}\n- [1] http://a\n")
    assert title == "T" and body == "Claim one is made here [1]."


def test_strip_model_framing_leaves_other_text_alone():
    # no H1: the first line is the title and the body is kept whole
    title, body = strip_model_framing("Plain start of the report.\n\nA claim [1].")
    assert title == "Plain start of the report." and body == "Plain start of the report.\n\nA claim [1]."
    # a Sources heading that is NOT the last section is real content, not the trailing list
    kept = "# T\n\n## Sources\nWe discuss sources here [1].\n\n## Conclusion\nDone [1]."
    assert strip_model_framing(kept)[1] == "## Sources\nWe discuss sources here [1].\n\n## Conclusion\nDone [1]."
    # only the leading H1 is taken; a later H1-looking heading stays in the body
    assert strip_model_framing("# A\n\ntext [1].\n\n# B\n\nmore [1].")[1] == "text [1].\n\n# B\n\nmore [1]."


async def test_structured_report_with_bad_citation_is_retried_once(tmp_path):
    model = scripted([search, report("Cites nothing real [9]."), report("Now it is real [1].")])
    result = await run_research("q", settings(tmp_path), model=model)
    assert "Now it is real [1]." in result.text
    assert "report_reminder" not in {r["kind"] for r in log_rows(tmp_path)}  # no reminder needed


async def test_structured_report_failing_twice_raises_with_what_the_model_sent(tmp_path):
    model = scripted([search, report("Bad one [9]."), report("Still bad [9].")])
    with pytest.raises(ReportNotProducedError) as caught:
        await run_research("q", settings(tmp_path), model=model)
    assert "Still bad [9]." in str(caught.value) and caught.value.tools_called["search"] == 1
    assert any(r["kind"] == "report_failed" for r in log_rows(tmp_path))


async def test_reminder_counts_toward_the_step_cap(tmp_path):
    # cap of 2 steps: search + text use them up, so the reminder is refused by the cap and the
    # run falls back to the existing partial-report path instead of looping
    model = scripted([search, text("Chat text, no report."), report("Fact [1].")])
    result = await run_research("q", settings(tmp_path, max_steps=2), model=model)
    assert result.stopped_by and "Partial report" in result.text
