"""The full report is logged once, and the run ends as soon as a report is accepted."""

import json

import httpx
import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart

from replay import SyntheticWeb, scripted_model
from research_agent.agent import run_research
from research_agent.coordinator import run_multi
from research_agent.tools import clean_body
from test_report_recovery import USAGE, report, scripted, search, settings, text

LONG_BODY = "".join(f"Claim number {i} is stated in the page here [1]. " for i in range(80))  # ~4k chars


@pytest.fixture
def mock_web(monkeypatch):
    """One search result (http://a). Not autouse, so the multi-agent test can use its own web."""

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"results": [{"title": "T", "url": "http://a", "content": "snippet"}]}
        )

    real = httpx.AsyncClient

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real(*args, **kwargs)

    monkeypatch.setattr("research_agent.agent.httpx.AsyncClient", factory)


def write_report_call(body):
    return lambda info: ModelResponse(
        parts=[ToolCallPart("write_report", {"inp": {"title": "R", "body": body}})], usage=USAGE
    )


def boom(info):
    raise AssertionError("the model was called after the report was accepted")


def log_rows(tmp_path):
    path = max(tmp_path.glob("*.jsonl"), key=lambda p: p.stat().st_mtime)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def report_events(rows):
    return [r for r in rows if r["kind"] == "report"]


# --- 2. the full report is logged in one `report` event --------------------------------------


def test_the_long_body_really_exceeds_the_clip_limit():
    assert len(LONG_BODY) > 2500


async def test_write_report_path_logs_the_whole_report_once(tmp_path, mock_web):
    model = scripted([search, write_report_call(LONG_BODY), boom])
    await run_research("q", settings(tmp_path), model=model)
    rows = log_rows(tmp_path)

    events = report_events(rows)
    assert len(events) == 1
    event = events[0]
    assert event["body"] == clean_body(LONG_BODY) and len(event["body"]) > 2500  # nothing clipped
    assert event["title"] == "R" and event["partial"] is False
    assert [(s["id"], s["url"]) for s in event["sources"]] == [(1, "http://a")]

    # other tool outputs keep the 2,000-char limit: the write_report row is clipped
    tool_row = next(r for r in rows if r["kind"] == "tool" and r["tool"] == "write_report")
    assert tool_row["truncated"] is True and len(tool_row["output"]) <= 2000


async def test_structured_output_path_logs_the_whole_report_once(tmp_path, mock_web):
    await run_research("q", settings(tmp_path), model=scripted([search, report(LONG_BODY)]))
    events = report_events(log_rows(tmp_path))
    assert len(events) == 1 and events[0]["body"] == clean_body(LONG_BODY)


async def test_plain_text_recovery_path_logs_the_whole_report_once(tmp_path, mock_web):
    model = scripted([search, text("chat text, no report"), text(LONG_BODY)])
    await run_research("q", settings(tmp_path), model=model)
    events = report_events(log_rows(tmp_path))
    assert len(events) == 1 and events[0]["body"] == clean_body(LONG_BODY)


async def test_capped_run_logs_the_partial_report_once(tmp_path, mock_web):
    model = scripted([search, text("Chat text, no report."), report("Fact [1].")])
    await run_research("q", settings(tmp_path, max_steps=2), model=model)
    events = report_events(log_rows(tmp_path))
    assert len(events) == 1 and events[0]["partial"] is True


async def test_multi_agent_run_logs_the_writers_report_once(tmp_path, monkeypatch):
    SyntheticWeb("topic").install(monkeypatch)
    result = await run_multi("a question", settings(tmp_path), model=scripted_model())
    events = report_events(log_rows(tmp_path))
    assert len(events) == 1 and events[0]["agent"] == "writer"
    assert events[0]["body"] in result.text and len(events[0]["sources"]) >= 3


# --- 3. the run ends once write_report succeeds ----------------------------------------------


async def test_run_ends_after_write_report_without_another_model_call(tmp_path, mock_web):
    # `boom` would fail the test if the model were asked for a third step
    model = scripted([search, write_report_call("Fact from the page [1]."), boom])
    result = await run_research("q", settings(tmp_path), model=model)

    assert "Fact from the page [1]." in result.text
    assert result.steps == 2 and result.tokens == 2 * 15  # search + write_report, nothing more
    rows = log_rows(tmp_path)
    assert len([r for r in rows if r["kind"] == "model"]) == 2
    assert [r["tool"] for r in rows if r["kind"] == "tool"] == ["search", "write_report"]
    called = [c["tool"] for r in rows if r["kind"] == "model" for c in r["tool_calls"]]
    assert "final_result" not in called  # the report was not produced a second time


async def test_a_rejected_write_report_does_not_end_the_run(tmp_path, mock_web):
    model = scripted(
        [search, write_report_call("Cites a ghost [9]."), write_report_call("Now it is real [1]."), boom]
    )
    result = await run_research("q", settings(tmp_path), model=model)
    assert "Now it is real [1]." in result.text and result.steps == 3
    outputs = [r["output"] for r in log_rows(tmp_path) if r["kind"] == "tool" and r["tool"] == "write_report"]
    assert "citations without a retrieved source" in json.dumps(outputs[0])  # first attempt bounced
    assert len(outputs) == 2


async def test_plain_text_recovery_still_works_and_also_ends_after_the_report(tmp_path, mock_web):
    model = scripted([search, text("I wrote it in chat."), write_report_call("Reminded report [1]."), boom])
    result = await run_research("q", settings(tmp_path), model=model)
    assert "Reminded report [1]." in result.text and result.steps == 3
    kinds = [r["kind"] for r in log_rows(tmp_path)]
    assert "report_reminder" in kinds and kinds.count("report") == 1


async def test_failure_still_raises_when_no_report_is_ever_accepted(tmp_path, mock_web):
    from research_agent.agent import ReportNotProducedError

    model = scripted([search, text("chat one"), text("chat two, still no citations")])
    with pytest.raises(ReportNotProducedError):
        await run_research("q", settings(tmp_path), model=model)
    assert report_events(log_rows(tmp_path)) == []  # no report, no report event
