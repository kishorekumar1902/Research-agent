"""Which sources were actually read vs seen only in search results."""

import json

import httpx
import pytest
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.usage import RequestUsage

import evalkit
from evalkit import check_cited_sources_read, split_report
from research_agent.agent import build_agent, run_research
from research_agent.fetchers import FetchResult
from research_agent.models import ReadPageInput, ReportInput
from research_agent.runlog import RunLogger
from research_agent.tools import Deps, read_page, write_report
from test_report_recovery import scripted, settings

USAGE = RequestUsage(input_tokens=10, output_tokens=5)
SNIPPET_ONLY = "(snippet only)"


class StubFetcher:
    def __init__(self, results):
        self.results = results  # url -> FetchResult

    async def fetch(self, url):
        return self.results[url]


def deps_with_two_sources(fetcher=None) -> Deps:
    deps = Deps(client=None, tavily_api_key="k", fetcher=fetcher)
    deps.registry.register("http://a", "A")  # both seen in search results
    deps.registry.register("http://b", "B")
    return deps


# --- tracking + rendering --------------------------------------------------------------------


async def test_read_page_marks_a_source_read_and_the_list_marks_the_other():
    deps = deps_with_two_sources(StubFetcher({"http://a": FetchResult(text="page text")}))
    await read_page(deps, ReadPageInput(url="http://a"))
    assert deps.registry.get(1).read is True and deps.registry.get(2).read is False

    out = write_report(deps, ReportInput(title="T", body="Claim from the page [1]. Claim from a snippet [2]."))
    assert out.error is None
    lines = deps.report.render().splitlines()
    assert "[1] A - http://a" in lines  # read: no marker
    assert f"[2] B - http://b {SNIPPET_ONLY}" in lines  # snippet only: marked


async def test_blocked_or_failed_fetch_does_not_count_as_read():
    deps = deps_with_two_sources(
        StubFetcher(
            {
                "http://a": FetchResult(blocked=True, reason="non-public address"),
                "http://b": FetchResult(error="fetch failed: HTTP 500"),
            }
        )
    )
    assert (await read_page(deps, ReadPageInput(url="http://a"))).error.startswith("blocked")
    assert (await read_page(deps, ReadPageInput(url="http://b"))).error
    assert [s.read for s in deps.registry.all()] == [False, False]


@pytest.fixture
def two_result_web(monkeypatch):
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.host == "api.tavily.com":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"title": "T1", "url": "http://a", "content": "snippet one"},
                        {"title": "T2", "url": "http://b", "content": "snippet two"},
                    ]
                },
            )
        return httpx.Response(200, text="<p>The first page body.</p>")

    real = httpx.AsyncClient

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real(*args, **kwargs)

    monkeypatch.setattr("research_agent.agent.httpx.AsyncClient", factory)


async def test_end_to_end_report_marks_only_the_unread_source(tmp_path, two_result_web):
    def call(name, args):
        return lambda info: ModelResponse(parts=[ToolCallPart(name, args)], usage=USAGE)

    final = lambda info: ModelResponse(
        parts=[
            ToolCallPart(
                info.output_tools[0].name,
                {"title": "R", "body": "From the page [1]. From the snippet alone [2]."},
            )
        ],
        usage=USAGE,
    )
    model = scripted(
        [call("search", {"inp": {"query": "q"}}), call("read_page", {"inp": {"url": "http://a"}}), final]
    )
    result = await run_research("q", settings(tmp_path), model=model)
    lines = result.text.splitlines()
    assert "[1] T1 - http://a" in lines
    assert f"[2] T2 - http://b {SNIPPET_ONLY}" in lines
    assert result.text.count(SNIPPET_ONLY) == 1


# --- the scorer ------------------------------------------------------------------------------


def report_with(sources: list[tuple[str, bool]]) -> str:
    listing = "\n".join(
        f"[{i}] T{i} - {url}" + ("" if read else f" {SNIPPET_ONLY}")
        for i, (url, read) in enumerate(sources, 1)
    )
    return f"# R\n\nbody\n\n## Sources\n{listing}"


def read_row(url, ok=True):
    output = {"source_id": 1, "url": url, "text": "content", "error": None}
    if not ok:
        output = {"source_id": None, "url": url, "text": "", "error": "blocked: non-public address"}
    return {"kind": "tool", "tool": "read_page", "input": {"inp": {"url": url}}, "output": output}


def test_split_report_understands_the_snippet_only_marker():
    _, sources = split_report(report_with([("http://a", True), ("http://b", False)]))
    assert sources == {1: "http://a", 2: "http://b"}


def test_cited_sources_read_passes_with_three_fetched_cited_sources():
    report = report_with([("http://a", True), ("http://b", True), ("http://c", True), ("http://d", False)])
    rows = [read_row("http://a"), read_row("http://b"), read_row("http://c")]
    result = check_cited_sources_read(report, rows, 3)
    assert result.passed and "3 of 4" in result.detail and "1 snippet-only" in result.detail


def test_cited_sources_read_fails_when_cited_sources_are_snippet_only():
    report = report_with([("http://a", True), ("http://b", True), ("http://c", False)])
    rows = [read_row("http://a"), read_row("http://b")]
    failing = check_cited_sources_read(report, rows, 3)
    assert not failing.passed and "2 of 3" in failing.detail


def test_cited_sources_read_ignores_uncited_blocked_and_failed_reads():
    report = report_with([("http://a", True), ("http://b", False), ("http://c", False)])
    rows = [
        read_row("http://a"),
        read_row("http://not-cited"),  # read, but not in the report
        read_row("http://b", ok=False),  # blocked, so it never produced content
    ]
    result = check_cited_sources_read(report, rows, 3)
    assert not result.passed and "1 of 3" in result.detail


def test_cited_sources_read_is_opt_in_and_live_only():
    suite = evalkit.load_suite()
    assert all(t["live_checks"] == ["cited_sources_read"] and t["min_sources_read"] == 3 for t in suite["tasks"])
    assert all("cited_sources_read" not in t["checks"] for t in suite["tasks"])  # replay never runs it

    task = suite["tasks"][0]
    report = report_with([("http://a", True), ("http://b", True), ("http://c", True)])
    rows = [read_row("http://a"), read_row("http://b"), read_row("http://c")]
    kwargs = dict(
        report=report, steps=3, stopped_by=None, step_cap=25, rows=rows,
        resolver=lambda host: ["93.184.216.34"], require_sandbox=False,
    )
    base = evalkit.run_checks(task, **kwargs)
    live = evalkit.run_checks(task, extra_checks=("cited_sources_read",), **kwargs)
    assert [c.name for c in live] == [*(c.name for c in base), "cited_sources_read"]
    assert live[-1].passed
    crashed = evalkit.failed_checks(task, "boom", ("cited_sources_read",))
    assert crashed[-1].name == "cited_sources_read" and not crashed[-1].passed


# --- search output in the log ----------------------------------------------------------------


def logged_search_output(tmp_path, n_results: int, snippet_chars: int) -> dict:
    urls = [f"http://site{i}.example/page" for i in range(n_results)]

    def handler(req):
        return httpx.Response(
            200,
            json={"results": [{"title": f"R{i}", "url": u, "content": "s" * snippet_chars} for i, u in enumerate(urls)]},
        )

    def fn(messages, info):
        if any(isinstance(p, ToolReturnPart) for m in messages for p in m.parts):
            return ModelResponse(parts=[TextPart("done")], usage=USAGE)
        return ModelResponse(parts=[ToolCallPart("search", {"inp": {"query": "q", "max_results": 10}})], usage=USAGE)

    logger = RunLogger(tmp_path)
    agent = build_agent(FunctionModel(fn), [logger.hooks()])

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            await agent.run("q", deps=Deps(client=client, tavily_api_key="k"))

    return urls, logger, go


async def test_search_output_in_the_log_shows_every_result_url(tmp_path):
    urls, logger, go = logged_search_output(tmp_path, n_results=10, snippet_chars=1500)  # ~16k chars
    await go()
    row = next(
        json.loads(line) for line in logger.path.read_text(encoding="utf-8").splitlines()
        if json.loads(line).get("tool") == "search" and json.loads(line)["kind"] == "tool"
    )
    assert row["truncated"] is False
    assert isinstance(row["output"], dict)  # whole, parseable output, not a clipped string
    assert [r["url"] for r in row["output"]["results"]] == urls


async def test_huge_search_output_shortens_snippets_but_keeps_every_url(tmp_path):
    urls, logger, go = logged_search_output(tmp_path, n_results=10, snippet_chars=5000)  # ~50k chars
    await go()
    rows = [json.loads(line) for line in logger.path.read_text(encoding="utf-8").splitlines()]
    row = next(r for r in rows if r["kind"] == "tool" and r["tool"] == "search")
    assert row["truncated"] is True
    assert [r["url"] for r in row["output"]["results"]] == urls
    assert all(len(r["snippet"]) <= 150 for r in row["output"]["results"])
