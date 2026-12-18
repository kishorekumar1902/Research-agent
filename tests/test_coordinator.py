import asyncio
import json
import re
import time

import httpx
import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from research_agent.agent import RunLimitError
from research_agent.config import Settings
from research_agent.coordinator import run_multi
from research_agent.subagents import READER_PROMPT, UNTRUSTED_PAGE_CONTENT, WRITER_PROMPT

SEARCH_RESULTS = {
    "q1": ["http://a1", "http://shared"],
    "q2": ["http://a2", "http://shared"],
    "q3": ["http://slow", "http://a3"],
}
SEARCH_DELAY = {"q1": 0.05, "q2": 0.05, "q3": 0.4}
PAGE_DELAY = 0.2
USAGE = RequestUsage(input_tokens=10, output_tokens=5)


class Net:
    """Mock Tavily + page server that records page fetches and concurrency."""

    def __init__(self, fail=()):
        self.fail = set(fail)
        self.fetches: list[str] = []
        self.active = 0
        self.max_active = 0

    async def handler(self, req: httpx.Request) -> httpx.Response:
        if req.url.host == "api.tavily.com":
            query = json.loads(req.content)["query"]
            await asyncio.sleep(SEARCH_DELAY[query])
            results = [
                {"title": f"T {u}", "url": u, "content": f"snippet {u}"}
                for u in SEARCH_RESULTS[query]
            ]
            return httpx.Response(200, json={"results": results})
        url = str(req.url).rstrip("/")
        self.fetches.append(url)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            await asyncio.sleep(PAGE_DELAY)
        finally:
            self.active -= 1
        if url in self.fail:
            return httpx.Response(404)
        return httpx.Response(200, text=f"<p>facts from {url}</p>")


def scripted_model(bad_citation=False, usage=USAGE):
    def fn(messages, info: AgentInfo) -> ModelResponse:
        out = info.output_tools[0]
        props = out.parameters_json_schema["properties"]
        returns = [p for m in messages for p in m.parts if isinstance(p, ToolReturnPart)]
        prompt = next(
            p.content for m in messages for p in m.parts if isinstance(p, UserPromptPart)
        )
        if "queries" in props:  # planner
            return ModelResponse(
                parts=[ToolCallPart(out.name, {"queries": ["q1", "q2", "q3"]})], usage=usage
            )
        if "selected_source_ids" in props:  # searcher
            if not returns:
                query = prompt.split("Sub-question:")[1].strip()
                return ModelResponse(
                    parts=[ToolCallPart("search", {"inp": {"query": query}})], usage=usage
                )
            content = returns[0].content
            results = content.results if hasattr(content, "results") else content["results"]
            ids = [getattr(r, "source_id", None) or r["source_id"] for r in results]
            return ModelResponse(
                parts=[ToolCallPart(out.name, {"selected_source_ids": ids})], usage=usage
            )
        if "bullets" in props:  # reader
            if not returns:
                url = re.search(r"http://\S+", prompt).group(0)
                return ModelResponse(
                    parts=[ToolCallPart("read_page", {"inp": {"url": url}})], usage=usage
                )
            return ModelResponse(
                parts=[ToolCallPart(out.name, {"bullets": ["a fact"]})], usage=usage
            )
        # writer
        ids = re.findall(r"\[(\d+)\]", prompt)
        cites = "[999]" if bad_citation else "".join(f"[{i}]" for i in dict.fromkeys(ids))
        return ModelResponse(
            parts=[ToolCallPart(out.name, {"title": "R", "body": f"Fact {cites}."})], usage=usage
        )

    return FunctionModel(fn)


@pytest.fixture
def net(monkeypatch):
    holder = {}

    def install(fail=()):
        holder["net"] = Net(fail)
        real = httpx.AsyncClient

        def factory(*a, **kw):
            kw["transport"] = httpx.MockTransport(holder["net"].handler)
            return real(*a, **kw)

        monkeypatch.setattr("research_agent.coordinator.httpx.AsyncClient", factory)
        return holder["net"]

    return install


def make_settings(tmp_path, **kw) -> Settings:
    base = dict(
        openrouter_api_key="k",
        openrouter_model="m",
        tavily_api_key="t",
        log_dir=str(tmp_path),
        _env_file=None,
    )
    return Settings(**{**base, **kw})


def read_log(result):
    return [json.loads(line) for line in open(result.log_path, encoding="utf-8")]


def parse_report(text: str) -> tuple[set[int], dict[int, str]]:
    body, _, sources = text.partition("## Sources")
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", body)}
    listed = {int(m.group(1)): m.group(2) for m in re.finditer(r"\[(\d+)\] .*?(http://\S+)", sources)}
    return cited, listed


async def test_pipeline_produces_cited_report_and_reads_each_url_once(tmp_path, net):
    n = net(fail=["http://a3"])  # one failed fetch must not abort the run
    started = time.monotonic()
    result = await asyncio.wait_for(
        run_multi("question", make_settings(tmp_path), model=scripted_model()), timeout=20
    )
    elapsed = time.monotonic() - started

    cited, listed = parse_report(result.text)
    assert cited and cited <= listed.keys()  # every citation maps to a listed source
    assert set(listed.values()) <= {u for urls in SEARCH_RESULTS.values() for u in urls}
    assert len(set(listed.values())) == len(listed)  # numbers map to distinct URLs
    assert n.fetches.count("http://shared") == 1  # deduped across searchers
    assert sorted(set(n.fetches)) == sorted(n.fetches)
    assert not result.stopped_by and "Partial report" not in result.text
    assert {"planner", "writer"} <= result.by_agent.keys()
    assert any(k.startswith("searcher#") for k in result.by_agent)
    assert elapsed < 1.2  # sequential would be ~1.5s


async def test_searching_and_reading_overlap_and_every_line_has_agent(tmp_path, net):
    net()
    result = await run_multi("question", make_settings(tmp_path), model=scripted_model())
    rows = read_log(result)
    assert all(r["agent"] for r in rows)
    first_reader = min(r["ts"] for r in rows if r["agent"].startswith("reader#"))
    slow_searcher_done = max(r["ts"] for r in rows if r["agent"].startswith("searcher#"))
    assert first_reader < slow_searcher_done  # a reader started while a searcher was still running


async def test_reader_pool_and_page_limits(tmp_path, net):
    n = net()
    await run_multi(
        "question",
        make_settings(tmp_path, max_readers=2, max_pages=3),
        model=scripted_model(),
    )
    assert n.max_active == 2
    assert len(n.fetches) <= 3


@pytest.mark.parametrize(
    "max_steps",
    [3, 9],  # 3 trips during searching; 9 trips while readers are running or idle
)
async def test_step_cap_does_not_hang_and_still_writes_partial_report(tmp_path, net, max_steps):
    net()
    result = await asyncio.wait_for(
        run_multi(
            "question",
            make_settings(tmp_path, max_steps_multi=max_steps),
            model=scripted_model(),
        ),
        timeout=10,
    )
    assert result.stopped_by
    assert "Partial report" in result.text
    assert any(r["kind"] == "cap" for r in read_log(result))


async def test_token_cap_is_aggregate_across_subagents(tmp_path, net):
    net()
    model = scripted_model(usage=RequestUsage(input_tokens=40, output_tokens=20))
    result = await asyncio.wait_for(
        run_multi("question", make_settings(tmp_path, max_total_tokens=250), model=model),
        timeout=10,
    )
    assert result.stopped_by and "token" in result.stopped_by.lower()
    assert "Partial report" in result.text


async def test_writer_citing_unretrieved_source_fails_after_one_retry(tmp_path, net):
    net()
    with pytest.raises(RunLimitError):
        await asyncio.wait_for(
            run_multi("question", make_settings(tmp_path), model=scripted_model(bad_citation=True)),
            timeout=10,
        )


def test_reader_and_writer_prompts_mark_page_content_untrusted():
    assert UNTRUSTED_PAGE_CONTENT in READER_PROMPT
    assert UNTRUSTED_PAGE_CONTENT in WRITER_PROMPT
