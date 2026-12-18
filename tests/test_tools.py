import httpx
import pytest
from pydantic import ValidationError

from research_agent.models import ReadPageInput, ReportInput, SearchInput
from research_agent.tools import Deps, read_page, search, write_report


def make_deps(handler, **kw) -> Deps:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return Deps(client=client, tavily_api_key="k", **kw)


def test_input_validation():
    with pytest.raises(ValidationError):
        SearchInput(query="")
    with pytest.raises(ValidationError):
        SearchInput(query="x", max_results=99)


async def test_search_parses_and_registers():
    def handler(req):
        return httpx.Response(
            200,
            json={"results": [{"title": "T", "url": "http://a", "content": "snip"}]},
        )

    deps = make_deps(handler)
    out = await search(deps, SearchInput(query="q"))
    assert out.error is None
    assert out.results[0].source_id == 1
    assert deps.registry.get(1).url == "http://a"


async def test_search_error_is_returned():
    deps = make_deps(lambda req: httpx.Response(500))
    out = await search(deps, SearchInput(query="q"))
    assert out.error and not out.results


async def test_read_page_strips_and_truncates():
    page = "<html><script>bad()</script><body><p>Hello &amp; world</p>" + "x" * 50 + "</body></html>"
    deps = make_deps(lambda req: httpx.Response(200, text=page), page_max_chars=20)
    out = await read_page(deps, ReadPageInput(url="http://p"))
    assert out.text.startswith("Hello & world")
    assert "bad" not in out.text
    assert out.truncated and len(out.text) == 20
    assert out.source_id == 1


async def test_read_page_error():
    deps = make_deps(lambda req: httpx.Response(404))
    out = await read_page(deps, ReadPageInput(url="http://p"))
    assert out.error and out.source_id is None


def test_write_report_rejects_unknown_and_missing_citations():
    deps = make_deps(lambda req: httpx.Response(200))
    deps.registry.register("http://a", "A")
    assert write_report(deps, ReportInput(title="t", body="no cites")).error
    assert write_report(deps, ReportInput(title="t", body="claim [2]")).error
    assert deps.report is None


def test_write_report_appends_source_list():
    deps = make_deps(lambda req: httpx.Response(200))
    deps.registry.register("http://a", "A")
    deps.registry.register("http://b", "B")
    out = write_report(deps, ReportInput(title="Title", body="Fact [1]."))
    assert out.error is None
    text = deps.report.render()
    assert "## Sources" in text and "[1] A - http://a" in text
    assert "http://b" not in text
