import asyncio
import re
from dataclasses import dataclass, field

import httpx

from .models import (
    PageContent,
    ReadPageInput,
    Report,
    ReportInput,
    ReportOutput,
    SearchInput,
    SearchOutput,
    SearchResult,
    Source,
)
from .claims import rejection_message, uncited_claims
from .fetchers import Fetcher, HttpxFetcher

TAVILY_URL = "https://api.tavily.com/search"
CITATION_RE = re.compile(r"\[(\d+)\]")


class SourceRegistry:
    """Assigns stable numbers to URLs seen during a run."""

    def __init__(self) -> None:
        self._by_url: dict[str, Source] = {}

    def register(self, url: str, title: str = "") -> Source:
        existing = self._by_url.get(url)
        if existing:
            if title and not existing.title:
                existing.title = title
            return existing
        source = Source(id=len(self._by_url) + 1, url=url, title=title)
        self._by_url[url] = source
        return source

    def get(self, source_id: int) -> Source | None:
        return next((s for s in self._by_url.values() if s.id == source_id), None)

    def all(self) -> list[Source]:
        return list(self._by_url.values())


@dataclass
class Deps:
    client: httpx.AsyncClient
    tavily_api_key: str = ""
    page_max_chars: int = 4000
    search_provider: str = "tavily"  # "tavily" or "duckduckgo" (keyless)
    search_fallback: bool = False  # retry a failed Tavily search on DuckDuckGo
    registry: SourceRegistry = field(default_factory=SourceRegistry)
    report: Report | None = None
    gathered: list[str] = field(default_factory=list)  # material for a forced final report
    snippets: dict[int, str] = field(default_factory=dict)  # source_id -> search snippet
    fetcher: Fetcher | None = None  # defaults to in-process HttpxFetcher
    last_rejection: str | None = None  # why the latest report was rejected (for error messages)


def _duckduckgo(query: str, max_results: int) -> list[dict]:
    """Keyless web search. Returns Tavily-shaped results (url, title, content)."""
    from ddgs import DDGS  # imported here so the Tavily setup doesn't need it

    hits = DDGS().text(query, max_results=max_results) or []
    return [
        {"url": h["href"], "title": h.get("title", ""), "content": h.get("body", "")}
        for h in hits
        if h.get("href")
    ]


async def _search_raw(deps: Deps, inp: SearchInput) -> list[dict]:
    if deps.search_provider == "duckduckgo":
        # ddgs is synchronous, so run it in a thread to keep parallel searchers concurrent.
        return await asyncio.to_thread(_duckduckgo, inp.query, inp.max_results)
    resp = await deps.client.post(
        TAVILY_URL,
        json={
            "api_key": deps.tavily_api_key,
            "query": inp.query,
            "max_results": inp.max_results,
        },
    )
    resp.raise_for_status()
    return resp.json().get("results", [])


async def search(deps: Deps, inp: SearchInput) -> SearchOutput:
    try:
        raw = await _search_raw(deps, inp)
    except Exception as exc:  # tools return typed errors rather than raising
        if not (deps.search_fallback and deps.search_provider == "tavily"):
            return SearchOutput(error=f"search failed ({deps.search_provider}): {exc}")
        try:
            raw = await asyncio.to_thread(_duckduckgo, inp.query, inp.max_results)
        except Exception as exc2:
            return SearchOutput(error=f"search failed (tavily: {exc}; duckduckgo: {exc2})")
    results = []
    for r in raw:
        src = deps.registry.register(r["url"], r.get("title", ""))
        results.append(
            SearchResult(
                source_id=src.id,
                title=r.get("title", ""),
                url=r["url"],
                snippet=r.get("content", ""),
            )
        )
        deps.snippets[src.id] = r.get("content", "")
        deps.gathered.append(f"[{src.id}] {r.get('title', '')} ({r['url']}): {r.get('content', '')}")
    return SearchOutput(results=results)


async def read_page(deps: Deps, inp: ReadPageInput) -> PageContent:
    fetcher = deps.fetcher or HttpxFetcher(deps.client, deps.page_max_chars)
    result = await fetcher.fetch(inp.url)
    if result.blocked:
        return PageContent(url=inp.url, error=f"blocked: {result.reason}")
    if result.error:
        return PageContent(url=inp.url, error=result.error)
    src = deps.registry.register(inp.url)
    src.read = True
    deps.gathered.append(f"[{src.id}] page {inp.url}: {result.text}")
    return PageContent(
        source_id=src.id, url=inp.url, text=result.text, truncated=result.truncated
    )


_SOURCES_HEADING = re.compile(
    r"^\s*(?:#{1,6}\s*|\*\*|__)?\s*(?:sources?|references?)\s*:?\s*(?:\*\*|__)?\s*:?\s*$",
    re.IGNORECASE,
)


# "**Sources:** [1] ...; [2] ..." / "Sources: [1] ..." on ONE line: the label, a colon, and a list that
# starts with [n]. So a sentence that merely starts with the word "Sources" is never mistaken for one.
_SOURCES_INLINE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:\*\*|__)?\s*(?:sources?|references?)\s*"
    r"(?::\s*(?:\*\*|__)?|(?:\*\*|__)\s*:)\s*\[\d+\]",
    re.IGNORECASE,
)
_RULE = re.compile(r"^\s*([-*_])(?:\s*\1){2,}\s*$")  # --- / *** / ___


def leading_h1(text: str) -> str | None:
    """The text of the first non-blank line if it is a `# Title` heading."""
    first = next((line for line in text.strip().splitlines() if line.strip()), "")
    return first.lstrip("#").strip() if re.match(r"^#\s+\S", first) else None


def clean_body(body: str) -> str:
    """Drop the model's own leading H1 and trailing Sources/References section.

    Report.render adds the one title and the one generated source list. A Sources heading that is
    followed by another heading is real content and stays. Citations [n] are never touched."""
    lines = body.strip().splitlines()
    first = next((i for i, line in enumerate(lines) if line.strip()), None)
    if first is not None and re.match(r"^#\s+\S", lines[first]):
        del lines[first]
    headings = [
        i for i, line in enumerate(lines) if _SOURCES_HEADING.match(line) or _SOURCES_INLINE.match(line)
    ]
    if headings and not any(line.lstrip().startswith("#") for line in lines[headings[-1] + 1 :]):
        lines = lines[: headings[-1]]
        while lines and (not lines[-1].strip() or _RULE.match(lines[-1])):
            lines.pop()  # the "---" the model put in front of its source list
    return "\n".join(lines).strip()


def write_report(deps: Deps, inp: ReportInput, check_claims: bool = False) -> ReportOutput:
    """Every report path (tool, structured output, plain-text fallback, multi-agent writer) ends
    here, so the framing is stripped once, before citations are checked and the report is built.

    With `check_claims`, every sentence / table row must also carry a [n]; the rejection lists the
    ones that don't. Nothing is committed to deps.report unless all checks pass."""
    body = clean_body(inp.body)
    cited = sorted({int(n) for n in CITATION_RE.findall(body)})
    problems = []
    if not cited:
        problems.append("report must cite at least one source as [n]")
    else:
        unknown = [n for n in cited if deps.registry.get(n) is None]
        if unknown:
            problems.append(f"citations without a retrieved source: {unknown}")
        if check_claims and (uncited := uncited_claims(body)):
            problems.append(rejection_message(uncited))
    if problems:
        deps.last_rejection = "\n".join(problems)
        return ReportOutput(error=deps.last_rejection)
    deps.last_rejection = None
    sources = [deps.registry.get(n) for n in cited]
    report = Report(title=inp.title, body=body, sources=sources)
    deps.report = report
    return ReportOutput(report=report)
