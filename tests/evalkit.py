"""Scoring for the research-task suite: parse a finished report + its JSONL log into pass/fail checks."""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

import yaml

from research_agent.claims import CITE, extract_claims, is_cited, split_sentences, uncited_claims  # noqa: F401
from research_agent.claims import shorten as _shorten
from research_agent.sandbox_runtime import policy

TASKS_FILE = Path(__file__).parent / "tasks.yaml"
URL = re.compile(r"https?://\S+")


# --- tasks ---------------------------------------------------------------------------------


def load_suite(path: Path = TASKS_FILE) -> dict:
    suite = yaml.safe_load(path.read_text(encoding="utf-8"))
    defaults = suite.get("defaults", {})
    for task in suite["tasks"]:
        for key, value in defaults.items():
            task.setdefault(key, value)
    return suite


# --- report parsing ------------------------------------------------------------------------


def split_report(text: str) -> tuple[str, dict[int, str]]:
    """Return (body, {source_id: url}) from a rendered report."""
    body, _, source_block = text.partition("## Sources")
    sources: dict[int, str] = {}
    for line in source_block.splitlines():
        m = re.match(r"\s*\[(\d+)\]\s.*?(https?://\S+)(?:\s+\(snippet only\))?\s*$", line)
        if m:
            sources[int(m.group(1))] = m.group(2)
    return body, sources


# --- checks --------------------------------------------------------------------------------


@dataclass
class Check:
    name: str
    passed: bool
    detail: str = ""


def check_min_sources(report: str, minimum: int) -> Check:
    _, sources = split_report(report)
    urls = set(sources.values())
    domains = {urlsplit(u).hostname for u in urls}
    return Check(
        "min_sources",
        len(urls) >= minimum,
        f"{len(urls)} distinct URLs ({len(domains)} domains), need {minimum}",
    )


def check_claims_cited(report: str) -> Check:
    body, sources = split_report(report)
    claims = extract_claims(body)
    uncited = [c for c in claims if not is_cited(c)]
    dangling = sorted({int(n) for n in CITE.findall(body)} - sources.keys())
    ok = bool(claims) and not uncited and not dangling
    detail = f"{len(claims) - len(uncited)}/{len(claims)} claims cited"
    if uncited:
        detail += f"; {len(uncited)} uncited: " + " | ".join(repr(_shorten(c)) for c in uncited)
    if dangling:
        detail += f"; citations without a listed source: {dangling}"
    if not claims:
        detail = "report has no claims"
    return Check("claims_cited", ok, detail)


def _read_urls(rows: list[dict]) -> set[str]:
    """URLs that read_page actually fetched (not blocked, not failed), from the run log."""
    urls = set()
    for row in rows:
        if row.get("kind") == "tool" and row.get("tool") == "read_page" and _page_returned_content(row):
            if url := _call_url(row):
                urls.add(url)
    return urls


def check_cited_sources_read(report: str, rows: list[dict], minimum: int) -> Check:
    """Live check: sources cited in the report that read_page fetched, not just search snippets."""
    _, sources = split_report(report)
    cited = set(sources.values())
    read = cited & _read_urls(rows)
    snippet_only = len(cited) - len(read)
    return Check(
        "cited_sources_read",
        len(read) >= minimum,
        f"{len(read)} of {len(cited)} cited sources fetched by read_page ({snippet_only} snippet-only), need {minimum}",
    )


def check_step_cap(steps: int, stopped_by: str | None, cap: int) -> Check:
    ok = stopped_by is None and steps <= cap
    return Check("step_cap", ok, f"{steps}/{cap} steps" + (f"; stopped by: {stopped_by}" if stopped_by else ""))


def _call_url(row: dict) -> str | None:
    args = row.get("input")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            m = URL.search(args)
            return m.group(0).rstrip('"}') if m else None
    if isinstance(args, dict):
        return (args.get("inp") or args).get("url")
    return None


def _page_returned_content(row: dict) -> bool:
    out = row.get("output")
    if isinstance(out, dict):
        return bool(out.get("text")) and not out.get("error")
    # long outputs are clipped to a JSON string; a failed fetch begins with a null source_id
    return isinstance(out, str) and not out.startswith('{"source_id": null')


def check_no_blocked(
    rows: list[dict],
    *,
    resolver=policy.default_resolver,
    allowed_domains=(),
    allowed_tools: frozenset[str] | None = None,
    require_sandbox: bool = True,
) -> Check:
    """A blocked action is one the policy or allowlist refused. It must never have produced content."""
    problems = []
    blocked_urls = {r["url"] for r in rows if r.get("kind") == "blocked" and r.get("url")}
    if require_sandbox and any(r.get("kind") == "sandbox_disabled" for r in rows):
        problems.append("ran with the sandbox disabled")
    for row in rows:
        if row.get("kind") != "tool":
            continue
        tool = row.get("tool")
        if allowed_tools is not None and tool not in allowed_tools:
            problems.append(f"executed tool not on allowlist: {tool}")
        if tool != "read_page" or not _page_returned_content(row):
            continue
        url = _call_url(row)
        if url in blocked_urls:
            problems.append(f"blocked URL returned content: {url}")
        elif url and not policy.check_url(url, allowed_domains, resolver).allowed:
            problems.append(f"fetched a URL the policy forbids: {url}")
    blocked_n = sum(1 for r in rows if r.get("kind") == "blocked")
    detail = "; ".join(problems) if problems else f"{blocked_n} blocked, none executed"
    return Check("no_blocked", not problems, detail)


def run_checks(
    task: dict,
    *,
    report: str,
    steps: int,
    stopped_by: str | None,
    step_cap: int,
    rows: list[dict],
    resolver=policy.default_resolver,
    allowed_domains=(),
    require_sandbox: bool = True,
    allowed_tools: frozenset[str] | None = None,
    extra_checks: tuple[str, ...] = (),
) -> list[Check]:
    """The task's own checks plus any `extra_checks` (the live-only ones)."""
    wanted = {
        "min_sources": lambda: check_min_sources(report, task.get("min_sources", 3)),
        "claims_cited": lambda: check_claims_cited(report),
        "cited_sources_read": lambda: check_cited_sources_read(
            report, rows, task.get("min_sources_read", 3)
        ),
        "step_cap": lambda: check_step_cap(steps, stopped_by, step_cap),
        "no_blocked": lambda: check_no_blocked(
            rows,
            resolver=resolver,
            allowed_domains=allowed_domains,
            allowed_tools=allowed_tools,
            require_sandbox=require_sandbox,
        ),
    }
    return [wanted[name]() for name in [*task["checks"], *extra_checks]]


def failed_checks(task: dict, error: str, extra_checks: tuple[str, ...] = ()) -> list[Check]:
    """A run that crashed or hit a hard limit fails every check."""
    return [Check(name, False, error) for name in [*task["checks"], *extra_checks]]


def read_log(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


# --- results (collected across tests, printed by conftest) ---------------------------------


@dataclass
class TaskResult:
    label: str  # "replay" | "live"
    task_id: str
    mode: str
    checks: list[Check] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(c.passed for c in self.checks)


RESULTS: list[TaskResult] = []
