import asyncio
import json

import httpx
import pytest

from research_agent.fetchers import HttpxFetcher
from research_agent.models import ReadPageInput
from research_agent.sandbox import (
    DockerFetcher,
    DockerSandbox,
    RawResult,
    SandboxUnavailable,
    make_fetcher,
)
from research_agent.config import Settings
from research_agent.tools import Deps, read_page


class StubRunner:
    """Stands in for the docker CLI; records argv and returns canned output."""

    def __init__(self, stdout=b"", stderr=b"", exit_code=0, timed_out=False, delay=0.0):
        self.calls: list[list[str]] = []
        self.result = RawResult(stdout, stderr, exit_code, timed_out)
        self.delay = delay

    async def __call__(self, argv, timeout):
        self.calls.append(argv)
        if self.delay:
            await asyncio.sleep(self.delay)
        return self.result


def ok_payload(**kw):
    return json.dumps({"status": 200, "final_url": "http://x", "text": "hello", "truncated": False, **kw}).encode()


def make_fetcher_stub(runner, **kw):
    events = []
    sandbox = DockerSandbox("img:1", runner=runner, docker_bin="docker")
    fetcher = DockerFetcher(
        sandbox, emit=lambda kind, **f: events.append((kind, f)), **kw
    )
    return fetcher, events


def run_argv(runner):
    return next(c for c in runner.calls if c[1] == "run")


async def test_container_is_hardened_throwaway_without_host_mounts():
    runner = StubRunner(stdout=ok_payload())
    fetcher, _ = make_fetcher_stub(runner)
    await fetcher._run_container("https://example.com/")
    argv = run_argv(runner)
    assert "--rm" in argv and "--read-only" in argv
    joined = " ".join(argv)
    assert "--cap-drop ALL" in joined
    assert "--security-opt no-new-privileges" in joined
    assert "--user 65534" in joined
    assert "--pids-limit 64" in joined
    assert "--pull never" in joined
    assert "--memory 256m" in joined
    assert "-v" not in argv and "--volume" not in argv and "--mount" not in argv
    assert "--privileged" not in argv and "--network" not in argv  # default bridge only
    assert argv[-4:-1] == ["python", "-B", "/app/fetch.py"] and argv[-1] == "https://example.com/"
    assert not any("API_KEY" in a for a in argv)  # no secrets passed in


async def test_fetch_returns_text_and_logs_sandbox_run():
    runner = StubRunner(stdout=ok_payload(text="page text", truncated=True))
    fetcher, events = make_fetcher_stub(runner)
    result = await fetcher.fetch("https://example.com/")
    assert result.text == "page text" and result.truncated and not result.blocked
    kinds = [k for k, _ in events]
    assert kinds == ["sandbox_run"]
    run = events[0][1]
    assert run["purpose"] == "fetch" and run["container"].startswith("ra-") and run["exit_code"] == 0


@pytest.mark.parametrize(
    "url", ["http://127.0.0.1/", "http://169.254.169.254/", "ftp://example.com/", "http://localhost/"]
)
async def test_host_precheck_blocks_without_starting_a_container(url):
    runner = StubRunner()
    fetcher, events = make_fetcher_stub(runner)
    result = await fetcher.fetch(url)
    assert result.blocked and result.reason
    assert runner.calls == []
    assert events[0][0] == "blocked" and events[0][1]["stage"] == "host"
    assert events[0][1]["url"] == url


async def test_container_side_block_is_logged_with_stage_and_hop():
    blocked = json.dumps(
        {"blocked": True, "reason": "non-public address", "url": "http://10.0.0.1/", "hop": 1}
    ).encode()
    runner = StubRunner(stdout=blocked)
    fetcher, events = make_fetcher_stub(runner)
    result = await fetcher._run_container("https://example.com/")
    assert result.blocked
    blocked_event = next(f for k, f in events if k == "blocked")
    assert blocked_event["stage"] == "container" and blocked_event["hop"] == 1
    assert blocked_event["url"] == "http://10.0.0.1/"


async def test_timeout_kills_container_and_returns_error():
    runner = StubRunner(timed_out=True, exit_code=-9)
    fetcher, events = make_fetcher_stub(runner)
    result = await fetcher._run_container("https://example.com/")
    assert "timed out" in result.error
    kill = next(c for c in runner.calls if c[1] == "kill")
    assert kill[2] == run_argv(runner)[3]  # same container name
    assert events[0][1]["timed_out"] is True


async def test_cancellation_kills_container():
    runner = StubRunner(stdout=ok_payload(), delay=5)
    fetcher, _ = make_fetcher_stub(runner)
    task = asyncio.create_task(fetcher._run_container("https://example.com/"))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert any(c[1] == "kill" for c in runner.calls)


@pytest.mark.parametrize(
    "stdout,stderr",
    [(b"", b"docker: Unable to find image 'x' locally"), (b"not json\n", b""), (b"", b"boom")],
)
async def test_garbage_or_missing_output_is_a_typed_error(stdout, stderr):
    runner = StubRunner(stdout=stdout, stderr=stderr, exit_code=125)
    fetcher, _ = make_fetcher_stub(runner)
    result = await fetcher._run_container("https://example.com/")
    assert result.error and not result.blocked and not result.text
    if b"Unable to find image" in stderr:
        assert "sandbox build" in result.error


async def test_docker_missing_fails_closed_not_open():
    class Missing(StubRunner):
        async def __call__(self, argv, timeout):
            raise FileNotFoundError("docker")

    fetcher, _ = make_fetcher_stub(Missing())
    result = await fetcher.fetch("https://example.com/")
    assert result.error and "sandbox unavailable" in result.error and not result.text


async def test_preflight_requires_image():
    fetcher, _ = make_fetcher_stub(StubRunner(stderr=b"Error: No such image: img:1", exit_code=1))
    with pytest.raises(SandboxUnavailable, match="sandbox build"):
        await fetcher.preflight()
    fetcher, _ = make_fetcher_stub(StubRunner(stderr=b"failed to connect to the docker API", exit_code=1))
    with pytest.raises(SandboxUnavailable, match="not reachable"):
        await fetcher.preflight()
    fetcher, _ = make_fetcher_stub(StubRunner(exit_code=0))
    await fetcher.preflight()


def settings(**kw):
    base = dict(openrouter_api_key="k", openrouter_model="m", tavily_api_key="t", _env_file=None)
    return Settings(**{**base, **kw})


async def test_make_fetcher_off_is_logged_and_uses_httpx():
    events = []
    async with httpx.AsyncClient() as client:
        fetcher = await make_fetcher(
            settings(sandbox="off"), client, lambda kind, **f: events.append(kind)
        )
    assert isinstance(fetcher, HttpxFetcher) and events == ["sandbox_disabled"]


async def test_make_fetcher_docker_fails_closed_when_docker_missing(monkeypatch):
    monkeypatch.setattr("research_agent.sandbox.find_docker", lambda explicit=None: None)
    async with httpx.AsyncClient() as client:
        with pytest.raises(SandboxUnavailable, match="Docker was not found"):
            await make_fetcher(settings(sandbox="docker"), client, lambda kind, **f: None)


async def test_read_page_blocked_is_typed_error_and_not_a_citable_source():
    runner = StubRunner()
    fetcher, events = make_fetcher_stub(runner)
    deps = Deps(client=None, tavily_api_key="k", fetcher=fetcher)
    out = await read_page(deps, ReadPageInput(url="http://169.254.169.254/latest"))
    assert out.error.startswith("blocked:") and out.source_id is None
    assert deps.registry.all() == []  # cannot be cited
    assert events[0][0] == "blocked"


async def test_read_page_uses_sandboxed_text():
    fetcher, _ = make_fetcher_stub(StubRunner(stdout=ok_payload(text="sandboxed")))
    deps = Deps(client=None, tavily_api_key="k", fetcher=fetcher)
    out = await read_page(deps, ReadPageInput(url="https://example.com/a"))
    assert out.text == "sandboxed" and out.source_id == 1
