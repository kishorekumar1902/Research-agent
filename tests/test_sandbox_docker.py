"""Real-container tests. Auto-skipped unless Docker is running and the image is built
(`uv run python -m research_agent sandbox build`)."""

import socket
import subprocess

import pytest

from research_agent.config import SandboxConfig
from research_agent.sandbox import (
    DockerFetcher,
    DockerSandbox,
    check_sandbox,
    docker_env,
    find_docker,
)

pytestmark = pytest.mark.docker

CFG = SandboxConfig(_env_file=None)
DOCKER = find_docker(CFG.docker_bin)


def _image_ready() -> bool:
    if not DOCKER:
        return False
    try:
        done = subprocess.run(
            [DOCKER, "image", "inspect", CFG.sandbox_image],
            capture_output=True,
            env=docker_env(DOCKER),
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return done.returncode == 0


if not _image_ready():
    pytest.skip("Docker engine or sandbox image not available", allow_module_level=True)


def containers_named_ra() -> list[str]:
    out = subprocess.run(
        [DOCKER, "ps", "-a", "--filter", "name=ra-", "--format", "{{.Names}}"],
        capture_output=True,
        text=True,
        env=docker_env(DOCKER),
    )
    return out.stdout.split()


def sandbox(**kw) -> DockerSandbox:
    return DockerSandbox(CFG.sandbox_image, docker_bin=DOCKER, **kw)


async def test_check_command_passes():
    assert await check_sandbox(CFG) == 0


async def test_container_blocks_loopback_and_metadata_and_logs_it():
    events = []
    fetcher = DockerFetcher(sandbox(), emit=lambda kind, **f: events.append((kind, f)))
    # call the container directly so the host pre-check cannot do the blocking
    for url in ["http://127.0.0.1/", "http://169.254.169.254/latest/meta-data/"]:
        result = await fetcher._run_container(url)
        assert result.blocked, url
    blocked = [f for k, f in events if k == "blocked"]
    assert len(blocked) == 2 and all(b["stage"] == "container" for b in blocked)


async def test_container_is_nonroot_readonly_and_has_no_secrets():
    run = await sandbox().run(
        ["python", "-B", "-c", "import os; print(os.getuid(), sorted(os.environ))"]
    )
    uid, _, env = run.raw.stdout.decode().partition(" ")
    assert uid == "65534"
    assert "OPENROUTER" not in env and "TAVILY" not in env  # (GPG_KEY is the base image's own)

    write = await sandbox().run(["python", "-B", "-c", "open('/app/x', 'w')"])
    assert write.raw.exit_code != 0 and b"Read-only" in write.raw.stderr


async def test_container_image_has_the_current_clean_text_code():
    # rebuild the image after editing sandbox_runtime/: uv run python -m research_agent sandbox build
    code = (
        "import cleantext; print(cleantext.html_to_text("
        "'<title>T</title><nav>Menu</nav><div>Outside</div><main><p>Inside</p><aside>Side</aside></main>'))"
    )
    run = await sandbox().run(["python", "-B", "-c", code])
    assert run.raw.stdout.decode().strip() == "Inside", run.raw.stderr.decode()


async def test_container_is_removed_after_run_and_after_timeout():
    before = set(containers_named_ra())
    await sandbox().run(["python", "-B", "-c", "print(1)"])
    slow = await sandbox(timeout=3).run(["python", "-B", "-c", "import time; time.sleep(60)"])
    assert slow.raw.timed_out
    assert set(containers_named_ra()) == before  # --rm plus docker kill left nothing behind


def _internet() -> bool:
    try:
        socket.getaddrinfo("example.com", 443)
        return True
    except OSError:
        return False


@pytest.mark.skipif(not _internet(), reason="needs internet")
async def test_public_page_is_fetched_as_clean_text():
    events = []
    fetcher = DockerFetcher(sandbox(), emit=lambda kind, **f: events.append(kind))
    result = await fetcher.fetch("https://example.com/")
    assert result.text and "<" not in result.text and not result.blocked and not result.error
    assert "sandbox_run" in events
