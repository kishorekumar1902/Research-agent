"""Throwaway, locked-down Docker containers for fetching untrusted pages."""

import asyncio
import json
import os
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Awaitable, Callable

import httpx

from .fetchers import FetchResult, Fetcher, HttpxFetcher
from .sandbox_runtime import policy

DEFAULT_IMAGE = "research-agent-sandbox:1"
MAX_OUTPUT_BYTES = 2_000_000
BUILD_HINT = "run: uv run python -m research_agent sandbox build"

HARDENING = [
    "--rm",
    "--pull", "never",
    "--read-only",
    "--tmpfs", "/tmp:size=16m",
    "--cap-drop", "ALL",
    "--security-opt", "no-new-privileges",
    "--user", "65534",
    "--pids-limit", "64",
    "--cpus", "0.5",
]

Emit = Callable[..., None]


class SandboxUnavailable(RuntimeError):
    """Docker, its engine or the sandbox image is missing. Runs fail closed, never fall back."""


@dataclass
class RawResult:
    stdout: bytes
    stderr: bytes
    exit_code: int | None
    timed_out: bool


@dataclass
class SandboxRun:
    raw: RawResult
    container: str
    duration: float


Runner = Callable[[list[str], float], Awaitable[RawResult]]


def find_docker(explicit: str | None = None) -> str | None:
    candidates = [explicit, shutil.which("docker")]
    local = os.environ.get("LOCALAPPDATA")
    if local:
        candidates.append(str(Path(local) / "Programs/DockerDesktop/resources/bin/docker.exe"))
    candidates.append("C:/Program Files/Docker/Docker/resources/bin/docker.exe")
    return next((c for c in candidates if c and Path(c).exists()), None)


def docker_env(docker_bin: str) -> dict[str, str]:
    """Docker's own bin dir must be on PATH for the credential helper used when pulling images."""
    env = os.environ.copy()
    env["PATH"] = str(Path(docker_bin).parent) + os.pathsep + env.get("PATH", "")
    return env


async def _read_capped(stream: asyncio.StreamReader, cap: int) -> bytes:
    data = bytearray()
    while chunk := await stream.read(65536):
        if len(data) < cap:
            data.extend(chunk[: cap - len(data)])
    return bytes(data)


def subprocess_runner(docker_bin: str) -> Runner:
    async def run(argv: list[str], timeout: float) -> RawResult:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=docker_env(docker_bin),
        )
        out = asyncio.create_task(_read_capped(proc.stdout, MAX_OUTPUT_BYTES))
        err = asyncio.create_task(_read_capped(proc.stderr, MAX_OUTPUT_BYTES))
        timed_out = False
        try:
            await asyncio.wait_for(proc.wait(), timeout)
        except asyncio.TimeoutError:
            timed_out = True
            proc.kill()
            await proc.wait()
        except asyncio.CancelledError:
            proc.kill()
            raise
        return RawResult(await out, await err, proc.returncode, timed_out)

    return run


class DockerSandbox:
    def __init__(
        self,
        image: str = DEFAULT_IMAGE,
        *,
        docker_bin: str | None = None,
        timeout: float = 30.0,
        memory: str = "256m",
        runner: Runner | None = None,
    ) -> None:
        self.image = image
        self.docker_bin = find_docker(docker_bin) if runner is None else (docker_bin or "docker")
        self.timeout = timeout
        self.memory = memory
        self._runner = runner

    def _runner_or_raise(self) -> Runner:
        if self._runner:
            return self._runner
        if not self.docker_bin:
            raise SandboxUnavailable("Docker was not found. Install Docker Desktop.")
        return subprocess_runner(self.docker_bin)

    def argv(self, name: str, command: list[str], env: dict[str, str] | None = None) -> list[str]:
        argv = [self.docker_bin or "docker", "run", "--name", name, *HARDENING, "--memory", self.memory]
        for key, value in (env or {}).items():
            argv += ["-e", f"{key}={value}"]
        return [*argv, self.image, *command]

    async def kill(self, name: str) -> None:
        try:
            await self._runner_or_raise()([self.docker_bin or "docker", "kill", name], 10.0)
        except Exception:  # best effort: --rm removes the container once it stops
            pass

    async def run(self, command: list[str], env: dict[str, str] | None = None) -> SandboxRun:
        runner = self._runner_or_raise()
        name = f"ra-{uuid.uuid4().hex[:10]}"
        started = time.monotonic()
        try:
            raw = await runner(self.argv(name, command, env), self.timeout)
        except FileNotFoundError as exc:
            raise SandboxUnavailable(f"Docker not runnable: {exc}") from exc
        except asyncio.CancelledError:
            await self.kill(name)
            raise
        if raw.timed_out:
            await self.kill(name)
        return SandboxRun(raw, name, time.monotonic() - started)

    async def image_present(self) -> bool:
        raw = await self._runner_or_raise()(
            [self.docker_bin or "docker", "image", "inspect", self.image], 30.0
        )
        if raw.exit_code == 0:
            return True
        message = raw.stderr.decode("utf-8", "replace").lower()
        if "no such image" in message or "no such object" in message:
            return False
        raise SandboxUnavailable(f"Docker engine not reachable: {message.strip()[:200]}")


def _last_json(stdout: bytes) -> dict | None:
    for line in reversed(stdout.decode("utf-8", "replace").splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                return None
    return None


class DockerFetcher:
    """Fetches each page in a fresh container; blocked and sandboxed runs are logged via `emit`."""

    def __init__(
        self,
        sandbox: DockerSandbox,
        *,
        allowed_domains: tuple[str, ...] = (),
        max_chars: int = 4000,
        emit: Emit | None = None,
    ) -> None:
        self.sandbox = sandbox
        self.allowed = allowed_domains
        self.max_chars = max_chars
        self.emit = emit or (lambda kind, **fields: None)

    async def preflight(self) -> None:
        if not await self.sandbox.image_present():
            raise SandboxUnavailable(f"Sandbox image {self.sandbox.image} is missing; {BUILD_HINT}")

    async def fetch(self, url: str) -> FetchResult:
        decision = policy.check_url(url, self.allowed)
        if not decision.allowed:
            self.emit("blocked", url=url, reason=decision.reason, stage="host")
            return FetchResult(blocked=True, reason=decision.reason)
        try:
            return await self._run_container(url)
        except SandboxUnavailable as exc:
            return FetchResult(error=f"sandbox unavailable: {exc}")

    async def _run_container(self, url: str) -> FetchResult:
        env = {
            "FETCH_ALLOWED_DOMAINS": ",".join(self.allowed),
            "FETCH_MAX_CHARS": str(self.max_chars),
        }
        run = await self.sandbox.run(["python", "-B", "/app/fetch.py", url], env)
        self.emit(
            "sandbox_run",
            purpose="fetch",
            container=run.container,
            duration=round(run.duration, 3),
            exit_code=run.raw.exit_code,
            timed_out=run.raw.timed_out,
        )
        if run.raw.timed_out:
            return FetchResult(error="fetch failed: sandbox timed out")
        payload = _last_json(run.raw.stdout)
        if payload is None:
            stderr = run.raw.stderr.decode("utf-8", "replace").strip()[:200]
            hint = f"; {BUILD_HINT}" if "unable to find image" in stderr.lower() else ""
            return FetchResult(error=f"sandbox unavailable: no result ({stderr}){hint}")
        if payload.get("blocked"):
            reason = payload.get("reason", "blocked")
            self.emit(
                "blocked",
                url=payload.get("url", url),
                reason=reason,
                stage="container",
                hop=payload.get("hop"),
            )
            return FetchResult(blocked=True, reason=reason)
        if payload.get("error"):
            return FetchResult(error=f"fetch failed: {payload['error']}")
        return FetchResult(
            text=payload.get("text", ""),
            final_url=payload.get("final_url", url),
            truncated=bool(payload.get("truncated")),
        )


async def make_fetcher(settings, client: httpx.AsyncClient, emit: Emit) -> Fetcher:
    """Docker by default (fails closed); SANDBOX=off is an explicit, logged opt-out."""
    if settings.sandbox == "off":
        emit("sandbox_disabled", reason="SANDBOX=off: pages fetched in-process, no isolation or allowlist")
        return HttpxFetcher(client, settings.page_max_chars)
    sandbox = DockerSandbox(
        settings.sandbox_image,
        docker_bin=settings.docker_bin,
        timeout=settings.sandbox_timeout,
        memory=settings.sandbox_memory,
    )
    fetcher = DockerFetcher(
        sandbox,
        allowed_domains=policy.parse_domains(settings.allowed_domains),
        max_chars=settings.page_max_chars,
        emit=emit,
    )
    await fetcher.preflight()
    return fetcher


def repo_root() -> Path:
    for base in [Path.cwd(), *Path.cwd().parents, Path(__file__).resolve().parents[2]]:
        if (base / "sandbox" / "Dockerfile").exists():
            return base
    raise SandboxUnavailable("sandbox/Dockerfile not found; run from the project root")


def build_image(cfg) -> int:
    docker_bin = find_docker(cfg.docker_bin)
    if not docker_bin:
        print("Docker was not found. Install Docker Desktop.")
        return 1
    root = repo_root()
    cmd = [docker_bin, "build", "-f", "sandbox/Dockerfile", "-t", cfg.sandbox_image, "."]
    return subprocess.run(cmd, cwd=root, env=docker_env(docker_bin)).returncode


async def check_sandbox(cfg) -> int:
    """Verify Docker, the image, and the in-container allowlist (a loopback URL must be blocked)."""
    sandbox = DockerSandbox(
        cfg.sandbox_image, docker_bin=cfg.docker_bin, timeout=cfg.sandbox_timeout, memory=cfg.sandbox_memory
    )
    fetcher = DockerFetcher(sandbox, emit=lambda kind, **f: print(f"  [{kind}] {f}"))
    try:
        await fetcher.preflight()
        result = await fetcher._run_container("http://127.0.0.1/")  # bypasses the host pre-check
    except SandboxUnavailable as exc:
        print(f"FAIL: {exc}")
        return 1
    if not result.blocked:
        print(f"FAIL: container did not block loopback: {result}")
        return 1
    print(f"OK: image {cfg.sandbox_image} runs; container blocked loopback ({result.reason})")
    return 0
