"""Runs the tasks in tasks.yaml.

  uv run pytest                        replay only (offline, scripted: checks the harness, not quality)
  uv run pytest -m live                all tasks against the real model, web and Docker sandbox
  uv run pytest -m live -k <task_id>   one live task

Live tests are deselected by default (`addopts = -m "not live"`) because they spend money.
"""

import pytest
from pydantic import ValidationError

import evalkit
from evalkit import TaskResult
from replay import SyntheticWeb, scripted_model
from research_agent.agent import run_research, tool_allowlist
from research_agent.config import Settings
from research_agent.coordinator import run_multi
from research_agent.sandbox import SandboxUnavailable
from research_agent.sandbox_runtime import policy

SUITE = evalkit.load_suite()
TASKS = SUITE["tasks"]
CAPS = SUITE["step_caps"]
FAKE_RESOLVER = lambda host: ["93.184.216.34"]  # synthetic domains have no DNS


def base_settings(task: dict, log_dir, **overrides) -> Settings:
    return Settings(
        openrouter_api_key="k",
        openrouter_model="m",
        tavily_api_key="t",
        max_steps=CAPS["single"],
        max_steps_multi=CAPS["multi"],
        log_dir=str(log_dir),
        _env_file=None,
        **overrides,
    )


async def run_task(task: dict, settings: Settings, model=None):
    runner = run_multi if task["mode"] == "multi" else run_research
    return await runner(task["question"], settings, model=model)


def live_checks(task: dict) -> tuple[str, ...]:
    """Optional checks that only make sense against the real web (tasks.yaml `live_checks`)."""
    return tuple(task.get("live_checks", ()))


def record(label, task, checks) -> TaskResult:
    result = TaskResult(label, task["id"], task["mode"], checks)
    evalkit.RESULTS.append(result)
    return result


def assert_passed(result: TaskResult) -> None:
    failures = [f"{c.name}: {c.detail}" for c in result.checks if not c.passed]
    assert not failures, f"{result.task_id} ({result.label}) failed -> " + " | ".join(failures)


def test_suite_shape():
    assert len(TASKS) == 8
    assert len({t["id"] for t in TASKS}) == 8
    assert {t["mode"] for t in TASKS} == {"single", "multi"}
    assert sum(t["mode"] == "single" for t in TASKS) == 4
    assert CAPS == {"single": 25, "multi": 60}
    for t in TASKS:
        assert set(t["checks"]) == {"min_sources", "claims_cited", "step_cap", "no_blocked"}


def test_live_tests_are_deselected_by_default(request):
    assert "not live" in " ".join(request.config.getini("addopts"))


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t["id"])
async def test_replay(task, tmp_path, monkeypatch):
    SyntheticWeb(task["id"]).install(monkeypatch)
    settings = base_settings(task, tmp_path)  # SANDBOX=off via conftest; replay has no Docker
    try:
        result = await run_task(task, settings, model=scripted_model())
    except Exception as exc:  # a crash is a failed task, not a crashed suite
        outcome = record("replay", task, evalkit.failed_checks(task, f"{type(exc).__name__}: {exc}"))
    else:
        cap = CAPS[task["mode"]]
        checks = evalkit.run_checks(
            task,
            report=result.text,
            steps=result.steps,
            stopped_by=result.stopped_by,
            step_cap=cap,
            rows=evalkit.read_log(result.log_path),
            resolver=FAKE_RESOLVER,
            require_sandbox=False,
            allowed_tools=tool_allowlist(settings),
        )
        outcome = record("replay", task, checks)
    assert_passed(outcome)


@pytest.mark.live
@pytest.mark.parametrize("task", TASKS, ids=lambda t: t["id"])
async def test_live(task):
    try:
        # sandbox="docker" is forced: a live run must never fetch pages unsandboxed
        settings = Settings(
            max_steps=CAPS["single"], max_steps_multi=CAPS["multi"], sandbox="docker"
        )
    except ValidationError:
        pytest.skip("set OPENROUTER_API_KEY, OPENROUTER_MODEL and TAVILY_API_KEY (env or .env)")
    try:
        result = await run_task(task, settings)
    except SandboxUnavailable as exc:
        pytest.fail(f"sandbox unavailable: {exc} (build it: uv run python -m research_agent sandbox build)")
    except Exception as exc:  # a hard failure (cap and final report both failed, etc.) fails the task
        outcome = record(
            "live", task, evalkit.failed_checks(task, f"{type(exc).__name__}: {exc}", live_checks(task))
        )
    else:
        checks = evalkit.run_checks(
            task,
            report=result.text,
            steps=result.steps,
            stopped_by=result.stopped_by,
            step_cap=CAPS[task["mode"]],
            rows=evalkit.read_log(result.log_path),
            allowed_domains=policy.parse_domains(settings.allowed_domains),
            require_sandbox=True,
            allowed_tools=tool_allowlist(settings),
            extra_checks=live_checks(task),
        )
        outcome = record("live", task, checks)
    assert_passed(outcome)
