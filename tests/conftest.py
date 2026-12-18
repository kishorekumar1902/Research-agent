import json
from pathlib import Path

import pytest

import evalkit


@pytest.fixture(autouse=True)
def _tests_use_httpx_fetcher(monkeypatch):
    """Existing tests mock HTTP in-process; Docker and live tests pass sandbox="docker" explicitly."""
    monkeypatch.setenv("SANDBOX", "off")


LABELS = {
    "replay": "REPLAY (scripted model, synthetic web: checks the harness and scorers, NOT research quality)",
    "live": "LIVE (real model, real web, Docker sandbox)",
}


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    """Print a pass rate per label. Replay and live results are never mixed."""
    for label, title in LABELS.items():
        results = [r for r in evalkit.RESULTS if r.label == label]
        if not results:
            continue
        passed = sum(r.passed for r in results)
        terminalreporter.section(f"Research tasks - {title}")
        names = [c.name for c in results[0].checks]
        terminalreporter.write_line(f"{'task':24} {'mode':7} " + " ".join(f"{n:13}" for n in names) + " result")
        for r in results:
            cells = " ".join(f"{('PASS' if c.passed else 'FAIL'):13}" for c in r.checks)
            terminalreporter.write_line(f"{r.task_id:24} {r.mode:7} {cells} {'PASS' if r.passed else 'FAIL'}")
            for c in r.checks:
                if not c.passed:
                    terminalreporter.write_line(f"    {c.name}: {c.detail}")
        total = len(evalkit.load_suite()["tasks"])
        scope = "" if len(results) == total else f" ({len(results)} of {total} tasks selected)"
        terminalreporter.write_line(
            f"{label} pass rate: {passed}/{len(results)} ({100 * passed / len(results):.0f}%){scope}", bold=True
        )
        out = Path("logs")
        out.mkdir(exist_ok=True)
        (out / f"eval-{label}.json").write_text(
            json.dumps(
                {
                    "label": label,
                    "passed": passed,
                    "total": len(results),
                    "tasks": [
                        {
                            "id": r.task_id,
                            "mode": r.mode,
                            "passed": r.passed,
                            "checks": {c.name: {"passed": c.passed, "detail": c.detail} for c in r.checks},
                        }
                        for r in results
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
