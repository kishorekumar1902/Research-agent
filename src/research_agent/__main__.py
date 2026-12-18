import asyncio
import sys

from .agent import ReportNotProducedError, run_research
from .config import SandboxConfig, Settings
from .coordinator import run_multi
from .sandbox import SandboxUnavailable, build_image, check_sandbox


def main() -> None:
    args = sys.argv[1:]
    if args[:1] == ["sandbox"]:
        action = args[1] if len(args) > 1 else ""
        if action == "build":
            sys.exit(build_image(SandboxConfig()))
        if action == "check":
            sys.exit(asyncio.run(check_sandbox(SandboxConfig())))
        sys.exit("usage: python -m research_agent sandbox build|check")

    multi = "--multi" in args
    question = " ".join(a for a in args if a != "--multi")
    if not question:
        sys.exit('usage: python -m research_agent [--multi] "question"')
    runner = run_multi if multi else run_research
    try:
        result = asyncio.run(runner(question, Settings()))
    except ReportNotProducedError as exc:
        sys.exit(f"No report produced: {exc}")
    except SandboxUnavailable as exc:
        sys.exit(f"Sandbox unavailable: {exc}\n(set SANDBOX=off to fetch pages unsandboxed)")
    print(result.text)
    print(
        f"\n[run] steps={result.steps} tokens={result.tokens} cost=${result.cost:.4f} "
        f"stopped_by={result.stopped_by or 'completed'}"
    )
    if result.by_agent:
        print(f"[run] requests by agent: {result.by_agent}")
    print(f"[run] log: {result.log_path}")


if __name__ == "__main__":
    main()
