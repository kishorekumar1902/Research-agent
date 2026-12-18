import asyncio

import httpx
from pydantic_ai import UsageLimits
from pydantic_ai.exceptions import UnexpectedModelBehavior, UsageLimitExceeded
from pydantic_ai.usage import RunUsage

from . import subagents
from .agent import (
    FINAL_MAX_REQUESTS,
    RunLimitError,
    RunResult,
    make_model,
    tool_allowlist,
    usage_limits,
)
from .config import Settings
from .runlog import RunLogger
from .sandbox import make_fetcher
from .tools import Deps


def _material(deps: Deps, notes: dict[int, list[str]]) -> str:
    """Notes where a page was read, otherwise the search snippet, keyed by source number."""
    lines = []
    for src in deps.registry.all():
        bullets = notes.get(src.id)
        if bullets:
            lines.append(f"[{src.id}] {src.title} ({src.url})")
            lines += [f"  - {b}" for b in bullets]
        elif deps.snippets.get(src.id):
            lines.append(f"[{src.id}] {src.title} ({src.url}): {deps.snippets[src.id]}")
    return "\n".join(lines) or "(nothing was retrieved)"


async def run_multi(question: str, settings: Settings, model=None) -> RunResult:
    """Planner -> concurrent searchers feeding a pool of readers through a queue -> writer.

    All sub-agents share one Deps, one RunLogger and one RunUsage, so the step, token and cost
    caps are totals across the whole run.
    """
    model = model or make_model(settings)
    allowed = tool_allowlist(settings)
    logger = RunLogger(
        settings.log_dir,
        budget_usd=settings.budget_usd,
        price_in_per_m=settings.price_in_per_m,
        price_out_per_m=settings.price_out_per_m,
        allowed_tools=allowed,
    )
    limits = usage_limits(settings, max_steps=settings.max_steps_multi)
    usage = RunUsage()
    queue: asyncio.Queue[tuple[int, str] | None] = asyncio.Queue()
    queued: set[int] = set()
    notes: dict[int, list[str]] = {}
    page_no = 0

    async with httpx.AsyncClient(timeout=settings.http_timeout) as client:
        deps = Deps(
            client=client,
            tavily_api_key=settings.tavily_api_key,
            search_provider=settings.resolved_search,
            search_fallback=settings.search_fallback,
            page_max_chars=settings.page_max_chars,
        )
        deps.fetcher = await make_fetcher(
            settings, client, lambda kind, **f: logger.write(kind, "sandbox", **f)
        )

        async def run_agent(agent, prompt, name):
            return await agent.run(prompt, deps=deps, usage=usage, usage_limits=limits)

        async def searcher(i: int, sub_query: str) -> None:
            name = f"searcher#{i}"
            agent = subagents.build_searcher(model, [logger.hooks(name)], allowed)
            try:
                found = (await run_agent(agent, f"Sub-question: {sub_query}", name)).output
            except UsageLimitExceeded:
                raise
            except Exception as exc:  # one failed searcher must not sink the run
                logger.write("agent_error", name, error=repr(exc))
                return
            for sid in found.selected_source_ids:
                src = deps.registry.get(sid)  # ignore ids the model made up
                if src and sid not in queued and len(queued) < settings.max_pages:
                    queued.add(sid)
                    queue.put_nowait((sid, src.url))

        async def reader_worker() -> None:
            nonlocal page_no
            while (item := await queue.get()) is not None:
                sid, url = item
                page_no += 1
                name = f"reader#{page_no}"
                agent = subagents.build_reader(model, [logger.hooks(name)], allowed)
                prompt = f"Research question: {question}\nPage to read: {url} (source [{sid}])"
                try:
                    result = await run_agent(agent, prompt, name)
                except UsageLimitExceeded:
                    raise
                except Exception as exc:
                    logger.write("agent_error", name, error=repr(exc))
                    continue
                if result.output.bullets:
                    notes[sid] = result.output.bullets

        async def search_phase(queries: list[str]) -> None:
            await asyncio.gather(*(searcher(i, q) for i, q in enumerate(queries, 1)))
            for _ in range(settings.max_readers):
                queue.put_nowait(None)

        tasks: list[asyncio.Task] = []
        try:
            planner = subagents.build_planner(model, [logger.hooks("planner")])
            plan = (await run_agent(planner, f"Question: {question}", "planner")).output
            queries = plan.queries[: settings.max_subqueries]
            tasks = [asyncio.create_task(search_phase(queries))] + [
                asyncio.create_task(reader_worker()) for _ in range(settings.max_readers)
            ]
            await asyncio.gather(*tasks)
        except UsageLimitExceeded as exc:
            logger.stopped_by = str(exc)
            logger.write("cap", "coordinator", reason=logger.stopped_by)
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

        writer = subagents.build_writer(model, [logger.hooks("writer", enforce_budget=False)])
        prompt = f"Question: {question}\n\nNotes:\n{_material(deps, notes)}"
        try:
            await writer.run(
                prompt, deps=deps, usage_limits=UsageLimits(request_limit=FINAL_MAX_REQUESTS)
            )
        except (UnexpectedModelBehavior, UsageLimitExceeded) as exc:
            logger.write("final_report", "writer", error=repr(exc))
            detail = f"\nlast rejection:\n{deps.last_rejection}" if deps.last_rejection else ""
            raise RunLimitError(f"writer failed its citation check or limit: {exc}{detail}") from exc

    if deps.report is None:
        raise RunLimitError("writer finished without a valid report")
    deps.report.partial = logger.stopped_by is not None
    logger.log_report(deps.report, "writer")
    return RunResult(
        text=deps.report.render(),
        log_path=str(logger.path),
        steps=logger.step,
        tokens=logger.tokens_in + logger.tokens_out,
        cost=logger.cost,
        stopped_by=logger.stopped_by,
        by_agent=dict(logger.by_agent),
    )
