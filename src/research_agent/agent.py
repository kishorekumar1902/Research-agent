from dataclasses import dataclass, field
from decimal import Decimal

import httpx
from pydantic_ai import Agent, RunContext, UsageLimits, capture_run_messages
from pydantic_ai.capabilities import Hooks
from pydantic_ai.exceptions import SkipModelRequest, UnexpectedModelBehavior, UsageLimitExceeded
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.usage import RunUsage

from . import tools
from .config import Settings
from .models import PageContent, ReadPageInput, ReportInput, ReportOutput, SearchInput, SearchOutput
from .runlog import NO_MODEL_CALL, RunLogger
from .sandbox import make_fetcher
from .subagents import citation_check
from .tools import Deps

SYSTEM_PROMPT = (
    "You are a research agent. Use the search snippets to choose which pages are worth reading, "
    "then read at least 3 pages with read_page before you write anything. Cite only sources you "
    "read with read_page, never one you saw only in search results. Cite every factual sentence "
    "inline as [n], using the source_id values returned by search and read_page. "
    "Every sentence that states a fact or a number needs its own [n], including summary and concluding sentences. Do not restate figures without a citation. Deliver the "
    "report exactly once: call write_report, or return it as your final structured result, with "
    "a Markdown body. Never write the report as plain chat text. If the report is rejected, "
    "fix it and deliver it again."
)

REMINDER = (
    "You ended your turn with plain text, but no report was delivered. Do not reply with chat "
    "text. Deliver the final report now, as the structured final result (or by calling "
    "write_report), citing sources as [n] using only source_id values you retrieved."
)

FINAL_PROMPT = (
    "You are a research agent whose run was cut short by a step or budget cap. Using ONLY the "
    "material provided, write the best report you can. Cite every claim inline as [n] using the "
    "bracketed source numbers in the material. Say what remains unverified."
)

FINAL_MAX_REQUESTS = 3  # forced final report gets a small, separate allowance


class RunLimitError(RuntimeError):
    """A cap was hit and the forced final report could not be produced either."""


class ReportNotProducedError(RuntimeError):
    """The model never delivered a valid report, even after a reminder."""

    def __init__(self, reason: str, final_text: str, tools_called: dict[str, int]) -> None:
        self.reason = reason
        self.final_text = final_text
        self.tools_called = tools_called
        calls = ", ".join(f"{name} x{n}" for name, n in tools_called.items()) or "none"
        super().__init__(f"{reason}\ntools called: {calls}\nmodel's final text:\n{final_text}")


@dataclass
class RunResult:
    text: str
    log_path: str
    steps: int
    tokens: int
    cost: float
    stopped_by: str | None
    by_agent: dict[str, int] = field(default_factory=dict)


def end_after_report() -> Hooks:
    """Stop the run as soon as a report has been accepted, so the model is never asked to produce
    it a second time. The next step is answered without calling the model."""
    hooks = Hooks()

    @hooks.on.before_model_request
    async def _stop(ctx, request_context):
        if ctx.deps.report is not None:
            raise SkipModelRequest(
                ModelResponse(parts=[TextPart("Report delivered.")], model_name=NO_MODEL_CALL)
            )
        return request_context

    return hooks


def tool_allowlist(settings: Settings) -> frozenset[str]:
    return frozenset(t.strip() for t in settings.allowed_tools.split(",") if t.strip())


def build_agent(model, capabilities=None, allowed=None) -> Agent[Deps, ReportInput | str]:
    """`allowed` is the tool allowlist; tools outside it are never offered to the model.

    The report is the structured output (same validator as the multi-agent writer, one retry).
    `str` stays allowed so a plain-text ending reaches run_agent_to_report instead of looping."""
    agent = Agent(
        model,
        deps_type=Deps,
        output_type=[ReportInput, str],
        system_prompt=SYSTEM_PROMPT,
        retries=1,
        capabilities=capabilities or [],
    )
    agent.output_validator(citation_check)

    async def search(ctx: RunContext[Deps], inp: SearchInput) -> SearchOutput:
        """Search the web. Returns results with source_id, title, url, snippet."""
        return await tools.search(ctx.deps, inp)

    async def read_page(ctx: RunContext[Deps], inp: ReadPageInput) -> PageContent:
        """Fetch a page and return its cleaned, truncated text."""
        return await tools.read_page(ctx.deps, inp)

    def write_report(ctx: RunContext[Deps], inp: ReportInput) -> ReportOutput:
        """Write the final cited report. Cite sources as [n]."""
        return tools.write_report(ctx.deps, inp, check_claims=True)

    for fn in (search, read_page, write_report):
        if allowed is None or fn.__name__ in allowed:
            agent.tool(fn)
    return agent


def _backend(settings: Settings, kind: str):
    """One model backend. Model names and keys always come from .env."""
    if kind == "huggingface":
        # Imported here so the other setups don't need huggingface_hub at import time.
        from pydantic_ai.models.huggingface import HuggingFaceModel
        from pydantic_ai.providers.huggingface import HuggingFaceProvider

        provider = HuggingFaceProvider(
            api_key=settings.hf_token, provider_name=settings.hf_inference_provider
        )
        return HuggingFaceModel(settings.hf_model, provider=provider)
    if kind == "local":
        # Ollama and similar servers ignore the key, but the client needs a non-empty one.
        provider = OpenAIProvider(base_url=settings.local_base_url, api_key="local")
        return OpenAIChatModel(settings.local_model, provider=provider)
    provider = OpenAIProvider(
        base_url=settings.openrouter_base_url, api_key=settings.openrouter_api_key
    )
    return OpenAIChatModel(settings.openrouter_model, provider=provider)


def make_model(settings: Settings):
    """MODEL_PROVIDER, wrapped so that any API error (rate limit, outage) on a request moves that
    request to FALLBACK_PROVIDER. Each request tries the primary first again."""
    primary = _backend(settings, settings.model_provider)
    if settings.fallback_provider in ("none", settings.model_provider):
        return primary
    return FallbackModel(primary, _backend(settings, settings.fallback_provider))


def usage_limits(settings: Settings, max_steps: int | None = None) -> UsageLimits:
    return UsageLimits(
        request_limit=max_steps or settings.max_steps,
        cost_limit=Decimal(str(settings.budget_usd)),
        total_tokens_limit=settings.max_total_tokens,
    )


async def force_final_report(model, question: str, deps: Deps, logger: RunLogger) -> None:
    """One tool-less call that writes a report from gathered material, then citation-checks it."""
    agent = Agent(model, output_type=ReportInput, system_prompt=FINAL_PROMPT)
    material = "\n".join(deps.gathered) or "(nothing was retrieved)"
    result = await agent.run(
        f"Question: {question}\n\nMaterial:\n{material}",
        usage_limits=UsageLimits(request_limit=FINAL_MAX_REQUESTS),
    )
    usage = result.usage
    logger.step += 1
    logger.requests += 1
    logger.tokens_in += usage.input_tokens or 0
    logger.tokens_out += usage.output_tokens or 0
    checked = tools.write_report(deps, result.output)
    if not checked.error:
        deps.report.partial = True
        logger.log_report(deps.report)
    logger.write(
        "final_report",
        tokens={"in": usage.input_tokens, "out": usage.output_tokens},
        error=checked.error,
    )
    if checked.error:
        raise RunLimitError(f"forced final report failed citation check: {checked.error}")


def _tools_called(messages) -> dict[str, int]:
    counts: dict[str, int] = {}
    for message in messages:
        for part in getattr(message, "parts", []):
            if isinstance(part, ToolCallPart):
                counts[part.tool_name] = counts.get(part.tool_name, 0) + 1
    return counts


def _final_text(messages) -> str:
    """The model's last text, or the arguments of its last tool call if it never wrote text."""
    for message in reversed(messages):
        if isinstance(message, ModelResponse):
            text = "".join(p.content for p in message.parts if isinstance(p, TextPart))
            if text:
                return text
            calls = [p for p in message.parts if isinstance(p, ToolCallPart)]
            if calls:
                return calls[-1].args_as_json_str()
    return ""


def _title(text: str) -> str:
    for line in text.splitlines():
        line = line.strip().lstrip("#").strip()
        if line:
            return line[:80]
    return "Report"


def strip_model_framing(text: str) -> tuple[str, str]:
    """(title, body) for plain-text fallback output: the model's H1 becomes the title, and the
    body loses that H1 and any trailing Sources/References (tools.write_report does the same)."""
    return tools.leading_h1(text) or _title(text), tools.clean_body(text)


async def run_agent_to_report(agent, question: str, deps: Deps, logger: RunLogger, limits) -> None:
    """Run the agent until deps.report is set.

    1. The report arrives as structured output (or via write_report), citation-checked, one retry.
    2. If the model ends with plain text, send one reminder; if it still answers in text, run that
       text through the same citation check.
    3. Otherwise raise ReportNotProducedError with the final text and the tools called, and log it.
    Both runs share one RunUsage, so the caps count the reminder too."""
    usage = RunUsage()
    messages: list = []
    text = ""
    try:
        with capture_run_messages() as captured:
            result = await agent.run(question, deps=deps, usage=usage, usage_limits=limits)
        messages = result.all_messages()
        if deps.report is not None:
            return
        logger.write(
            "report_reminder",
            "agent",
            final_text=_final_text(messages),
            tools_called=_tools_called(messages),
        )
        result = await agent.run(
            REMINDER, deps=deps, message_history=messages, usage=usage, usage_limits=limits
        )
        messages = result.all_messages()
        if deps.report is not None:
            return
        text = result.output if isinstance(result.output, str) else _final_text(messages)
        title, body = strip_model_framing(text)
        checked = tools.write_report(deps, ReportInput(title=title, body=body))
        if not checked.error:
            return
        reason = f"model ended with plain text that failed the citation check: {checked.error}"
    except UnexpectedModelBehavior as exc:
        messages = messages or list(captured)
        reason = f"model could not produce a valid report: {exc}"
        if deps.last_rejection:
            reason += f"\nlast rejection:\n{deps.last_rejection}"
    text = text or _final_text(messages)
    calls = _tools_called(messages)
    logger.write("report_failed", "agent", reason=reason, final_text=text, tools_called=calls)
    raise ReportNotProducedError(reason, text, calls)


async def run_research(question: str, settings: Settings, model=None) -> RunResult:
    model = model or make_model(settings)
    logger = RunLogger(
        settings.log_dir,
        budget_usd=settings.budget_usd,
        price_in_per_m=settings.price_in_per_m,
        price_out_per_m=settings.price_out_per_m,
        allowed_tools=tool_allowlist(settings),
    )
    agent = build_agent(model, [logger.hooks(), end_after_report()], tool_allowlist(settings))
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
        try:
            await run_agent_to_report(agent, question, deps, logger, usage_limits(settings))
        except UsageLimitExceeded as exc:
            logger.stopped_by = str(exc)
            logger.write("cap", reason=logger.stopped_by)
            if deps.report is None:
                try:
                    await force_final_report(model, question, deps, logger)
                except RunLimitError:
                    raise
                except Exception as final_exc:
                    logger.write("final_report", error=repr(final_exc))
                    raise RunLimitError(
                        f"{logger.stopped_by}; forced final report failed: {final_exc}"
                    ) from final_exc
    if deps.report is None:
        raise RuntimeError("agent finished without calling write_report")
    logger.log_report(deps.report)
    return RunResult(
        text=deps.report.render(),
        log_path=str(logger.path),
        steps=logger.step,
        tokens=logger.tokens_in + logger.tokens_out,
        cost=logger.cost,
        stopped_by=logger.stopped_by,
    )
