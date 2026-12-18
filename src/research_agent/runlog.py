import json
import time
import uuid
from decimal import Decimal
from pathlib import Path
from typing import Any

from pydantic import BaseModel
from pydantic_ai.capabilities import Hooks
from pydantic_ai.exceptions import UsageLimitExceeded

MAX_FIELD_CHARS = 2000
SEARCH_OUTPUT_CHARS = 20000  # search output: every result URL must stay visible in the log
NO_MODEL_CALL = "no-model-call"  # model_name of a step answered without calling the model
OUTPUT_TOOL = "final_result"  # Pydantic AI's structured-output tool, not a user tool


def _jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Decimal):
        return float(value)
    return value


def _clip(value: Any, limit: int = MAX_FIELD_CHARS) -> tuple[Any, bool]:
    text = json.dumps(_jsonable(value), default=str)
    if len(text) <= limit:
        return _jsonable(value), False
    return text[:limit], True


def _clip_search(result: Any) -> tuple[Any, bool]:
    """Log search output whole; if it is still too big, shorten the snippets, never the URLs."""
    data = _jsonable(result)
    if len(json.dumps(data, default=str)) <= SEARCH_OUTPUT_CHARS:
        return data, False
    if isinstance(data, dict):
        for item in data.get("results", []):
            item["snippet"] = item.get("snippet", "")[:150]
    return _clip(data, SEARCH_OUTPUT_CHARS)[0], True


class RunLogger:
    """Appends one JSON line per model response, tool call and cap event to <log_dir>/<run_id>.jsonl.

    Also enforces the estimated-cost budget when the provider reports no cost.
    """

    def __init__(
        self,
        log_dir: str | Path,
        *,
        budget_usd: float | None = None,
        price_in_per_m: float | None = None,
        price_out_per_m: float | None = None,
        allowed_tools: frozenset[str] | None = None,
    ) -> None:
        self.run_id = uuid.uuid4().hex[:12]
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        self.path = Path(log_dir) / f"{self.run_id}.jsonl"
        self.budget_usd = budget_usd
        self.price_in = price_in_per_m
        self.price_out = price_out_per_m
        self.allowed_tools = allowed_tools
        self.step = 0
        self.requests = 0
        self.tokens_in = 0
        self.tokens_out = 0
        self.cost = 0.0
        self.stopped_by: str | None = None
        self.by_agent: dict[str, int] = {}
        self._report_logged = False

    def write(self, kind: str, agent: str = "agent", **fields: Any) -> None:
        record = {
            "run_id": self.run_id,
            "step": self.step,
            "ts": time.time(),
            "agent": agent,
            "kind": kind,
            **fields,
            "cumulative": {
                "requests": self.requests,
                "tokens": self.tokens_in + self.tokens_out,
                "cost": self.cost,
            },
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")
            f.flush()

    def log_report(self, report, agent: str = "agent") -> None:
        """The final report, whole, in one event (only the first call logs).
        Other tool outputs stay clipped at 2,000 chars."""
        if self._report_logged:
            return
        self._report_logged = True
        self.write(
            "report",
            agent,
            title=report.title,
            body=report.body,
            sources=[s.model_dump(mode="json") for s in report.sources],
            partial=report.partial,
        )

    def _step_cost(self, reported, tokens_in: int, tokens_out: int) -> tuple[float | None, str]:
        if reported is not None:
            return float(reported), "reported"
        if self.price_in is not None and self.price_out is not None:
            return (tokens_in * self.price_in + tokens_out * self.price_out) / 1_000_000, "estimated"
        return None, "unknown"

    def hooks(self, agent_name: str = "agent", enforce_budget: bool = True) -> Hooks:
        hooks = Hooks()

        @hooks.on.after_model_request
        async def _model(ctx, *, request_context, response):
            if response.model_name == NO_MODEL_CALL:
                return response  # nothing was requested or billed, so there is nothing to log
            self.step += 1
            self.requests += 1
            self.by_agent[agent_name] = self.by_agent.get(agent_name, 0) + 1
            usage = response.usage
            tokens_in, tokens_out = usage.input_tokens or 0, usage.output_tokens or 0
            self.tokens_in += tokens_in
            self.tokens_out += tokens_out
            cost, source = self._step_cost(usage.cost, tokens_in, tokens_out)
            if cost is not None:
                self.cost += cost
            calls = [
                {"tool": p.tool_name, "input": p.args}
                for p in response.parts
                if getattr(p, "tool_name", None)
            ]
            self.write(
                "model",
                agent_name,
                tokens={"in": tokens_in, "out": tokens_out},
                cost=cost,
                cost_source=source,
                tool_calls=calls,
            )
            for part in response.parts:  # unregistered tools are never executed; record the attempt
                name = getattr(part, "tool_name", None)
                if (
                    self.allowed_tools is not None
                    and name
                    and name not in self.allowed_tools
                    and name != OUTPUT_TOOL
                ):
                    self.write(
                        "blocked", agent_name, tool=name, reason="tool not on allowlist", stage="tool"
                    )
            if enforce_budget and self.budget_usd is not None and self.cost > self.budget_usd:
                raise UsageLimitExceeded(
                    f"budget cap exceeded: ${self.cost:.4f} > ${self.budget_usd:.4f}"
                )
            return response

        @hooks.on.after_tool_execute
        async def _tool(ctx, *, call, tool_def, args, result):
            out, truncated = _clip_search(result) if call.tool_name == "search" else _clip(result)
            inp, _ = _clip(call.args)
            self.write(
                "tool",
                agent_name,
                tool=call.tool_name,
                input=inp,
                output=out,
                truncated=truncated,
            )
            return result

        @hooks.on.tool_execute_error
        async def _tool_error(ctx, *, call, tool_def, args, error):
            self.write(
                "tool", agent_name, tool=call.tool_name, input=_clip(call.args)[0], error=repr(error)
            )
            raise error

        return hooks
