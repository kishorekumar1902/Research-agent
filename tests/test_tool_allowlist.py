import json

import httpx
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from research_agent.agent import build_agent, run_research, tool_allowlist
from research_agent.config import Settings
from research_agent.runlog import RunLogger
from research_agent.subagents import build_reader, build_searcher
from research_agent.tools import Deps


def settings(tmp_path, **kw) -> Settings:
    base = dict(
        openrouter_api_key="k", openrouter_model="m", tavily_api_key="t",
        log_dir=str(tmp_path), _env_file=None,
    )
    return Settings(**{**base, **kw})


def offered_tools(builder, allowed):
    seen = []

    def fn(messages, info: AgentInfo) -> ModelResponse:
        seen.extend(t.name for t in info.function_tools)
        return ModelResponse(parts=[TextPart("done")])

    return builder, seen, fn


async def test_only_allowlisted_tools_are_offered(tmp_path):
    seen = []

    def fn(messages, info: AgentInfo) -> ModelResponse:
        seen.extend(sorted(t.name for t in info.function_tools))
        return ModelResponse(parts=[TextPart("done")])

    agent = build_agent(FunctionModel(fn), allowed=frozenset({"search", "write_report"}))
    async with httpx.AsyncClient() as client:
        await agent.run("q", deps=Deps(client=client, tavily_api_key="k"))
    assert seen == ["search", "write_report"]  # read_page was never offered


async def test_subagent_builders_respect_allowlist():
    seen = {}

    def make(name):
        def fn(messages, info: AgentInfo) -> ModelResponse:
            seen[name] = sorted(t.name for t in info.function_tools)
            out = info.output_tools[0]
            args = {"selected_source_ids": []} if name == "searcher" else {"bullets": []}
            return ModelResponse(parts=[ToolCallPart(out.name, args)])

        return FunctionModel(fn)

    async with httpx.AsyncClient() as client:
        deps = Deps(client=client, tavily_api_key="k")
        await build_searcher(make("searcher"), allowed=frozenset({"read_page"})).run("q", deps=deps)
        await build_reader(make("reader"), allowed=frozenset({"read_page"})).run("q", deps=deps)
    assert seen == {"searcher": [], "reader": ["read_page"]}


async def test_call_to_tool_outside_allowlist_is_logged_and_never_executed(tmp_path):
    calls = {"n": 0}

    def fn(messages, info: AgentInfo) -> ModelResponse:
        calls["n"] += 1
        if calls["n"] == 1:
            return ModelResponse(parts=[ToolCallPart("run_shell", {"cmd": "rm -rf /"})])
        return ModelResponse(parts=[TextPart("done")])

    logger = RunLogger(tmp_path, allowed_tools=frozenset({"search", "read_page", "write_report"}))
    agent = build_agent(FunctionModel(fn), [logger.hooks()], logger.allowed_tools)
    async with httpx.AsyncClient() as client:
        await agent.run("q", deps=Deps(client=client, tavily_api_key="k"))
    rows = [json.loads(line) for line in logger.path.read_text(encoding="utf-8").splitlines()]
    blocked = [r for r in rows if r["kind"] == "blocked"]
    assert blocked and blocked[0]["tool"] == "run_shell" and blocked[0]["stage"] == "tool"
    assert not [r for r in rows if r["kind"] == "tool"]  # nothing executed


def test_allowlist_parsing_and_default(tmp_path):
    assert tool_allowlist(settings(tmp_path)) == {"search", "read_page", "write_report"}
    assert tool_allowlist(settings(tmp_path, allowed_tools=" search , read_page ,")) == {"search", "read_page"}
