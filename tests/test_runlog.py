import json

import httpx
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from research_agent.agent import build_agent
from research_agent.runlog import MAX_FIELD_CHARS, RunLogger
from research_agent.tools import Deps


def handler(req: httpx.Request) -> httpx.Response:
    if req.url.host == "api.tavily.com":
        return httpx.Response(
            200, json={"results": [{"title": "T", "url": "http://a", "content": "s"}]}
        )
    if "missing" in str(req.url):
        return httpx.Response(404)
    return httpx.Response(200, text="<p>" + "word " * 2000 + "</p>")


def script(messages, info: AgentInfo) -> ModelResponse:
    step = len([p for m in messages for p in m.parts if isinstance(p, ToolReturnPart)])
    usage = RequestUsage(input_tokens=11, output_tokens=7)
    calls = [
        ("search", {"inp": {"query": "q"}}),
        ("read_page", {"inp": {"url": "http://a"}}),
        ("read_page", {"inp": {"url": "http://missing"}}),
        ("write_report", {"inp": {"title": "R", "body": "Fact [1]."}}),
    ]
    if step < len(calls):
        name, args = calls[step]
        return ModelResponse(parts=[ToolCallPart(name, args)], usage=usage)
    return ModelResponse(parts=[TextPart("done")], usage=usage)


async def test_every_step_logged_as_json(tmp_path):
    logger = RunLogger(tmp_path)
    agent = build_agent(FunctionModel(script), capabilities=[logger.hooks()])
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        deps = Deps(client=client, tavily_api_key="k", page_max_chars=100_000)
        await agent.run("question", deps=deps)

    rows = [json.loads(line) for line in logger.path.read_text(encoding="utf-8").splitlines()]
    models = [r for r in rows if r["kind"] == "model"]
    tools = [r for r in rows if r["kind"] == "tool"]
    assert len(models) == 5 and len(tools) == 4
    for r in rows:
        assert {"run_id", "step", "ts", "kind", "cumulative"} <= r.keys()
    assert models[0]["tokens"] == {"in": 11, "out": 7}
    assert models[0]["tool_calls"][0]["tool"] == "search"
    assert tools[0]["tool"] == "search" and tools[0]["input"] and tools[0]["output"]
    # long page output is clipped and flagged
    assert tools[1]["truncated"] is True
    assert len(tools[1]["output"]) <= MAX_FIELD_CHARS
    # the failed fetch comes back as a typed error output, and the log stays valid
    assert tools[2]["output"]["error"]
    assert rows[-1]["cumulative"]["tokens"] == 5 * 18
