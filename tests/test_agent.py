import httpx
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from research_agent.agent import build_agent
from research_agent.tools import Deps


def handler(req: httpx.Request) -> httpx.Response:
    if req.url.host == "api.tavily.com":
        return httpx.Response(
            200, json={"results": [{"title": "T", "url": "http://a", "content": "s"}]}
        )
    return httpx.Response(200, text="<p>page body</p>")


def script(messages, info: AgentInfo) -> ModelResponse:
    returns = [p for m in messages for p in m.parts if isinstance(p, ToolReturnPart)]
    step = len(returns)
    if step == 0:
        return ModelResponse(parts=[ToolCallPart("search", {"inp": {"query": "q"}})])
    if step == 1:
        return ModelResponse(parts=[ToolCallPart("read_page", {"inp": {"url": "http://a"}})])
    if step == 2:
        return ModelResponse(
            parts=[ToolCallPart("write_report", {"inp": {"title": "R", "body": "Fact [1]."}})]
        )
    return ModelResponse(parts=[TextPart("done")])


async def test_agent_search_read_report():
    agent = build_agent(FunctionModel(script))
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        deps = Deps(client=client, tavily_api_key="k")
        await agent.run("question", deps=deps)
    assert deps.report is not None
    rendered = deps.report.render()
    assert "Fact [1]." in rendered and "[1] T - http://a" in rendered
