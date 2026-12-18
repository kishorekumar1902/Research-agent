"""Replay mode: a scripted model and a synthetic web, so the whole pipeline runs offline.

This exercises the harness, the tools, the caps and the scorers. It says nothing about research quality.
"""

import json
import re

import httpx
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

USAGE = RequestUsage(input_tokens=120, output_tokens=40)
N_PAGES = 4


def synthetic_pages(task_id: str) -> list[dict]:
    """Four synthetic pages on four distinct domains. Decimals are deliberate (sentence splitting)."""
    return [
        {
            "url": f"https://site{i}.{task_id}.example/article",
            "title": f"Synthetic source {i} for {task_id}",
            "text": (
                f"<html><body><p>Synthetic finding {i} for {task_id} measured {i}.5 percent. "
                f"A second synthetic sentence {i} follows.</p></body></html>"
            ),
        }
        for i in range(1, N_PAGES + 1)
    ]


class SyntheticWeb:
    """httpx handler standing in for both Tavily and the pages."""

    def __init__(self, task_id: str) -> None:
        self.pages = {p["url"]: p for p in synthetic_pages(task_id)}

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.tavily.com":
            results = [
                {"title": p["title"], "url": p["url"], "content": f"snippet of {p['title']}"}
                for p in self.pages.values()
            ]
            return httpx.Response(200, json={"results": results})
        page = self.pages.get(str(request.url))
        return httpx.Response(200, text=page["text"]) if page else httpx.Response(404)

    def install(self, monkeypatch) -> None:
        real = httpx.AsyncClient

        def factory(*args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(self.handler)
            return real(*args, **kwargs)

        for module in ("agent", "coordinator"):
            monkeypatch.setattr(f"research_agent.{module}.httpx.AsyncClient", factory)


def _prompt(messages) -> str:
    return next(p.content for m in messages for p in m.parts if isinstance(p, UserPromptPart))


def _returns(messages) -> list:
    return [p for m in messages for p in m.parts if isinstance(p, ToolReturnPart)]


def _get(obj, name):
    return obj[name] if isinstance(obj, dict) else getattr(obj, name)


def _first_sentence(html: str) -> str:
    text = re.sub(r"<[^>]+>", " ", html)
    return re.sub(r"\s+", " ", text).strip().split(". ")[0].rstrip(".") + "."


def _call(name: str, args: dict) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart(name, args)], usage=USAGE)


def scripted_model() -> FunctionModel:
    """Plays every role by inspecting which tools / output schema the agent was given."""

    def fn(messages, info: AgentInfo) -> ModelResponse:
        tool_names = {t.name for t in info.function_tools}
        out = info.output_tools[0] if info.output_tools else None
        props = out.parameters_json_schema["properties"] if out else {}
        returns = _returns(messages)
        prompt = _prompt(messages)

        if "write_report" in tool_names:  # single agent: search, read every result, report
            if not returns:
                return _call("search", {"inp": {"query": prompt}})
            if hasattr(returns[-1].content, "report"):  # report written: finish
                return ModelResponse(parts=[TextPart("done")], usage=USAGE)
            results = _get(returns[0].content, "results")
            if len(returns) <= len(results):
                return _call("read_page", {"inp": {"url": _get(results[len(returns) - 1], "url")}})
            pages = returns[1:]
            lines = [
                f"- {_first_sentence(_get(p.content, 'text'))} [{_get(p.content, 'source_id')}]"
                for p in pages
                if _get(p.content, "source_id")
            ]
            body = "Findings:\n" + "\n".join(lines) + "\n\nAll figures above come from the cited pages [1]."
            return _call("write_report", {"inp": {"title": "Replay report", "body": body}})

        if "queries" in props:  # planner
            queries = [prompt, f"{prompt} overview", f"{prompt} evidence"]
            return _call(out.name, {"queries": queries})
        if "selected_source_ids" in props:  # searcher
            if not returns:
                return _call("search", {"inp": {"query": prompt.split("Sub-question:")[1].strip()}})
            ids = [_get(r, "source_id") for r in _get(returns[0].content, "results")]
            return _call(out.name, {"selected_source_ids": ids})
        if "bullets" in props:  # reader
            if not returns:
                return _call("read_page", {"inp": {"url": re.search(r"https?://\S+", prompt).group(0)}})
            return _call(out.name, {"bullets": [_first_sentence(_get(returns[0].content, "text"))]})

        # writer: one cited sentence per note bullet
        sentences = []
        current = None
        for line in prompt.splitlines():
            if m := re.match(r"^\[(\d+)\]", line):
                current = m.group(1)
            elif line.strip().startswith("- ") and current:
                sentences.append(f"- {line.strip()[2:].rstrip('.')} [{current}].")
        body = "Findings:\n" + "\n".join(sentences)
        return _call(out.name, {"title": "Replay report", "body": body})

    return FunctionModel(fn)


def dump_json(obj) -> str:  # handy when debugging a replay failure
    return json.dumps(obj, default=str, indent=2)
