"""One title and one generated source list, whichever path produced the report."""

from pydantic_ai.messages import ModelResponse, ToolCallPart
import pytest
from pydantic_ai.models.function import FunctionModel

from research_agent.agent import run_research
from research_agent.models import ReportInput
from research_agent.subagents import build_writer
from research_agent.tools import Deps, clean_body, write_report
from test_report_recovery import USAGE, mock_web, scripted, search, settings, text  # noqa: F401

# the model frames its own report: an H1 up top and a source list at the end
AT_END = (
    "# The Model's Own Title\n\n"
    "Findings:\n"
    "- The page states a sourced claim [1].\n"
    "- A second claim cites the same page [1].\n\n"
    "## Sources\n"
    "[1] T - http://a\n"
)
# a "## Sources" heading in the middle is real content, not the trailing list
IN_MIDDLE = (
    "# The Model's Own Title\n\n"
    "- The page states a sourced claim [1].\n\n"
    "## Sources\n"
    "We discuss how sources were weighed here [1].\n\n"
    "## Conclusion\n"
    "It is done and cited [1].\n"
)


def make_deps() -> Deps:
    deps = Deps(client=None, tavily_api_key="k")
    deps.registry.register("http://a", "T").read = True  # framing tests, not read-status tests
    return deps


def one_title_one_list(rendered: str, title: str) -> None:
    lines = rendered.splitlines()
    assert [ln for ln in lines if ln.startswith("# ")] == [f"# {title}"]
    assert lines.count("## Sources") == 1
    assert rendered.count("http://a") == 1  # only the generated list mentions the URL
    assert "The Model's Own Title" not in rendered.replace(f"# {title}", "")
    assert rendered.count("[1]") >= 3  # citations in the body survive: 2 claims + the list entry


# --- the four paths ------------------------------------------------------------------------


def test_write_report_function_strips_h1_and_trailing_sources():
    deps = make_deps()
    out = write_report(deps, ReportInput(title="Given Title", body=AT_END))
    assert out.error is None
    assert out.report.body.startswith("Findings:") and "## Sources" not in out.report.body
    assert "[1]" in out.report.body  # citations are never stripped
    one_title_one_list(deps.report.render(), "Given Title")


async def test_write_report_tool_path(tmp_path, mock_web):  # noqa: F811
    call = lambda info: ModelResponse(
        parts=[ToolCallPart("write_report", {"inp": {"title": "Given Title", "body": AT_END}})],
        usage=USAGE,
    )
    model = scripted([search, call, text("done")])
    result = await run_research("q", settings(tmp_path), model=model)
    one_title_one_list(result.text, "Given Title")


async def test_structured_output_path(tmp_path, mock_web):  # noqa: F811
    final = lambda info: ModelResponse(
        parts=[ToolCallPart(info.output_tools[0].name, {"title": "Given Title", "body": AT_END})],
        usage=USAGE,
    )
    result = await run_research("q", settings(tmp_path), model=scripted([search, final]))
    one_title_one_list(result.text, "Given Title")


async def test_plain_text_fallback_path(tmp_path, mock_web):  # noqa: F811
    model = scripted([search, text("First try, no citations."), text(AT_END)])
    result = await run_research("q", settings(tmp_path), model=model)
    # the fallback has no separate title field, so the model's own H1 becomes the one title
    lines = result.text.splitlines()
    assert [ln for ln in lines if ln.startswith("# ")] == ["# The Model's Own Title"]
    assert lines.count("## Sources") == 1 and result.text.count("http://a") == 1
    assert result.text.count("[1]") >= 3


async def test_multi_agent_writer_path():
    def fn(messages, info):
        out = info.output_tools[0]
        return ModelResponse(
            parts=[ToolCallPart(out.name, {"title": "Given Title", "body": AT_END})], usage=USAGE
        )

    deps = make_deps()
    await build_writer(FunctionModel(fn)).run("write it", deps=deps)
    one_title_one_list(deps.report.render(), "Given Title")


# --- keep vs strip -------------------------------------------------------------------------


def test_sources_heading_in_the_middle_is_kept_but_at_the_end_is_stripped():
    middle = clean_body(IN_MIDDLE)
    assert "## Sources\nWe discuss how sources were weighed here [1]." in middle
    assert "## Conclusion" in middle and not middle.startswith("# ")  # H1 still removed

    deps = make_deps()
    write_report(deps, ReportInput(title="Given Title", body=IN_MIDDLE))
    rendered = deps.report.render().splitlines()
    assert rendered.count("## Sources") == 2  # the model's real section + the generated list
    assert rendered[-1] == "[1] T - http://a" and rendered.count("[1] T - http://a") == 1

    assert "## Sources" not in clean_body(AT_END)


async def test_mid_body_sources_kept_on_the_structured_path(tmp_path, mock_web):  # noqa: F811
    final = lambda info: ModelResponse(
        parts=[ToolCallPart(info.output_tools[0].name, {"title": "Given Title", "body": IN_MIDDLE})],
        usage=USAGE,
    )
    result = await run_research("q", settings(tmp_path), model=scripted([search, final]))
    assert "We discuss how sources were weighed here [1]." in result.text
    assert result.text.splitlines().count("## Sources") == 2


# --- citations are still enforced ----------------------------------------------------------


def test_citations_are_checked_on_the_cleaned_body():
    deps = make_deps()
    # the model's own list mentions [9], but it is stripped, so only the real citation counts
    body = "# T\n\nClaim made here with a cite [1].\n\n## Sources\n[1] T - http://a\n[9] Bogus - http://x\n"
    out = write_report(deps, ReportInput(title="Given", body=body))
    assert out.error is None and [s.id for s in out.report.sources] == [1]
    # a bad citation in the body itself is still rejected
    bad = write_report(make_deps(), ReportInput(title="Given", body="# T\n\nClaim cites a ghost [9]."))
    assert bad.error and "[9]" in bad.error
    # a body that only had a source list has nothing left to cite
    only_list = write_report(make_deps(), ReportInput(title="Given", body="# T\n\n## Sources\n[1] T - http://a"))
    assert only_list.error


# --- the inline "**Sources:** [1] ...; [2] ..." format, with or without a preceding "---" -----

CLAIMS = "Findings:\n- The page states a sourced claim [1].\n- A second claim cites the same page [1]."
INLINE_LIST = "[1] IBM - http://a; [2] AWS - http://b; [9] Bogus - http://x"


@pytest.mark.parametrize(
    "tail",
    [
        f"\n\n---\n\n**Sources:** {INLINE_LIST}",  # the format the model really used
        f"\n\n---\n**Sources:** {INLINE_LIST}\n",
        f"\n\n**Sources:** {INLINE_LIST}",  # no rule
        f"\n\n***\n\n**Sources:** {INLINE_LIST}",  # other rule styles
        f"\n\n___\n**Sources:** {INLINE_LIST}",
        f"\n\n---\n**Sources**: {INLINE_LIST}",  # colon outside the bold
        f"\n\n---\nSources: {INLINE_LIST}",  # no bold
        f"\n\n---\n**References:** {INLINE_LIST}",
        f"\n\n---\n__Sources:__ {INLINE_LIST}",
        f"\n\n---\n\n**Sources:**\n{INLINE_LIST}",  # label alone, list on the next line (old format)
    ],
)
def test_inline_sources_line_and_preceding_rule_are_stripped(tail):
    cleaned = clean_body(f"# Model Title\n\n{CLAIMS}{tail}")
    assert cleaned == CLAIMS  # no sources line, no dangling "---", citations in the body kept


def test_inline_sources_list_with_an_unregistered_id_does_not_break_the_report():
    deps = make_deps()  # only source [1] exists; the model's own list mentions [2] and [9]
    out = write_report(deps, ReportInput(title="Given Title", body=f"{CLAIMS}\n\n---\n\n**Sources:** {INLINE_LIST}"))
    assert out.error is None and [s.id for s in out.report.sources] == [1]
    lines = deps.report.render().splitlines()
    assert lines.count("## Sources") == 1 and "---" not in lines
    assert lines[-1] == "[1] T - http://a" and "Bogus" not in deps.report.render()


async def test_inline_sources_line_stripped_on_the_structured_path(tmp_path, mock_web):  # noqa: F811
    body = f"{CLAIMS}\n\n---\n\n**Sources:** [1] T - http://a; [9] Bogus - http://x"
    final = lambda info: ModelResponse(
        parts=[ToolCallPart(info.output_tools[0].name, {"title": "Given Title", "body": body})],
        usage=USAGE,
    )
    result = await run_research("q", settings(tmp_path), model=scripted([search, final]))
    lines = result.text.splitlines()
    assert lines.count("## Sources") == 1 and "---" not in lines and "Bogus" not in result.text
    assert result.text.count("http://a") == 1


def test_things_that_only_look_like_a_sources_line_are_kept():
    # a sentence starting with the word, a colon but no list, a list that is not first on its line
    for kept in (
        "Sources of funding vary widely across the labs [1].",
        "Sources: several analysts disagree about this figure [1].",
        "The record is listed in **Sources:** [1] for reference.",
    ):
        assert clean_body(f"{CLAIMS}\n\n{kept}") == f"{CLAIMS}\n\n{kept}"
    # followed by a real section, it is content, not the trailing list
    middle = f"{CLAIMS}\n\n**Sources:** [1] IBM - http://a\n\n## Conclusion\nIt is done and cited [1]."
    assert "**Sources:** [1] IBM" in clean_body(middle) and "## Conclusion" in clean_body(middle)
    # a rule that is not in front of a sources line stays
    assert clean_body(f"{CLAIMS}\n\n---\n\nA closing paragraph that is cited [1].").count("---") == 1
