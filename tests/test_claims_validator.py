"""Reports with an uncited sentence or table row are rejected with the list, retried once."""

import pytest
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.messages import ModelResponse, RetryPromptPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel

import evalkit
from replay import SyntheticWeb, scripted_model
from research_agent import claims
from research_agent.agent import ReportNotProducedError, run_research
from research_agent.coordinator import run_multi
from research_agent.models import ReportInput
from research_agent.subagents import build_writer
from research_agent.tools import Deps, write_report
from test_report_recovery import USAGE, report, scripted, search, settings
from test_run_events import boom, log_rows, mock_web, write_report_call  # noqa: F401

OK_LINE = "- The page states a sourced claim [1]."
CAVEAT = "However, the figures may change in later releases of the facility."
UNCITED_CAVEAT_BODY = f"{OK_LINE}\n\n{CAVEAT}"
FIXED_BY_CITING = f"{OK_LINE}\n\nHowever, the figures may change in later releases of the facility [1]."
FIXED_BY_DELETING = OK_LINE
ADVICE = "either cite it from a source you read with read_page, or delete it"


def retry_messages(seen_messages) -> list[str]:
    """The rejection texts the model was shown (Pydantic AI delivers them as tool-return or retry parts)."""
    return [
        p.content
        for m in seen_messages
        for p in m.parts
        if isinstance(p, (RetryPromptPart, ToolReturnPart))
        and isinstance(p.content, str)
        and p.content.startswith("Report rejected")
    ]


# --- single agent, structured output ---------------------------------------------------------


@pytest.mark.parametrize("fixed", [FIXED_BY_CITING, FIXED_BY_DELETING], ids=["cite-it", "delete-it"])
async def test_uncited_caveat_is_rejected_with_the_list_then_fixed(tmp_path, mock_web, fixed):  # noqa: F811
    seen = []
    model = scripted([search, report(UNCITED_CAVEAT_BODY), report(fixed)], seen)
    result = await run_research("q", settings(tmp_path), model=model)

    told = retry_messages(seen[-1])  # what the model was shown before its second attempt
    assert len(told) == 1
    assert CAVEAT in told[0] and ADVICE in told[0] and "1 sentence(s)" in told[0]
    assert OK_LINE.strip("- ") not in told[0]  # the cited line is not listed
    assert result.stopped_by is None
    assert ("later releases of the facility [1]." in result.text) == (fixed is FIXED_BY_CITING)
    assert "report_failed" not in {r["kind"] for r in log_rows(tmp_path)}


async def test_every_uncited_sentence_is_listed_not_just_the_first(tmp_path, mock_web):  # noqa: F811
    body = f"{OK_LINE}\n\nFirst uncited caveat sentence here.\n\nSecond uncited caveat sentence there."
    seen = []
    await run_research(
        "q", settings(tmp_path), model=scripted([search, report(body), report(OK_LINE)], seen)
    )
    told = retry_messages(seen[-1])[0]
    assert "2 sentence(s)" in told
    assert "First uncited caveat" in told and "Second uncited caveat" in told


async def test_uncited_table_row_is_rejected_and_listed(tmp_path, mock_web):  # noqa: F811
    table = (
        f"{OK_LINE}\n\n| Year | Output |\n|---|---|\n| 2022 | 3.15 [1] |\n| 2023 | 3.88 |\n"
    )
    seen = []
    await run_research(
        "q", settings(tmp_path), model=scripted([search, report(table), report(OK_LINE)], seen)
    )
    told = retry_messages(seen[-1])[0]
    assert "| 2023 | 3.88 |" in told and "| 2022 | 3.15 [1] |" not in told


async def test_still_uncited_after_the_retry_fails_with_the_list(tmp_path, mock_web):  # noqa: F811
    second = f"{OK_LINE}\n\nA different caveat that still has no citation at all."
    model = scripted([search, report(UNCITED_CAVEAT_BODY), report(second)])
    with pytest.raises(ReportNotProducedError) as caught:
        await run_research("q", settings(tmp_path), model=model)

    message = str(caught.value)
    assert "A different caveat that still has no citation at all." in message  # the latest list
    assert ADVICE in message and "1 sentence(s)" in message
    assert CAVEAT not in message  # not the stale list from the first attempt
    failed = next(r for r in log_rows(tmp_path) if r["kind"] == "report_failed")
    assert "A different caveat" in failed["reason"]  # also in the log event
    assert not any(r["kind"] == "report" for r in log_rows(tmp_path))  # nothing was accepted


async def test_disclaimers_and_cited_text_pass_first_time(tmp_path, mock_web):  # noqa: F811
    body = f"{OK_LINE}\n\nIt remains unverified whether the figures hold for later releases."
    result = await run_research("q", settings(tmp_path), model=scripted([search, report(body)]))
    assert result.stopped_by is None  # no retry was needed: the script had no second report


# --- single agent, write_report tool (the path real models use) ------------------------------


async def test_write_report_tool_rejects_uncited_claims_and_the_model_fixes_it(tmp_path, mock_web):  # noqa: F811
    model = scripted(
        [search, write_report_call(UNCITED_CAVEAT_BODY), write_report_call(FIXED_BY_CITING), boom]
    )
    result = await run_research("q", settings(tmp_path), model=model)
    assert "later releases of the facility [1]." in result.text and result.steps == 3
    outputs = [
        r["output"] for r in log_rows(tmp_path) if r["kind"] == "tool" and r["tool"] == "write_report"
    ]
    assert CAVEAT in str(outputs[0]) and ADVICE in str(outputs[0])  # first call bounced with the list
    assert len(outputs) == 2


# --- multi-agent writer ----------------------------------------------------------------------


def writer_model(*bodies):
    remaining = iter(bodies)

    def fn(messages, info):
        out = info.output_tools[0]
        return ModelResponse(
            parts=[ToolCallPart(out.name, {"title": "R", "body": next(remaining)})], usage=USAGE
        )

    return FunctionModel(fn)


def deps_with_source() -> Deps:
    deps = Deps(client=None, tavily_api_key="k")
    deps.registry.register("http://a", "T").read = True
    return deps


async def test_writer_retries_once_and_is_fixed():
    deps = deps_with_source()
    await build_writer(writer_model(UNCITED_CAVEAT_BODY, FIXED_BY_CITING)).run("notes", deps=deps)
    assert deps.report is not None and "later releases of the facility [1]." in deps.report.body


async def test_writer_still_uncited_after_the_retry_fails_and_commits_nothing():
    deps = deps_with_source()
    with pytest.raises(UnexpectedModelBehavior):
        await build_writer(writer_model(UNCITED_CAVEAT_BODY, UNCITED_CAVEAT_BODY)).run("notes", deps=deps)
    assert deps.report is None  # a rejected report is never committed
    assert CAVEAT in deps.last_rejection and ADVICE in deps.last_rejection


async def test_run_multi_error_carries_the_list_when_the_writer_cannot_comply(tmp_path, monkeypatch):
    SyntheticWeb("topic").install(monkeypatch)
    base = scripted_model()

    def fn(messages, info):
        props = info.output_tools[0].parameters_json_schema["properties"] if info.output_tools else {}
        if "title" in props and "body" in props:  # the writer
            body = f"- Cited claim from the notes [1].\n\n{CAVEAT}"
            return ModelResponse(
                parts=[ToolCallPart(info.output_tools[0].name, {"title": "R", "body": body})], usage=USAGE
            )
        return base.function(messages, info)

    from research_agent.agent import RunLimitError

    with pytest.raises(RunLimitError) as caught:
        await run_multi("a question", settings(tmp_path), model=FunctionModel(fn))
    assert CAVEAT in str(caught.value) and ADVICE in str(caught.value)


# --- one implementation: the validator and the scorer agree ----------------------------------

AGREEMENT_BODIES = [
    f"{OK_LINE}\n- A second cited claim states 3.5 percent [2].",
    f"{OK_LINE}\n- An uncited bullet with a figure of 3.5 percent.",
    f"{OK_LINE}\n\n| A | B |\n|---|---|\n| row one | 1.5 [1] |\n| row two | 2.5 |",
    f"{OK_LINE}\n\n| A | B |\n|---|---|\n| row one | 1.5 [1] |\n| row two | 2.5 [2] |",
    f"{OK_LINE}\n\n1. First numbered item is cited [2].\n2. Second numbered item is not.",
    f"{OK_LINE}\n\nIt remains unverified whether this repeats.",
    f"The U.S. figure was 3.5 percent [1]. Another sentence follows without a source.",
]


def test_validator_and_scorer_share_one_implementation():
    assert evalkit.extract_claims is claims.extract_claims
    assert evalkit.split_sentences is claims.split_sentences


@pytest.mark.parametrize("body", AGREEMENT_BODIES)
def test_validator_accepts_exactly_what_the_scorer_accepts(body):
    deps = deps_with_source()
    deps.registry.register("http://b", "T2").read = True
    accepted = write_report(deps, ReportInput(title="T", body=body), check_claims=True)

    # the scorer sees the same body in a rendered report
    scored_deps = deps_with_source()
    scored_deps.registry.register("http://b", "T2").read = True
    write_report(scored_deps, ReportInput(title="T", body=body))  # lenient commit, to get a report
    scored = evalkit.check_claims_cited(scored_deps.report.render())

    assert (accepted.error is None) == scored.passed
    if accepted.error:
        for claim in claims.uncited_claims(body):
            assert claims.shorten(claim, 200) in accepted.error
