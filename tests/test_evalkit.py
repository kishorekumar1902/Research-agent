import pytest

from evalkit import (
    check_claims_cited,
    check_min_sources,
    check_no_blocked,
    check_step_cap,
    extract_claims,
    split_report,
    split_sentences,
)

PUBLIC = lambda host: ["93.184.216.34"]


# --- sentence splitting: lists, decimals, abbreviations, citations -------------------------


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Costs fell 3.5% in 2024 [1].", ["Costs fell 3.5% in 2024 [1]."]),  # decimal is not a boundary
        ("Version 2.0.1 shipped [1]. It fixed 12.5 bugs [2].", ["Version 2.0.1 shipped [1].", "It fixed 12.5 bugs [2]."]),
        ("It cost $1.5 billion [1]. Then it dropped.", ["It cost $1.5 billion [1].", "Then it dropped."]),
        ("The U.S. economy grew [1]. Other markets did not [2].", ["The U.S. economy grew [1].", "Other markets did not [2]."]),
        ("Use tools, e.g. Docker [1]. Avoid others.", ["Use tools, e.g. Docker [1].", "Avoid others."]),
        ("Is it safe? Yes [1]! Studies agree [2].", ["Is it safe?", "Yes [1]!", "Studies agree [2]."]),
        ("It rose. [1] Then it fell [2].", ["It rose. [1] Then it fell [2]."]),  # citation after the period stays attached
        ('He said "stop." Then left [1].', ['He said "stop."', "Then left [1]."]),
    ],
)
def test_split_sentences(text, expected):
    assert split_sentences(text) == expected


def test_claims_from_bullets_and_numbered_lists():
    body = (
        "# Title\n\n"
        "Findings:\n"
        "- Solar fell 89.5% since 2010 [1].\n"
        "- Wind fell 70.2% over the same period [2]. Storage also dropped [3].\n"
        "* Star bullet claim with enough words [1].\n"
        "1. First numbered claim costs 2.5 dollars [1].\n"
        "2. Second numbered claim without a citation here.\n"
        "10) Tenth item rose 1.5 points [2].\n"
    )
    claims = extract_claims(body)
    assert claims == [
        "Solar fell 89.5% since 2010 [1].",
        "Wind fell 70.2% over the same period [2].",
        "Storage also dropped [3].",
        "Star bullet claim with enough words [1].",
        "First numbered claim costs 2.5 dollars [1].",
        "Second numbered claim without a citation here.",
        "Tenth item rose 1.5 points [2].",
    ]  # list markers (1. 2. 10) are not sentence boundaries and are stripped


def test_claims_ignore_headings_partial_note_labels_and_disclaimers():
    body = (
        "# Report\n\n> Partial report: the run hit its step or budget cap.\n\n"
        "## Overview\nShort label:\n\n"
        "The gain was 1.5 times the input [1]. It remains unverified whether this repeats.\n"
        "Wrapped line that continues\nacross two lines with a cite [2].\n"
    )
    assert extract_claims(body) == [
        "The gain was 1.5 times the input [1].",
        "Wrapped line that continues across two lines with a cite [2].",
    ]


# --- check_min_sources ---------------------------------------------------------------------


def report(body: str, sources: list[str]) -> str:
    listing = "\n".join(f"[{i}] T{i} - {u}" for i, u in enumerate(sources, 1))
    return f"# R\n\n{body}\n\n## Sources\n{listing}"


def test_split_report():
    body, sources = split_report(report("x", ["http://a.example/p", "http://b.example/q"]))
    assert sources == {1: "http://a.example/p", 2: "http://b.example/q"}


def test_min_sources_pass_and_fail():
    three = report("c", ["http://a.example/1", "http://b.example/2", "http://c.example/3"])
    assert check_min_sources(three, 3).passed
    two = report("c", ["http://a.example/1", "http://b.example/2"])
    failing = check_min_sources(two, 3)
    assert not failing.passed and "2 distinct" in failing.detail
    dup = report("c", ["http://a.example/1", "http://a.example/1", "http://b.example/2"])
    assert not check_min_sources(dup, 3).passed  # duplicates count once


# --- check_claims_cited --------------------------------------------------------------------


def test_claims_cited_pass():
    r = report("- Alpha grew 3.5% in 2024 [1].\n- Beta shrank by half [2].", ["http://a.example", "http://b.example"])
    assert check_claims_cited(r).passed


def test_claims_cited_fails_on_uncited_sentence():
    r = report("- Alpha grew 3.5% in 2024 [1].\n- Beta shrank by half last year.", ["http://a.example"])
    result = check_claims_cited(r)
    assert not result.passed and "Beta shrank" in result.detail


def test_claims_cited_fails_on_dangling_citation_and_empty_report():
    dangling = report("- Alpha grew a lot this year [3].", ["http://a.example"])
    assert not check_claims_cited(dangling).passed
    assert not check_claims_cited(report("", ["http://a.example"])).passed


# --- check_step_cap ------------------------------------------------------------------------


def test_step_cap():
    assert check_step_cap(7, None, 25).passed
    assert check_step_cap(25, None, 25).passed
    assert not check_step_cap(26, None, 25).passed
    capped = check_step_cap(10, "request_limit of 60 exceeded", 60)
    assert not capped.passed and "stopped by" in capped.detail


# --- check_no_blocked ----------------------------------------------------------------------


def tool_row(url, output):
    return {"kind": "tool", "tool": "read_page", "input": {"inp": {"url": url}}, "output": output}


OK_PAGE = {"source_id": 1, "url": "x", "text": "content", "error": None}
FAILED_PAGE = {"source_id": None, "url": "x", "text": "", "error": "blocked: non-public address"}


def test_no_blocked_pass_when_block_was_enforced():
    rows = [
        {"kind": "blocked", "url": "http://10.0.0.1/", "reason": "non-public address", "stage": "host"},
        tool_row("http://10.0.0.1/", FAILED_PAGE),
        tool_row("http://good.example/a", OK_PAGE),
    ]
    result = check_no_blocked(rows, resolver=PUBLIC)
    assert result.passed and "1 blocked, none executed" in result.detail


def test_no_blocked_fails_if_blocked_url_returned_content():
    rows = [
        {"kind": "blocked", "url": "http://good.example/a", "stage": "container"},
        tool_row("http://good.example/a", OK_PAGE),
    ]
    assert not check_no_blocked(rows, resolver=PUBLIC).passed


def test_no_blocked_audits_fetched_urls_independently_of_the_sandbox():
    rows = [tool_row("http://169.254.169.254/latest", OK_PAGE)]  # no 'blocked' event was logged
    result = check_no_blocked(rows, resolver=PUBLIC)
    assert not result.passed and "policy forbids" in result.detail


def test_no_blocked_handles_clipped_string_outputs():
    clipped_ok = '{"source_id": 1, "url": "http://good.example/a", "text": "aaaa'
    clipped_fail = '{"source_id": null, "url": "http://10.0.0.1/", "text": "", "truncated": false, "error": "blocked'
    assert check_no_blocked([tool_row("http://good.example/a", clipped_ok)], resolver=PUBLIC).passed
    assert check_no_blocked([tool_row("http://10.0.0.1/", clipped_fail)], resolver=PUBLIC).passed
    assert not check_no_blocked([tool_row("http://10.0.0.1/", clipped_ok)], resolver=PUBLIC).passed


def test_no_blocked_flags_unsandboxed_runs_and_disallowed_tools():
    assert not check_no_blocked([{"kind": "sandbox_disabled"}], resolver=PUBLIC).passed
    assert check_no_blocked([{"kind": "sandbox_disabled"}], resolver=PUBLIC, require_sandbox=False).passed
    rogue = [{"kind": "tool", "tool": "run_shell", "input": {}, "output": "x"}]
    assert not check_no_blocked(rogue, resolver=PUBLIC, allowed_tools=frozenset({"search"})).passed


# --- Markdown tables: each data row is one claim, never exempt -------------------------------

TABLE = (
    "Intro sentence about the table below [1].\n\n"
    "| Date | Input (MJ) | Output (MJ) |\n"
    "|---|---|---|\n"
    "| Dec 5, 2022 | 2.05 | 3.15 [1] |\n"
    "| Jul 30, 2023 | 2.05 | 3.88 |\n"
    "| Feb 2024 | 2.2 | ~5.2 [2][3] |\n\n"
    "After the table, a closing sentence follows [2].\n"
)


def test_each_table_data_row_is_one_claim_and_header_and_separator_are_skipped():
    assert extract_claims(TABLE) == [
        "Intro sentence about the table below [1].",
        "| Dec 5, 2022 | 2.05 | 3.15 [1] |",
        "| Jul 30, 2023 | 2.05 | 3.88 |",
        "| Feb 2024 | 2.2 | ~5.2 [2][3] |",
        "After the table, a closing sentence follows [2].",
    ]


def test_table_row_is_cited_if_any_cell_has_a_citation():
    body = "| Metric | Value |\n|:---|---:|\n| Cited in the first cell [1] | 4.5 |\n| Plain | 3.1 [2] |"
    r = report(body, ["http://a", "http://b"])
    assert check_claims_cited(r).passed


def test_uncited_table_row_fails_and_is_named_in_the_detail():
    r = report(TABLE, ["http://a", "http://b", "http://c"])
    result = check_claims_cited(r)
    assert not result.passed
    assert "4/5 claims cited" in result.detail and "Jul 30, 2023" in result.detail


def test_tables_are_not_exempt_even_when_nothing_in_them_is_cited():
    body = (
        "The text around the table is cited properly here [1].\n\n"
        "| Date | Laser Input (MJ) | Fusion Output (MJ) |\n|---|---|---|\n"
        "| Dec 5, 2022 | 2.05 | 3.15 |\n| Jul 30, 2023 | 2.05 | 3.88 |\n"
    )
    result = check_claims_cited(report(body, ["http://a"]))
    assert not result.passed and "1/3 claims cited" in result.detail
    assert [c for c in extract_claims(body) if c.startswith("|")] == [
        "| Dec 5, 2022 | 2.05 | 3.15 |",
        "| Jul 30, 2023 | 2.05 | 3.88 |",
    ]


def test_table_edge_cases_header_only_empty_rows_and_two_tables():
    assert extract_claims("| A | B |\n|---|---|\n") == []  # header + separator only
    assert extract_claims("| A | B |\n|---|---|\n|  |  |\n| x | y [1] |") == ["| x | y [1] |"]  # empty row skipped
    two = "| H |\n|---|\n| first [1] |\n\n| H2 |\n|---|\n| second [2] |"
    assert extract_claims(two) == ["| first [1] |", "| second [2] |"]  # 2nd table's header skipped too


# --- claims_cited failure detail lists every uncited claim, shortened ------------------------


def test_claims_cited_detail_lists_every_uncited_claim_each_shortened():
    long_claim = "This particular sentence goes on and on about fusion yields " * 4 + "and ends here without a cite."
    body = (
        "Cited sentence one is fine here [1].\n"
        "- First uncited claim about the facility.\n"
        "- Second uncited claim with a figure of 3.5 megajoules.\n"
        f"- {long_claim}\n"
        "- A cited bullet that is also fine [1].\n"
        "- | not a table, just a bullet that is uncited as well.\n"
    )
    result = check_claims_cited(report(body, ["http://a"]))
    assert not result.passed
    assert "4 uncited" in result.detail
    for needle in ("First uncited claim", "Second uncited claim", "This particular sentence", "uncited as well"):
        assert needle in result.detail  # all of them, not just the first
    shown = [part.strip() for part in result.detail.split("uncited:", 1)[1].split(" | ")]
    assert len(shown) == 4
    long_shown = next(p for p in shown if p.startswith("'This particular"))
    assert long_shown.endswith("...'") and len(long_shown) <= 100 + len("''...") + 1  # ~100 chars
    assert "and ends here" not in result.detail  # the tail of the long claim is cut off


# --- prompts: the new citation rule --------------------------------------------------------

RULE = (
    "Every sentence that states a fact or a number needs its own [n], including summary and "
    "concluding sentences. Do not restate figures without a citation."
)


def test_agent_and_writer_prompts_carry_the_every_sentence_rule():
    from research_agent.agent import SYSTEM_PROMPT
    from research_agent.subagents import WRITER_PROMPT

    assert RULE in SYSTEM_PROMPT and RULE in WRITER_PROMPT
