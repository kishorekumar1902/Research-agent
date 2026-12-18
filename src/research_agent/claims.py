"""Claim extraction: which sentences / table rows of a report assert something, and which lack a [n].

One implementation, used by the report validators (so the model is told what is uncited) and by the
evaluation scorer in tests/evalkit.py (so the two always agree). Stdlib only."""

import re

CITE = re.compile(r"\[(\d+)\]")
_LIST_MARK = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+")
_ABBREV = re.compile(
    r"\b(?:e\.g|i\.e|etc|vs|Dr|Mr|Mrs|Ms|Prof|Inc|Ltd|Co|St|No|approx|cf|al|[A-Z](?:\.[A-Z])+)\.",
)
_SPLIT = re.compile(
    r"(?<=[.!?])((?:[\"')\]]|\[\d+\])*)\s+(?=(?!\[\d+\])[A-Z\"'(\[\d])"
)
_DISCLAIMER = re.compile(
    r"\b(unverified|not (?:been )?verified|could not (?:be )?verif|remains? unclear|"
    r"no (?:reliable )?(?:information|sources?|data) (?:was|were) found)\b",
    re.IGNORECASE,
)
MIN_CLAIM_WORDS = 4


def split_sentences(text: str) -> list[str]:
    """Split on sentence ends, not on decimals (3.5), abbreviations (U.S., e.g.) or list numbers."""
    protected = _ABBREV.sub(lambda m: m.group(0).replace(".", "\x00"), text)
    parts = _SPLIT.split(protected)
    # re.split with one group interleaves separators: [sentence, sep, sentence, ...]
    sentences = []
    for i in range(0, len(parts), 2):
        tail = parts[i + 1] if i + 1 < len(parts) else ""
        sentences.append((parts[i] + tail).replace("\x00", ".").strip())
    return [s for s in sentences if s]


def extract_claims(body: str) -> list[str]:
    """Sentences that assert something: headings, the partial-report note, tiny labels and
    'unverified' disclaimers are not claims. List items are separate units; wrapped lines join.

    Markdown tables are not exempt: each data row is ONE claim (header and separator rows are
    skipped), and the row counts as cited if any of its cells carries a [n]."""
    units: list[tuple[bool, str]] = []  # (is_table_row, text)
    paragraph: list[str] = []
    in_table = False

    def flush() -> None:
        if paragraph:
            units.append((False, " ".join(paragraph)))
            paragraph.clear()

    for raw in body.splitlines():
        line = raw.strip()
        if not line:
            flush()
            in_table = False
        elif line.startswith("|"):
            flush()
            if not in_table:  # the first row of a table is its header
                in_table = True
            elif set(line) <= set("-|: "):  # |---|---| separator
                pass
            elif re.search(r"[A-Za-z0-9]", line):  # skip rows with no content at all
                units.append((True, line))
        elif line.startswith("#") or line.startswith(">") or set(line) <= set("-|: "):
            flush()
            in_table = False
        elif _LIST_MARK.match(raw):
            flush()
            in_table = False
            paragraph.append(_LIST_MARK.sub("", raw, count=1).strip())
        else:
            in_table = False
            paragraph.append(line)
    flush()

    claims = []
    for is_row, unit in units:
        unit = unit.replace("**", "").replace("`", "")
        if is_row:
            claims.append(unit)
            continue
        for sentence in split_sentences(unit):
            if len(sentence.split()) >= MIN_CLAIM_WORDS and not _DISCLAIMER.search(sentence):
                claims.append(sentence)
    return claims


def is_cited(claim: str) -> bool:
    return bool(CITE.search(claim))


def uncited_claims(body: str) -> list[str]:
    return [c for c in extract_claims(body) if not is_cited(c)]


def shorten(text: str, limit: int = 100) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit].rstrip() + "..."


def rejection_message(uncited: list[str], limit: int = 200) -> str:
    """What the model is told when a report is rejected for uncited claims."""
    listing = "\n".join(f"- {shorten(c, limit)}" for c in uncited)
    return (
        f"Report rejected: {len(uncited)} sentence(s) or table row(s) have no [n] citation:\n"
        f"{listing}\n"
        "For each one, either cite it from a source you read with read_page, or delete it. "
        "Then deliver the report again."
    )
