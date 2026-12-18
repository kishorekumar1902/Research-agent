"""HTML -> plain text. Stdlib only: this runs inside the sandbox container and on the host."""

import re
from html.parser import HTMLParser

# Subtrees with no article content. Their text is never kept.
DROP = frozenset(
    {"nav", "header", "footer", "aside", "form", "script", "style", "noscript", "menu", "title"}
)  # "title": the <head> page title is noise ("Page | Site"); search results already carry titles
SCRIPT_ONLY = frozenset({"script", "style", "noscript"})
PREFER = frozenset({"main", "article"})


class _Extractor(HTMLParser):
    def __init__(self, drop: frozenset[str]) -> None:
        super().__init__(convert_charrefs=True)
        self.drop = drop
        self.skip = 0  # >0 while inside a dropped element
        self.prefer = 0  # >0 while inside <main> / <article>
        self.everything: list[str] = []
        self.preferred: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in self.drop:
            self.skip += 1
        elif tag in PREFER:
            self.prefer += 1

    def handle_endtag(self, tag):
        if tag in self.drop:
            self.skip = max(0, self.skip - 1)
        elif tag in PREFER:
            self.prefer = max(0, self.prefer - 1)

    def handle_data(self, data):
        if self.skip:
            return
        self.everything.append(data)
        if self.prefer:
            self.preferred.append(data)


def _squash(parts: list[str]) -> str:
    return re.sub(r"\s+", " ", " ".join(parts)).strip()


def _extract(raw: str, drop: frozenset[str]) -> str:
    parser = _Extractor(drop)
    parser.feed(raw)
    parser.close()
    return _squash(parser.preferred) or _squash(parser.everything)


def html_to_text(raw: str) -> str:
    """Page text without navigation chrome, preferring <main>/<article> when the page has them.

    Callers truncate the result, so the length limit always applies after cleaning."""
    text = _extract(raw, DROP)
    if not text:
        # e.g. an unclosed <form> swallowed the whole page: keep everything except scripts/styles
        text = _extract(raw, SCRIPT_ONLY)
    return text
