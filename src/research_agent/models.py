from pydantic import BaseModel, Field


SNIPPET_ONLY = "(snippet only)"  # marker in the rendered source list


class Source(BaseModel):
    id: int
    url: str
    title: str = ""
    read: bool = False  # True once read_page fetched it; False = seen only in search results


class SearchInput(BaseModel):
    query: str = Field(min_length=1)
    max_results: int = Field(default=5, ge=1, le=10)


class SearchResult(BaseModel):
    source_id: int
    title: str
    url: str
    snippet: str


class SearchOutput(BaseModel):
    results: list[SearchResult] = []
    error: str | None = None


class ReadPageInput(BaseModel):
    url: str


class PageContent(BaseModel):
    source_id: int | None = None
    url: str
    text: str = ""
    truncated: bool = False
    error: str | None = None


class ReportInput(BaseModel):
    title: str
    body: str = Field(description="Markdown body; cite sources inline as [1], [2].")


class Report(BaseModel):
    title: str
    body: str
    sources: list[Source]
    partial: bool = False

    def render(self) -> str:
        lines = [f"# {self.title}", ""]
        if self.partial:
            lines += ["> Partial report: the run hit its step or budget cap.", ""]
        lines += [self.body, "", "## Sources"]
        lines += [
            f"[{s.id}] {s.title + ' - ' if s.title else ''}{s.url}"
            + ("" if s.read else f" {SNIPPET_ONLY}")
            for s in self.sources
        ]
        return "\n".join(lines)


class ReportOutput(BaseModel):
    report: Report | None = None
    error: str | None = None


class SubQueries(BaseModel):
    queries: list[str] = Field(min_length=1)


class SearchFindings(BaseModel):
    selected_source_ids: list[int] = Field(
        description="source_id values of the most relevant results returned by search"
    )


class PageNotes(BaseModel):
    bullets: list[str] = Field(description="Short factual bullets taken from the page")
