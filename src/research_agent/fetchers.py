from dataclasses import dataclass
from typing import Protocol

import httpx

from .sandbox_runtime.cleantext import html_to_text


@dataclass
class FetchResult:
    text: str = ""
    final_url: str = ""
    truncated: bool = False
    error: str | None = None
    blocked: bool = False
    reason: str = ""


class Fetcher(Protocol):
    async def fetch(self, url: str) -> FetchResult: ...


class HttpxFetcher:
    """In-process fetch with no isolation or allowlist. Used by tests and SANDBOX=off."""

    def __init__(self, client: httpx.AsyncClient, max_chars: int = 4000) -> None:
        self.client = client
        self.max_chars = max_chars

    async def fetch(self, url: str) -> FetchResult:
        try:
            resp = await self.client.get(url, follow_redirects=True)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            return FetchResult(error=f"fetch failed: {exc}")
        text = html_to_text(resp.text)
        return FetchResult(
            text=text[: self.max_chars], final_url=url, truncated=len(text) > self.max_chars
        )
