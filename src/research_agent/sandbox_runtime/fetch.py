"""Runs inside the sandbox container: fetch one URL, re-check every redirect hop, return clean text.

Prints exactly one JSON object on stdout:
  {"status", "final_url", "text", "truncated"} | {"blocked", "reason", "url", "hop"} | {"error"}
"""

import json
import os
import sys
from urllib.parse import urljoin

import httpx

try:  # imported as part of the package (host tests)
    from . import cleantext, policy
except ImportError:  # run as a script in the container, files side by side in /app
    import cleantext
    import policy

MAX_HOPS = 5
MAX_BYTES = 1_000_000
TEXT_TYPES = ("text/", "application/xhtml+xml", "application/xml")


def fetch(
    url: str,
    allowed_domains=(),
    max_chars: int = 4000,
    client: httpx.Client | None = None,
    resolver=policy.default_resolver,
) -> dict:
    own = client is None
    client = client or httpx.Client(
        timeout=15, follow_redirects=False, headers={"User-Agent": "research-agent/0.1"}
    )
    try:
        for hop in range(MAX_HOPS + 1):
            decision = policy.check_url(url, allowed_domains, resolver)
            if not decision.allowed:
                return {"blocked": True, "reason": decision.reason, "url": url, "hop": hop}
            try:
                with client.stream("GET", url) as response:
                    if response.is_redirect:
                        location = response.headers.get("location")
                        if not location:
                            return {"error": "redirect without location"}
                        url = urljoin(url, location)
                        continue
                    if response.status_code >= 400:
                        return {"error": f"HTTP {response.status_code}"}
                    ctype = response.headers.get("content-type", "text/html")
                    ctype = ctype.split(";")[0].strip().lower()
                    if not ctype.startswith(TEXT_TYPES):
                        return {"error": f"unsupported content type: {ctype}"}
                    body = bytearray()
                    for chunk in response.iter_bytes():
                        body.extend(chunk)
                        if len(body) > MAX_BYTES:
                            break
                    text = cleantext.html_to_text(
                        bytes(body).decode(response.encoding or "utf-8", errors="replace")
                    )
                    status = response.status_code
            except httpx.HTTPError as exc:
                return {"error": f"{type(exc).__name__}: {exc}"}
            return {
                "status": status,
                "final_url": url,
                "text": text[:max_chars],
                "truncated": len(text) > max_chars,
            }
        return {"error": "too many redirects"}
    finally:
        if own:
            client.close()


def main() -> None:
    if len(sys.argv) != 2:
        print(json.dumps({"error": "usage: fetch.py URL"}))
        return
    allowed = policy.parse_domains(os.environ.get("FETCH_ALLOWED_DOMAINS", ""))
    max_chars = int(os.environ.get("FETCH_MAX_CHARS", "4000"))
    print(json.dumps(fetch(sys.argv[1], allowed, max_chars)))


if __name__ == "__main__":
    main()
