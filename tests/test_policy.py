import httpx
import pytest

from research_agent.sandbox_runtime import fetch as fetch_mod
from research_agent.sandbox_runtime.policy import check_url, parse_domains

PUBLIC = {"example.com": ["93.184.216.34"], "good.com": ["8.8.8.8"], "evil.com": ["8.8.4.4"]}


def resolver(host):
    if host in PUBLIC:
        return PUBLIC[host]
    if host.endswith((".example.com", ".good.com", ".evil.com")) or host == "notexample.com":
        return ["8.8.8.8"]
    if host == "rebind.test":
        return ["10.0.0.5"]
    if host == "mixed.test":
        return ["8.8.8.8", "127.0.0.1"]
    raise OSError("nxdomain")


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/page",
        "http://example.com:80/x",
        "https://good.com:443/",
        "http://8.8.8.8/",
    ],
)
def test_allowed(url):
    assert check_url(url, resolver=resolver).allowed


@pytest.mark.parametrize(
    "url,reason",
    [
        ("ftp://example.com/", "scheme"),
        ("file:///etc/passwd", "scheme"),
        ("javascript:alert(1)", "scheme"),
        ("//example.com/", "scheme"),
        ("https://example.com:8080/", "port"),
        ("http://example.com:22/", "port"),
        ("http://user:pw@example.com/", "credentials"),
        ("http://good.com@127.0.0.1/", "credentials"),
        ("http://127.0.0.1/", "non-public"),
        ("http://127.1/", "numeric"),
        ("http://2130706433/", "numeric"),
        ("http://0x7f000001/", "numeric"),
        ("http://017700000001/", "numeric"),
        ("http://10.1.2.3/", "non-public"),
        ("http://192.168.0.1/", "non-public"),
        ("http://172.16.0.9/", "non-public"),
        ("http://100.64.0.1/", "non-public"),
        ("http://169.254.169.254/latest/meta-data", "non-public"),
        ("http://[::1]/", "non-public"),
        ("http://[::ffff:127.0.0.1]/", "non-public"),
        ("http://[::ffff:169.254.169.254]/", "non-public"),
        ("http://[fe80::1]/", "non-public"),
        ("http://[64:ff9b::7f00:1]/", "non-public"),
        ("http://localhost/", "internal"),
        ("http://LOCALHOST./", "internal"),
        ("http://foo.localhost/", "internal"),
        ("http://metadata.google.internal/", "internal"),
        ("http://printer.local/", "internal"),
        ("http://rebind.test/", "non-public"),
        ("http://mixed.test/", "non-public"),
        ("http://nope.test/", "dns"),
        ("http://example.com\\@127.0.0.1/", "illegal"),
        ("http://exa mple.com/", "illegal"),
        ("http:///nohost", "missing"),
        ("", "scheme"),
    ],
)
def test_blocked(url, reason):
    decision = check_url(url, resolver=resolver)
    assert not decision.allowed
    assert reason in decision.reason


def test_domain_allowlist_exact_and_subdomain_only():
    domains = parse_domains("Example.com, *.good.com")
    assert check_url("https://example.com/", domains, resolver).allowed
    assert check_url("https://sub.example.com/", domains, resolver).allowed
    assert check_url("https://good.com/", domains, resolver).allowed
    denied = check_url("https://evil.com/", domains, resolver)
    assert not denied.allowed and "allowlist" in denied.reason
    # suffix tricks must not match
    assert not check_url("https://notexample.com/", domains, resolver).allowed
    assert not check_url("https://example.com.evil.com/", domains, resolver).allowed


def test_empty_allowlist_means_any_public_domain():
    assert check_url("https://evil.com/", (), resolver).allowed


def test_parse_domains():
    assert parse_domains("") == ()
    assert parse_domains(" a.com , .b.org ,, *.c.io") == ("a.com", "b.org", "c.io")


# --- the same policy applied to every redirect hop, inside the container's fetch() ---


def make_client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=False)


def test_fetch_blocks_redirect_to_private_address():
    def handler(req):
        if req.url.host == "example.com":
            return httpx.Response(302, headers={"location": "http://169.254.169.254/latest"})
        pytest.fail("must not request the blocked hop")

    out = fetch_mod.fetch("http://example.com/", client=make_client(handler), resolver=resolver)
    assert out["blocked"] and out["hop"] == 1 and "non-public" in out["reason"]


def test_fetch_follows_allowed_redirect_and_cleans_text():
    def handler(req):
        if req.url.path == "/start":
            return httpx.Response(301, headers={"location": "/final"})
        return httpx.Response(
            200, headers={"content-type": "text/html"}, text="<script>x()</script><p>Hi &amp; bye</p>"
        )

    out = fetch_mod.fetch(
        "http://example.com/start", client=make_client(handler), resolver=resolver
    )
    assert out["text"] == "Hi & bye" and out["final_url"] == "http://example.com/final"


def test_fetch_redirect_loop_and_binary_content_are_errors():
    loop = fetch_mod.fetch(
        "http://example.com/",
        client=make_client(lambda r: httpx.Response(302, headers={"location": "/"})),
        resolver=resolver,
    )
    assert loop["error"] == "too many redirects"
    binary = fetch_mod.fetch(
        "http://example.com/",
        client=make_client(lambda r: httpx.Response(200, headers={"content-type": "image/png"}, content=b"x")),
        resolver=resolver,
    )
    assert "unsupported content type" in binary["error"]


def test_fetch_truncates_inside_the_sandbox():
    html = "<p>" + "word " * 500 + "</p>"
    out = fetch_mod.fetch(
        "http://example.com/",
        max_chars=50,
        client=make_client(lambda r: httpx.Response(200, headers={"content-type": "text/html"}, text=html)),
        resolver=resolver,
    )
    assert len(out["text"]) == 50 and out["truncated"] is True
