import httpx

from research_agent.fetchers import HttpxFetcher
from research_agent.sandbox_runtime import fetch as fetch_mod
from research_agent.sandbox_runtime.cleantext import html_to_text

NAV_LINKS = "".join(f'<li><a href="/p{i}">Menu item {i}</a></li>' for i in range(300))
ARTICLE_SENTENCES = " ".join(f"Article sentence number {i} explains the topic." for i in range(40))


def test_long_nav_menu_before_the_article_is_dropped():
    page = f"""<html><head><title>T</title><style>.x{{color:red}}</style></head><body>
      <header><h1>Site Name</h1><nav><ul>{NAV_LINKS}</ul></nav></header>
      <div class="content"><p>{ARTICLE_SENTENCES}</p></div>
      <footer>Copyright Example Corp. Privacy. Terms.</footer></body></html>"""
    text = html_to_text(page)
    assert text.startswith("Article sentence number 0")
    for chrome in ("Menu item", "Site Name", "Copyright", "color:red"):
        assert chrome not in text


def test_main_is_preferred_and_chrome_inside_it_is_dropped():
    page = """<body>
      <div>Cookie banner: accept all cookies.</div>
      <nav>Home About Contact</nav>
      <main>
        <h1>Real Title</h1>
        <p>The main content paragraph.</p>
        <aside>Related: other stories you may like</aside>
        <form><label>Subscribe</label><input name="email"></form>
        <menu><li>Print</li><li>Share</li></menu>
        <script>track()</script>
        <p>A second main paragraph.</p>
      </main>
      <footer>Footer links</footer></body>"""
    assert html_to_text(page) == "Real Title The main content paragraph. A second main paragraph."


def test_article_is_preferred_over_the_rest_of_the_page():
    page = """<body><div>Outside text that is not the article.</div>
      <article><p>Inside the article.</p></article>
      <article><p>Another article block.</p></article></body>"""
    assert html_to_text(page) == "Inside the article. Another article block."


def test_page_with_neither_main_nor_article_keeps_body_text():
    page = """<html><body>
      <p>First paragraph with &amp; entity.</p>
      <div><span>Second</span> <b>block</b></div>
      <nav>Skip me</nav><aside>Skip me too</aside><footer>Skip footer</footer>
      <script>var x = "Skip script";</script></body></html>"""
    assert html_to_text(page) == "First paragraph with & entity. Second block"


def test_nested_dropped_elements_do_not_leak():
    page = "<main>Keep one.<nav>Drop<ul><li><nav>inner</nav>still nav</li></ul></nav> Keep two.</main>"
    assert html_to_text(page) == "Keep one. Keep two."


def test_unclosed_form_does_not_swallow_the_page():
    page = "<body><form action='/s'><p>All the real content sits after an unclosed form.</p></body>"
    assert html_to_text(page) == "All the real content sits after an unclosed form."


def test_plain_fragments_and_junk_still_work():
    assert html_to_text("") == ""
    assert html_to_text("just text, no tags") == "just text, no tags"
    assert html_to_text("<p>unclosed <b>bold and <i>italic") == "unclosed bold and italic"


# --- the 4,000-character limit applies after cleaning ----------------------------------------


def test_limit_is_applied_after_cleaning_in_the_container_fetch():
    page = f"<body><nav><ul>{NAV_LINKS}</ul></nav><main><p>{ARTICLE_SENTENCES}</p></main></body>"
    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, headers={"content-type": "text/html"}, text=page)
        ),
        follow_redirects=False,
    )
    out = fetch_mod.fetch(
        "http://example.com/", max_chars=200, client=client, resolver=lambda host: ["93.184.216.34"]
    )
    assert out["truncated"] is True and len(out["text"]) == 200
    assert out["text"].startswith("Article sentence number 0")  # 200 chars of article, none of the nav
    assert "Menu item" not in out["text"]


async def test_limit_is_applied_after_cleaning_in_the_in_process_fetcher():
    page = f"<body><nav><ul>{NAV_LINKS}</ul></nav><article><p>{ARTICLE_SENTENCES}</p></article></body>"
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, text=page))) as c:
        result = await HttpxFetcher(c, max_chars=4000).fetch("http://example.com/")
    assert len(result.text) <= 4000 and "Menu item" not in result.text
    assert result.text.startswith("Article sentence number 0")
    # the 40 article sentences are ~1.9k chars: all of them fit, where nav-first text would have eaten the limit
    assert "Article sentence number 39" in result.text and not result.truncated
