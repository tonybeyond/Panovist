import json

import httpx
import numpy as np
import pytest
from pydantic import BaseModel

from panovist.cluster import canonical_url, greedy_clusters
from panovist.fetch import Fetcher, UnsafeURL, check_public
from panovist.freshrss import FreshRSS, FreshRSSError, html_to_text
from panovist.llm import LLM, LLMError, extract_json
from panovist.pipeline import Sentence, StoryDraft, check_draft, unsupported_numbers


# --- clustering ------------------------------------------------------------

def test_canonical_url_drops_tracking_fragment_and_www():
    a = canonical_url("https://www.Example.com/a/b/?utm_source=x&id=3#top")
    assert a == canonical_url("https://example.com/a/b?id=3")


def test_greedy_clusters_groups_close_vectors():
    v = np.array([[1, 0, 0], [0.98, 0.05, 0], [0, 1, 0], [0.02, 0.99, 0], [0, 0, 1]], dtype=np.float32)
    assert greedy_clusters(v, 0.9) == [[0, 1], [2, 3], [4]]
    assert greedy_clusters(np.zeros((0, 3), dtype=np.float32), 0.9) == []


# --- citations -------------------------------------------------------------

def test_check_draft_drops_uncited_and_unknown_sources():
    draft = StoryDraft(
        headline="h",
        sentences=[
            Sentence(text="Cited fact [S1].", sources=["s1"]),
            Sentence(text="No source.", sources=[]),
            Sentence(text="Invented source.", sources=["S9"]),
        ],
    )
    kept, dropped = check_draft(draft, {"S1": "Cited fact in the article."})
    assert dropped == 2
    assert kept == [{"text": "Cited fact.", "sources": ["S1"], "flagged": False}]


def test_numbers_must_come_from_the_cited_source():
    source = "Le groupe pèse 3 500 milliards de dollars et détient 82 % des voix."
    assert unsupported_numbers("Il pèse 3500 milliards et 82 % des voix.", source) == []
    assert unsupported_numbers("Il pèse 4 200 milliards.", source) == ["4 200"]
    draft = StoryDraft(headline="h", sentences=[Sentence(text="Il pèse 4 200 milliards.", sources=["S1"])])
    kept, _ = check_draft(draft, {"S1": source})
    assert kept[0]["flagged"] is True


# --- SSRF guard ------------------------------------------------------------

@pytest.mark.parametrize(
    "url,addresses",
    [
        ("http://internal.example/", ["10.0.0.5"]),
        ("http://localhost/", ["127.0.0.1"]),
        ("http://meta.example/", ["169.254.169.254"]),
        ("http://v6.example/", ["::1"]),
        ("http://mapped.example/", ["::ffff:192.168.1.1"]),
        ("http://mixed.example/", ["93.184.216.34", "192.168.1.1"]),
        ("ftp://example.com/", ["93.184.216.34"]),
        ("http://user:pw@example.com/", ["93.184.216.34"]),
        ("http://cgnat.example/", ["100.64.1.2"]),
        ("http://nat64.example/", ["64:ff9b::a00:5"]),
        ("http://sixtofour.example/", ["2002:a00:5::1"]),
        ("http://odd.example/", ["not-an-address"]),
    ],
)
def test_check_public_rejects(url, addresses):
    with pytest.raises(UnsafeURL):
        check_public(url, lambda host: addresses)


def test_check_public_accepts_public_address():
    assert check_public("https://example.com/a", lambda host: ["93.184.216.34", "93.184.216.34"]) == ["93.184.216.34"]


def test_fetcher_connects_to_the_checked_address():
    """The request goes to the validated IP; the name only travels as Host header and TLS server name."""
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), request.headers["host"], request.extensions.get("sni_hostname")))
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        return httpx.Response(200, text="<html><body><p>text</p></body></html>")

    fetcher = Fetcher(
        "test", client=httpx.Client(transport=httpx.MockTransport(handler)), resolve=lambda h: ["2606:4700::1111"], delay=0
    )
    fetcher.article_text("https://news.example:8443/a/b?x=1#frag")
    assert seen[1] == ("https://[2606:4700::1111]:8443/a/b?x=1", "news.example:8443", "news.example")


def test_fetcher_tries_the_next_checked_address_when_one_refuses():
    tried = []

    def handler(request: httpx.Request) -> httpx.Response:
        tried.append(request.url.host)
        if request.url.host == "93.184.216.1":
            raise httpx.ConnectError("refused")
        return httpx.Response(404)

    fetcher = Fetcher(
        "test",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        resolve=lambda h: ["93.184.216.1", "93.184.216.2"],
        delay=0,
    )
    assert fetcher.article_text("http://public.example/story") == ""
    assert tried[:2] == ["93.184.216.1", "93.184.216.2"]


def test_fetcher_revalidates_redirect_targets():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        return httpx.Response(302, headers={"location": "http://private.example/secret"})

    def resolve(host):
        return ["10.0.0.5"] if host == "private.example" else ["93.184.216.34"]

    fetcher = Fetcher("test", client=httpx.Client(transport=httpx.MockTransport(handler)), resolve=resolve, delay=0)
    assert fetcher.article_text("http://public.example/story") == ""


def test_fetcher_respects_robots_txt():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nDisallow: /")
        return httpx.Response(200, text="<html><body><p>text</p></body></html>")

    fetcher = Fetcher(
        "test", client=httpx.Client(transport=httpx.MockTransport(handler)), resolve=lambda h: ["93.184.216.34"], delay=0
    )
    assert fetcher.article_text("http://public.example/story") == ""
    assert seen == ["/robots.txt"]


# --- FreshRSS client -------------------------------------------------------

def greader(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    if path.endswith("/accounts/ClientLogin"):
        ok = b"Passwd=good" in request.content
        return httpx.Response(200 if ok else 401, text="SID=u/x\nAuth=u/x\n" if ok else "Unauthorized")
    assert request.headers["authorization"] == "GoogleLogin auth=u/x"
    if path.endswith("/tag/list"):
        return httpx.Response(200, json={"tags": [
            {"id": "user/-/state/com.google/starred"},
            {"id": "user/-/label/Techno", "type": "folder"},
            {"id": "user/-/label/News French", "type": "folder"},
            {"id": "user/-/label/todo", "type": "tag"},
        ]})
    if "/stream/contents/user/-/label/News%20French" in request.url.raw_path.decode():
        page2 = request.url.params.get("c") == "next"
        item = {
            "id": "tag:google.com,2005:reader/item/000000000000000" + ("2" if page2 else "1"),
            "title": "Titre &amp; suite",
            "published": 100,
            "crawlTimeMsec": "200000",
            "canonical": [{"href": "https://example.com/a"}],
            "summary": {"content": "<p>Un <b>texte</b>.</p><script>x()</script>"},
            "origin": {"streamId": "feed/1", "title": "Le Journal"},
        }
        return httpx.Response(200, json={"items": [item], **({} if page2 else {"continuation": "next"})})
    return httpx.Response(404)


def client(password="good") -> FreshRSS:
    return FreshRSS("http://rss.test/", "u", password, client=httpx.Client(transport=httpx.MockTransport(greader)))


def test_freshrss_lists_only_folders():
    assert client().categories() == ["News French", "Techno"]


def test_freshrss_stream_follows_continuation_and_cleans_content():
    articles = client().stream("News French", since=0)
    assert [a.id for a in articles] == ["0000000000000001", "0000000000000002"]
    a = articles[0]
    assert (a.title, a.content, a.url, a.feed_title, a.crawled) == (
        "Titre & suite", "Un texte.", "https://example.com/a", "Le Journal", 200)


def test_freshrss_bad_password_is_a_clear_error():
    with pytest.raises(FreshRSSError):
        client("bad").categories()


def test_html_to_text_keeps_paragraph_breaks():
    assert html_to_text("<p>a</p><p>b&nbsp;c</p>") == "a\nb c"


# --- LLM JSON handling -----------------------------------------------------

class Out(BaseModel):
    n: int


def llm_with(answers: list[str]) -> LLM:
    it = iter(answers)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"content": next(it)}, "prompt_eval_count": 5, "eval_count": 2})

    return LLM("ollama", "http://llm.test", "m", "e", client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_extract_json_strips_fences_and_thinking():
    assert json.loads(extract_json('<think>hmm {x}</think>```json\n{"n": 1}\n```')) == {"n": 1}


def test_chat_json_repairs_once_then_fails():
    llm = llm_with(["not json", '{"n": 3}'])
    assert llm.chat_json("s", "u", Out).n == 3
    assert (llm.calls, llm.tokens_in, llm.tokens_out) == (2, 10, 4)
    with pytest.raises(LLMError):
        llm_with(["nope", '{"n": "x"}']).chat_json("s", "u", Out)
