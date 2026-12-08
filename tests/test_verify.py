import json

import httpx
import pytest

from panovist.config import Settings
from panovist.db import Database
from panovist.freshrss import Article
from panovist.llm import LLMError
from panovist.searx import Searx
from panovist.verify import Claim, ClaimList, Judgement, Judgements, Verifier, claim_status, merge_results

QUOTE = "The city council approved a budget of 48 million francs on Tuesday"
ARTICLE = (
    "Local news. " + QUOTE + ", according to the mayor. "
    "The vote was held after three hours of debate and ended with 31 votes in favour and 12 against. "
    "Opposition members said the plan lacks funding for schools, while the mayor insisted that the budget is balanced "
    "and that the first projects will start in the spring, subject to a final review by the cantonal authorities."
)
WIRE = "Officials confirmed that the council approved the budget of 48 million francs after a long debate on Tuesday."
OTHER = "According to a second newsroom, councillors adopted a 48 million franc budget; schools were not funded."
DENY = "The budget voted on Tuesday amounts to 52 million francs, not 48 million, the finance office said in a statement."


class FakeLLM:
    model = "fake"

    def __init__(self, claims, judgements):
        self.claims = claims
        self.judgements = list(judgements)
        self.calls = self.tokens_in = self.tokens_out = 0
        self.users: list[str] = []

    def chat_json(self, system, user, model):
        self.calls += 1
        self.users.append(user)
        if model is ClaimList:
            return ClaimList(claims=self.claims)
        answer = self.judgements.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return Judgements(evidence=answer)


class FakeFetcher:
    def __init__(self, pages=None):
        self.pages = pages or {}
        self.asked: list[str] = []

    def article_text(self, url):
        self.asked.append(url)
        return self.pages.get(url, "")


def hit(url, title="t", snippet=""):
    return {"url": url, "title": title, "content": snippet}


def searx_for(by_query: dict[str, dict | int], seen: list | None = None) -> Searx:
    """A Searx over a mock transport: ``by_query`` maps a query to a JSON body or to an HTTP status."""

    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append((request.url.params["q"], request.url.params["language"]))
        answer = by_query.get(request.url.params["q"], {"results": []})
        return httpx.Response(answer, json={}) if isinstance(answer, int) else httpx.Response(200, json=answer)

    return Searx("http://searx.test", client=httpx.Client(transport=httpx.MockTransport(handler)), min_interval=0)


@pytest.fixture
def db(tmp_path):
    d = Database(tmp_path / "t.db")
    d.upsert_article(
        Article("a1", "News", "f1", "Feed", "Budget voted", "http://news.test/budget", 0, 0, ARTICLE), "2026-01-01"
    )
    yield d
    d.close()


def settings(**kw) -> Settings:
    return Settings(_env_file=None, **({"language": "en", "searxng_url": "http://searx.test", "llm_model": "m"} | kw))


def claim(query="council budget 48 million", query_en="") -> Claim:
    return Claim(text="The council approved a 48 million franc budget.", quote=QUOTE, query=query, query_en=query_en)


def verify(db, llm, searx, fetcher=None, **kw):
    vid = db.start_verification("a1")
    status = Verifier(settings(**kw), db, llm, searx, fetcher or FakeFetcher()).run(vid)
    return vid, status


def stored(db, vid):
    claims = db.claims(vid)
    return claims, [db.evidence(c["id"]) for c in claims]


def test_claim_status_from_origin_counts():
    assert [claim_status(*n) for n in [(0, 0), (1, 0), (2, 0), (5, 0), (2, 1), (0, 1)]] == [
        "unverified", "single_source", "corroborated", "corroborated", "contested", "contested",
    ]


def test_invented_article_quote_drops_the_claim(db):
    invented = Claim(text="x", quote="The mayor resigned yesterday evening in front of cameras", query="q")
    llm = FakeLLM([invented, claim()], [[]])
    vid, status = verify(db, llm, searx_for({"council budget 48 million": {"results": [hit("http://a.test/1")]}}))
    claims, _ = stored(db, vid)
    assert status == "done" and [c["text"] for c in claims] == [claim().text]


def test_own_site_is_excluded_and_unresponsive_engines_degrade(db):
    body = {
        "results": [hit("http://www.news.test/other", "own"), hit("http://a.test/1", "A", WIRE)],
        "unresponsive_engines": [["bing", "timeout"]],
    }
    llm = FakeLLM([claim()], [[Judgement(n=1, stance="supports", quote="approved the budget of 48 million francs")]])
    vid, status = verify(db, llm, searx_for({"council budget 48 million": body}))
    _, evidence = stored(db, vid)
    assert [e["site"] for e in evidence[0]] == ["a.test"]
    v = db.verification(vid)
    assert status == "done" and v["degraded"] == 1 and json.loads(v["engines_down"]) == ["bing"]


def test_invented_evidence_quote_is_downgraded_and_unknown_numbers_dropped(db):
    body = {"results": [hit("http://a.test/1", "A", WIRE)]}
    answer = [
        Judgement(n=1, stance="supports", quote="the mayor admitted the figures were wrong all along"),
        Judgement(n=7, stance="supports", quote="approved the budget of 48 million francs"),
    ]
    vid, _ = verify(db, FakeLLM([claim()], [answer]), searx_for({"council budget 48 million": body}))
    claims, evidence = stored(db, vid)
    assert [(e["stance"], e["quote"]) for e in evidence[0]] == [("unrelated", "")]
    assert (claims[0]["status"], claims[0]["origins_support"]) == ("unverified", 0)


def test_same_wire_text_on_two_sites_is_one_origin(db):
    body = {"results": [hit("http://a.test/1", "A", WIRE), hit("http://b.test/2", "B", WIRE)]}
    q = "approved the budget of 48 million francs"
    llm = FakeLLM([claim()], [[Judgement(n=1, stance="supports", quote=q), Judgement(n=2, stance="supports", quote=q)]])
    vid, _ = verify(db, llm, searx_for({"council budget 48 million": body}))
    claims, evidence = stored(db, vid)
    assert (claims[0]["status"], claims[0]["origins_support"]) == ("single_source", 1)
    assert len({e["origin_group"] for e in evidence[0]}) == 1


def test_two_distinct_origins_corroborate_and_snippet_is_flagged(db):
    body = {"results": [hit("http://a.test/1", "A", WIRE), hit("http://b.test/2", "B", OTHER)]}
    fetcher = FakeFetcher({"http://b.test/2": OTHER + " " + OTHER})  # b is read in full, a only as a snippet
    llm = FakeLLM(
        [claim()],
        [[
            Judgement(n=1, stance="supports", quote="approved the budget of 48 million francs"),
            Judgement(n=2, stance="supports", quote="adopted a 48 million franc budget"),
        ]],
    )
    vid, _ = verify(db, llm, searx_for({"council budget 48 million": body}), fetcher)
    claims, evidence = stored(db, vid)
    assert (claims[0]["status"], claims[0]["origins_support"]) == ("corroborated", 2)
    assert {e["site"]: e["fulltext"] for e in evidence[0]} == {"a.test": 0, "b.test": 1}


def test_one_contradiction_makes_the_claim_contested(db):
    body = {"results": [hit("http://a.test/1", "A", WIRE), hit("http://c.test/3", "C", DENY)]}
    llm = FakeLLM(
        [claim()],
        [[
            Judgement(n=1, stance="supports", quote="approved the budget of 48 million francs"),
            Judgement(n=2, stance="contradicts", quote="amounts to 52 million francs, not 48 million"),
        ]],
    )
    vid, _ = verify(db, llm, searx_for({"council budget 48 million": body}))
    claims, _ = stored(db, vid)
    assert (claims[0]["status"], claims[0]["origins_contradict"]) == ("contested", 1)


def test_no_results_is_unverified_and_degraded(db):
    vid, status = verify(db, FakeLLM([claim()], []), searx_for({}))
    claims, evidence = stored(db, vid)
    assert status == "done" and claims[0]["status"] == "unverified" and evidence == [[]]
    assert db.verification(vid)["degraded"] == 1


def test_english_query_is_searched_in_english_and_results_are_merged(db):
    seen: list = []
    by = {
        "budget conseil": {"results": [hit("http://a.test/1", "A", WIRE), hit("http://d.test/4", "D", OTHER)]},
        "council budget": {"results": [hit("http://a.test/1", "A", WIRE), hit("http://e.test/5", "E", DENY)]},
    }
    llm = FakeLLM([claim("budget conseil", "council budget")], [[]])
    verify(db, llm, searx_for(by, seen), verify_results=3, language="fr")
    assert seen == [("budget conseil", "fr"), ("council budget", "en")]
    assert llm.users[1].count("<evidence ") == 3  # a, d, e: the duplicate url is merged, the limit applies


def test_merge_results_interleaves_dedups_and_drops_own_site():
    from panovist.searx import SearchResult

    def r(url):
        return SearchResult(url, "", "", (), None)

    merged = merge_results([[r("http://x.test/1"), r("http://me.test/2")], [r("http://x.test/1"), r("http://y.test/3")]], "me.test", 5)
    assert [m.url for m in merged] == ["http://x.test/1", "http://y.test/3"]


def test_all_searches_failing_fails_the_verification(db):
    vid, status = verify(db, FakeLLM([claim()], []), searx_for({"council budget 48 million": 500}))
    v = db.verification(vid)
    assert status == "failed" and "search" in v["error"].lower()


def test_one_failed_search_is_recorded_not_fatal(db):
    second = Claim(text="The vote was 31 to 12.", quote="ended with 31 votes in favour and 12 against", query="vote count")
    by = {"council budget 48 million": 500, "vote count": {"results": [hit("http://a.test/1", "A", WIRE)]}}
    vid, status = verify(db, FakeLLM([claim(), second], [[]]), searx_for(by))
    assert status == "done" and db.verification(vid)["degraded"] == 1 and len(db.claims(vid)) == 2


def test_short_article_fails_with_a_message(db):
    db.upsert_article(Article("a2", "News", "f1", "Feed", "Tiny", "http://news.test/tiny", 0, 0, "Too short."), "2026-01-01")
    vid = db.start_verification("a2")
    assert Verifier(settings(), db, FakeLLM([], []), searx_for({}), FakeFetcher()).run(vid) == "failed"
    assert "too short" in db.verification(vid)["error"]


def test_article_text_is_fetched_when_the_feed_has_an_excerpt(db):
    db.upsert_article(Article("a3", "News", "f1", "Feed", "Excerpt", "http://news.test/x", 0, 0, "Excerpt only."), "2026-01-01")
    fetcher = FakeFetcher({"http://news.test/x": ARTICLE})
    v = Verifier(settings(), db, FakeLLM([], []), searx_for({}), fetcher)
    assert v.article_text(db.articles_by_id(["a3"])["a3"]).startswith("Local news")
    assert db.articles_by_id(["a3"])["a3"]["fulltext"] == ARTICLE


def test_llm_failure_ends_in_a_failed_state_with_usage(db):
    class Boom(FakeLLM):
        def chat_json(self, *a):
            self.calls += 1
            raise LLMError("model down")

    vid, status = verify(db, Boom([], []), searx_for({}))
    v = db.verification(vid)
    assert status == "failed" and "model down" in v["error"] and v["llm_calls"] == 1


def test_running_verifications_are_failed_on_open(tmp_path):
    d = Database(tmp_path / "x.db")
    vid = d.start_verification("a1")
    d.close()
    d = Database(tmp_path / "x.db")
    assert d.verification(vid)["status"] == "failed"
    d.close()


def test_merge_results_drops_hostless_and_own_site_urls():
    from panovist.searx import SearchResult
    from panovist.verify import merge_results

    def r(url):
        return SearchResult(url, "t", "s", (), None)

    a = [r("http:///go/v1/abc"), r("https://www.own.example/1"), r("https://a.example/1"), r("https://c.example/1")]
    b = [r("https://b.example/1"), r("https://a.example/1")]
    assert [x.url for x in merge_results([a, b], "own.example", 2)] == ["https://b.example/1", "https://a.example/1"]


def test_a_blocked_engine_alone_does_not_mean_incomplete_coverage(db):
    """Two engines answered and every claim got results: one blocked engine is routine, not a warning."""
    body = {
        "results": [
            {**hit("http://a.test/1", "A", WIRE), "engines": ["brave"]},
            {**hit("http://b.test/1", "B", OTHER), "engines": ["yahoo", "google"]},
        ],
        "unresponsive_engines": [["google", "Suspended: access denied"], ["qwant", "access denied"]],
    }
    llm = FakeLLM([claim()], [[]])
    seen: list = []
    vid, status = verify(db, llm, searx_for({"council budget 48 million": body}, seen))
    v = db.verification(vid)
    assert status == "done" and v["degraded"] == 0
    assert json.loads(v["engines_down"]) == ["qwant"]  # google answered through another result
