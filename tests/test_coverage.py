import json
import re
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from panovist.config import Settings
from panovist.coverage import Coverer, Hit, label_of, parse_outlets, relevant, summarize
from panovist.db import Database
from panovist.llm import LLMError
from panovist.searx import SearchOutcome, SearchResult, SearxError
from panovist.web import create_app
from test_web import login, make_settings, seed, token_of


# --- pure functions ------------------------------------------------------------

def test_parse_outlets():
    text = """
    # comment
    https://www.LeMonde.fr/politique = centre gauche
    rts.ch=public
    noequals
    = nodomain
    empty =
    rts.ch = Public service
    http://Example.com = x = y
    """
    out = parse_outlets(text)
    assert out == {"lemonde.fr": "centre gauche", "rts.ch": "Public service", "example.com": "x = y"}
    assert list(out) == ["lemonde.fr", "rts.ch", "example.com"]
    assert parse_outlets("") == {}


def test_label_of():
    table = {"rts.ch": "public", "info.rts.ch": "news", "lemonde.fr": "centre"}
    assert label_of("rts.ch", table) == "public"
    assert label_of("www.RTS.ch", table) == "public"
    assert label_of("play.rts.ch", table) == "public"
    assert label_of("x.info.rts.ch", table) == "news"
    assert label_of("notrts.ch", table) == ""
    assert label_of("other.org", table) == ""


def test_summarize():
    table = {"a.com": "left", "b.com": "left", "c.com": "right", "z.org": "centre", "y.org": "x"}
    hits = [
        Hit("http://a.com/1", "A1", "a.com"),
        Hit("http://a.com/1", "A1 again", "a.com"),
        Hit("http://u.net/1", "U", "u.net"),
        Hit("http://a.com/2", "A2", "a.com"),
        Hit("http://a.com/3", "A3", "a.com"),
        Hit("http://a.com/4", "A4", "a.com"),
        Hit("http://b.com/1", "B", "b.com"),
        Hit("http://c.com/1", "C", "c.com"),
        Hit("http://m.y.org/1", "Y", "m.y.org"),
    ]
    s = summarize(hits, table)
    assert [o["site"] for o in s["outlets"]] == ["a.com", "u.net", "b.com", "c.com", "m.y.org"]
    assert [a["url"] for a in s["outlets"][0]["articles"]] == ["http://a.com/1", "http://a.com/2", "http://a.com/3"]
    assert s["outlets"][1]["label"] == ""
    assert s["labels"] == [
        {"label": "left", "count": 2}, {"label": "right", "count": 1}, {"label": "x", "count": 1},
        {"label": "", "count": 1},
    ]
    assert s["missing"] == [{"site": "z.org", "label": "centre"}]
    empty = summarize([], {})
    assert empty == {"outlets": [], "labels": [], "missing": []}


def test_relevant():
    story = np.array([1.0, 0.0])
    cands = np.array([[1.0, 0.1], [0.0, 1.0], [0.0, 0.0], [2.0, 0.0]])
    assert relevant(story, cands, 0.9) == [0, 3]
    assert relevant(story, np.zeros((0, 2)), 0.1) == []
    assert relevant(np.zeros(2), cands, 0.0) == []


# --- Coverer -------------------------------------------------------------------

def result(url, title="t", snippet=""):
    return SearchResult(url, title, snippet, (), None)


class FakeSearx:
    def __init__(self, results=(), error=None):
        self.results, self.error, self.calls = list(results), error, []

    def search(self, query, **kw):
        self.calls.append((query, kw))
        if self.error:
            raise self.error
        return SearchOutcome(tuple(self.results), ())


class FakeLLM:
    """Embeds a text as [1, 0] when it mentions the budget or the seeded headline, else [0, 1]."""

    def __init__(self, error=None):
        self.error = error

    def embed(self, texts):
        if self.error:
            raise self.error
        return np.array([[1.0, 0.0] if "budget" in t.lower() or "headline" in t.lower() else [0.0, 1.0] for t in texts], dtype=np.float32)


@pytest.fixture
def db(tmp_path):
    d = Database(tmp_path / "t.db")
    yield d
    d.close()


def make(db, searx, llm=None, **kw):
    settings = Settings(_env_file=None, data_dir=".", llm_model="m", language="en", searxng_url="http://searx.test", **kw)
    return Coverer(settings, db, searx, llm or FakeLLM())


def test_coverer_done(db):
    db.set_setting("outlets", "a.com = left\nz.org = right")
    cid = db.start_coverage("Budget voted", "Budget voted. The budget passed.", "/")
    searx = FakeSearx([
        result("http://a.com/1", "Budget news", "the budget"),
        result("http://b.com/1", "Football", "goal"),
        result("ftp://x.com/1", "Budget"),
        result("http://www.a.com/2", "Budget again"),
    ])
    make(db, searx).run(cid)
    row = db.coverage(cid)
    assert row["status"] == "done" and row["error"] == ""
    res = json.loads(row["results"])
    assert res["found"] == 4 and res["kept"] == 2
    assert [o["site"] for o in res["outlets"]] == ["a.com"]
    assert res["outlets"][0]["label"] == "left"
    assert res["missing"] == [{"site": "z.org", "label": "right"}]
    assert searx.calls[0][0] == "Budget voted" and searx.calls[0][1]["max_results"] == 30


@pytest.mark.parametrize("kind", ["searx", "llm", "boom"])
def test_coverer_failure_is_stored(db, kind):
    cid = db.start_coverage("q", "ctx", "/")
    if kind == "searx":
        c = make(db, FakeSearx(error=SearxError("down")))
    elif kind == "llm":
        c = make(db, FakeSearx([result("http://a.com/1")]), FakeLLM(LLMError("no model")))
    else:
        c = make(db, FakeSearx([result("http://a.com/1")]), FakeLLM(ValueError("boom")))
    c.run(cid)
    row = db.coverage(cid)
    assert row["status"] == "failed" and row["error"] and "Traceback" not in row["error"]


def test_db_helpers(db):
    a = db.start_coverage("q", "c", "/")
    b = db.start_coverage("q", "c", "/")
    assert db.latest_coverages(["q", "other"]) == {"q": b}
    assert db.running_coverage()["id"] == a
    db.finish_coverage(a, "done", results={"x": 1})
    db.finish_coverage(b, "failed", "e")
    assert db.running_coverage() is None and db.coverage(99) is None


# --- web -----------------------------------------------------------------------

@pytest.fixture
def cclient(tmp_path):
    settings = make_settings(tmp_path, searxng_url="http://searx.test")
    seed(settings)
    seen = []

    def factory(db: Database) -> Coverer:
        seen.append(db)
        searx = FakeSearx([result("http://a.test/1", "Budget <b>vote</b>", "budget"), result("http://b.test/1", "Other")])
        db.set_setting("outlets", "a.test = left\nlost.test = right")
        return Coverer(settings, db, searx, FakeLLM())

    with TestClient(create_app(settings, coverer_factory=factory), follow_redirects=False) as c:
        yield c


def test_coverage_needs_login_csrf_and_a_story(cclient):
    assert cclient.post("/coverage", data={"story": "1"}).headers["location"] == "/login"
    assert cclient.get("/c/1").headers["location"] == "/login"
    login(cclient)
    assert cclient.post("/coverage", data={"story": "1"}).status_code == 403
    assert cclient.post("/coverage", data={"story": "99", "token": token_of(cclient)}).status_code == 404
    assert cclient.post("/coverage", data={"story": "x", "token": token_of(cclient)}).status_code == 404
    assert cclient.get("/c/999").status_code == 404


def test_coverage_flow(cclient):
    login(cclient)
    assert 'action="/coverage"' in cclient.get("/d/2026-01-01/News").text
    r = cclient.post("/coverage", data={"story": "1", "token": token_of(cclient), "back": "//evil.test"})
    assert r.status_code == 303
    url = r.headers["location"]
    assert re.fullmatch(r"/c/\d+", url)
    for _ in range(100):
        body = cclient.get(url).text
        if 'http-equiv="refresh"' not in body:
            break
        time.sleep(0.05)
    assert 'http-equiv="refresh"' not in body and "<script" not in body and "style=" not in body
    assert "a.test" in body and "left" in body and "lost.test" in body and "does not prove" in body
    assert "Budget &lt;b&gt;vote&lt;/b&gt;" in body and 'rel="noopener noreferrer"' in body
    assert 'href="/"' in body  # an unsafe back falls back to "/"
    assert cclient.get("/d/2026-01-01/News").text.count(f'href="{url}"') == 1


def test_coverage_hidden_without_searxng(tmp_path):
    settings = make_settings(tmp_path)
    seed(settings)
    with TestClient(create_app(settings), follow_redirects=False) as c:
        login(c)
        assert 'action="/coverage"' not in c.get("/d/2026-01-01/News").text
        assert c.post("/coverage", data={"story": "1", "token": token_of(c)}).status_code == 404
        assert c.get("/c/1").status_code == 404


def test_outlets_form(cclient):
    login(cclient)
    assert cclient.post("/settings/outlets", data={"outlets": "a = b"}).status_code == 403
    token = token_of(cclient)
    assert cclient.post("/settings/outlets", data={"token": token, "outlets": "x" * 20001}).status_code == 400
    r = cclient.post("/settings/outlets", data={"token": token, "outlets": "lemonde.fr = centre <b>"})
    assert (r.status_code, r.headers["location"]) == (303, "/settings")
    page = cclient.get("/settings").text
    assert "lemonde.fr = centre &lt;b&gt;" in page and 'name="outlets"' in page


def test_settings_page_has_one_outlets_form_and_a_plain_title(cclient):
    login(cclient)
    body = cclient.get("/settings").text
    title = re.search(r"<title>(.*?)</title>", body, re.S).group(1)
    assert "<" not in title and "\n" not in title.strip()
    assert body.count('action="/settings/outlets"') == 1 and body.count("<textarea") == 2
    assert body.index("</head>") < body.index("<textarea")


def test_a_similar_domain_is_not_the_outlet():
    out = summarize([Hit("https://lemondeinformatique.fr/1", "T", "lemondeinformatique.fr")], {"lemonde.fr": "centre gauche"})
    assert out["outlets"][0]["label"] == "" and out["missing"] == [{"site": "lemonde.fr", "label": "centre gauche"}]


def test_focus_form(cclient):
    login(cclient)
    assert cclient.post("/settings/focus", data={"focus": "a = b"}).status_code == 403
    token = token_of(cclient)
    assert cclient.post("/settings/focus", data={"token": token, "focus": "x" * 5001}).status_code == 400
    r = cclient.post("/settings/focus", data={"token": token, "focus": "News = Suisse <b>d'abord</b>"})
    assert r.status_code == 303 and r.headers["location"] == "/settings"
    body = cclient.get("/settings").text
    assert "News = Suisse &lt;b&gt;d" in body and "<b>d" not in body
    assert body.count('action="/settings/focus"') == 1
