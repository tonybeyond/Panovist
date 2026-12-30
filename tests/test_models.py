"""Choice of the summary model, and comparison of two models on the same category and day."""

import re
import sqlite3
import threading
import time

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

import panovist.cli as cli
import panovist.web as web
from panovist.config import Settings
from panovist.db import Database
from panovist.llm import LLM, LLMError
from panovist.pipeline import Briefer, Sentence, StoryDraft, build
from panovist.views import human_duration
from panovist.web import create_app
from test_web import login, make_settings, seed, token_of

DAY = "2026-01-01"
OLD_SCHEMA = """
CREATE TABLE briefings (
    id INTEGER PRIMARY KEY,
    day TEXT NOT NULL,
    category TEXT NOT NULL,
    status TEXT NOT NULL,
    step TEXT NOT NULL DEFAULT '',
    error TEXT NOT NULL DEFAULT '',
    started_at INTEGER NOT NULL,
    finished_at INTEGER,
    n_articles INTEGER NOT NULL DEFAULT 0,
    n_clusters INTEGER NOT NULL DEFAULT 0,
    llm_calls INTEGER NOT NULL DEFAULT 0,
    tokens_in INTEGER NOT NULL DEFAULT 0,
    tokens_out INTEGER NOT NULL DEFAULT 0,
    model TEXT NOT NULL DEFAULT '',
    UNIQUE (day, category)
);
CREATE TABLE stories (
    id INTEGER PRIMARY KEY,
    briefing_id INTEGER NOT NULL REFERENCES briefings (id) ON DELETE CASCADE,
    rank INTEGER NOT NULL,
    headline TEXT NOT NULL,
    why TEXT NOT NULL,
    sentences TEXT NOT NULL,
    article_ids TEXT NOT NULL
);
"""


# --- storage ---------------------------------------------------------------

def old_database(path):
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(OLD_SCHEMA)
    conn.execute(
        "INSERT INTO briefings (id, day, category, status, started_at, finished_at, n_articles, llm_calls, model)"
        " VALUES (5, '2026-01-01', 'News', 'done', 100, 160, 12, 7, 'old-model'),"
        " (9, '2026-01-01', 'Tech', 'empty', 200, 201, 0, 0, 'old-model'),"
        " (12, '2025-12-31', 'News', 'done', 300, 330, 4, 2, 'older-model')"
    )
    for sid, bid, rank in [(1, 5, 1), (2, 5, 2), (3, 12, 1), (4, 12, 2), (5, 12, 3)]:
        conn.execute(
            "INSERT INTO stories (id, briefing_id, rank, headline, why, sentences, article_ids) VALUES (?,?,?,?,?,?,?)",
            (sid, bid, rank, f"Headline {sid}", "", "[]", "[]"),
        )
    conn.commit()
    conn.close()


def test_old_database_is_migrated_without_losing_anything(tmp_path):
    path = tmp_path / "old.db"
    old_database(path)
    db = Database(path)
    rows = {r["id"]: r for r in db._q("SELECT * FROM briefings")}
    assert sorted(rows) == [5, 9, 12]
    assert (rows[5]["day"], rows[5]["category"], rows[5]["model"], rows[5]["llm_calls"]) == (DAY, "News", "old-model", 7)
    assert (rows[5]["started_at"], rows[5]["finished_at"], rows[5]["variant"]) == (100, 160, "")
    assert rows[9]["status"] == "empty" and rows[12]["model"] == "older-model"
    # every story is still there and still attached to the same briefing
    assert [(s["id"], s["briefing_id"]) for s in db._q("SELECT id, briefing_id FROM stories ORDER BY id")] == [
        (1, 5), (2, 5), (3, 12), (4, 12), (5, 12),
    ]
    assert [s["headline"] for s in db.stories(12)] == ["Headline 3", "Headline 4", "Headline 5"]
    assert db._q("PRAGMA foreign_key_check") == []
    assert db._q("PRAGMA foreign_keys")[0][0] == 1  # enforcement is back on after the rebuild
    # a comparison now coexists with the normal briefing of the same day and category
    cid = db.start_briefing(DAY, "News", "other", "compare")
    assert cid not in rows and db.briefing(DAY, "News")["id"] == 5
    assert db.briefing(DAY, "News", "compare")["model"] == "other"
    db.add_story(cid, 1, "Compared", "", [], [])
    assert len(db.stories(5)) == 2
    # cascade still works on the new table
    db._x("DELETE FROM briefings WHERE id=?", (12,))
    assert db._q("SELECT COUNT(*) FROM stories WHERE briefing_id=12")[0][0] == 0
    db.close()


def test_migration_is_idempotent(tmp_path):
    path = tmp_path / "old.db"
    old_database(path)
    Database(path).close()
    db = Database(path)
    before = (db._q("SELECT * FROM briefings ORDER BY id"), db._q("SELECT * FROM stories ORDER BY id"))
    db.close()
    db = Database(path)
    assert [tuple(r) for r in db._q("SELECT * FROM briefings ORDER BY id")] == [tuple(r) for r in before[0]]
    assert [tuple(r) for r in db._q("SELECT * FROM stories ORDER BY id")] == [tuple(r) for r in before[1]]
    assert db._q("SELECT name FROM sqlite_master WHERE name='briefings_new'") == []
    db.close()


def test_fresh_database_has_the_new_schema(tmp_path):
    db = Database(tmp_path / "new.db")
    assert "variant" in {r["name"] for r in db._q("PRAGMA table_info(briefings)")}
    normal, compare = db.start_briefing(DAY, "News", "m"), db.start_briefing(DAY, "News", "n", "compare")
    assert normal != compare
    assert db.start_briefing(DAY, "News", "m") == normal  # a re-run replaces the normal briefing
    db.add_story(compare, 1, "x", "", [], [])
    assert db.start_briefing(DAY, "News", "o", "compare") == compare  # and a new comparison replaces the old one
    assert db.stories(compare) == [] and db.briefing(DAY, "News", "compare")["model"] == "o"
    db.close()


def test_comparisons_stay_out_of_day_listings(tmp_path):
    db = Database(tmp_path / "x.db")
    db.finish_briefing(db.start_briefing("2026-01-02", "News", "m"), "done")
    db.finish_briefing(db.start_briefing("2026-01-02", "News", "n", "compare"), "done")
    db.finish_briefing(db.start_briefing("2026-01-03", "Tech", "n", "compare"), "done")  # a comparison alone
    assert [b["variant"] for b in db.briefings_for("2026-01-02")] == [""]
    assert db.briefings_for("2026-01-03") == []
    assert db.days() == ["2026-01-02"]
    db.start_briefing("2026-01-04", "Tech", "n", "compare")
    assert db.any_running()  # every variant counts
    db.close()


def test_settings_roundtrip(tmp_path):
    db = Database(tmp_path / "x.db")
    assert db.get_setting("llm_model") == "" and db.get_setting("llm_model", "d") == "d"
    db.set_setting("llm_model", "a")
    db.set_setting("llm_model", "b")
    assert db.get_setting("llm_model") == "b"
    db.close()


# --- listing the models ------------------------------------------------------

def llm_listing(api, handler, embed="nomic-embed-text-v2-moe"):
    client = httpx.Client(transport=httpx.MockTransport(handler), headers={"Authorization": "Bearer k"})
    return LLM(api, "http://llm.test/", "m", embed, client=client)


def test_ollama_models_are_sorted_and_without_embedding_models():
    seen = []

    def handler(request):
        seen.append((request.url.path, request.headers.get("authorization")))
        names = ["zeta:latest", "Alpha:7b", "nomic-embed-text-v2-moe:latest", "bge-embed:1", "beta", "Alpha:7b"]
        return httpx.Response(200, json={"models": [{"name": n} for n in names]})

    assert llm_listing("ollama", handler).models() == ["Alpha:7b", "beta", "zeta:latest"]
    assert seen == [("/api/tags", "Bearer k")]


def test_openai_models_use_the_models_endpoint_with_the_key():
    seen = []

    def handler(request):
        seen.append((request.url.path, request.headers.get("authorization")))
        return httpx.Response(200, json={"data": [{"id": "gpt-b"}, {"id": "Gpt-a"}, {"id": "my-embedder"}, {"id": "emb"}]})

    assert llm_listing("openai", handler, embed="emb").models() == ["Gpt-a", "gpt-b"]
    assert seen == [("/models", "Bearer k")]


@pytest.mark.parametrize(
    "answer",
    [
        httpx.Response(500, text="boom"),
        httpx.Response(200, text="not json"),
        httpx.Response(200, json={"nothing": []}),
        httpx.Response(200, json={"models": [{"id": "wrong key"}]}),
        httpx.ConnectError("refused"),
    ],
)
def test_listing_errors_become_llm_errors(answer):
    def handler(request):
        if isinstance(answer, Exception):
            raise answer
        return answer

    with pytest.raises(LLMError):
        llm_listing("ollama", handler).models()


# --- which model writes the briefings -------------------------------------------

def test_build_uses_override_then_stored_choice_then_configured_model(tmp_path):
    settings = make_settings(tmp_path)
    db = Database(settings.db_path)
    assert build(settings, db).llm.model == "m"
    db.set_setting("llm_model", "stored")
    assert build(settings, db).llm.model == "stored"
    assert build(settings, db, "once").llm.model == "once"
    db.set_setting("llm_model", "")
    assert build(settings, db).llm.model == "m"
    db.close()


class Provider:
    """A scripted list of models that counts its calls."""

    def __init__(self, models=("Alpha", "beta", "m")):
        self.models = list(models)
        self.calls = 0
        self.fail = False

    def __call__(self):
        self.calls += 1
        if self.fail:
            raise LLMError("model list failed: refused")
        return list(self.models)


class Gate:
    """Lets a test hold a fake comparison run open."""

    def __init__(self):
        self.open = threading.Event()
        self.open.set()


class FakeBriefer:
    def __init__(self, db, model, log, gate):
        self.db, self.model, self.log, self.gate = db, model, log, gate

    def categories(self):
        return ["News"]

    def run(self, day, category, now=None, variant=""):
        self.log.append((self.model, variant, day, category))
        bid = self.db.start_briefing(day, category, self.model, variant)
        self.gate.open.wait(5)
        sentence = {"text": "Second opinion.", "sources": ["a1"], "flagged": variant == "compare"}
        self.db.add_story(bid, 1, f"Headline of {self.model}", "Because.", [sentence], ["a1"])
        self.db.update_briefing(bid, llm_calls=3, tokens_in=100, tokens_out=50, n_articles=1)
        self.db.finish_briefing(bid, "done")
        return "done"


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A logged-in client on a seeded database, with fake models and a fake briefer."""
    settings = make_settings(tmp_path)
    seed(settings)
    provider, log, gate = Provider(), [], Gate()
    real_build = web.build

    def fake_build(settings, db, model=None):
        briefer = real_build(settings, db, model)  # real model resolution, then a stand-in that never touches the network
        return FakeBriefer(db, briefer.llm.model, log, gate)

    monkeypatch.setattr(web, "build", fake_build)
    app = create_app(settings, models_provider=provider)
    with TestClient(app, follow_redirects=False) as c:
        login(c)
        yield c, provider, log, gate, settings


def post(c, path, **data):
    return c.post(path, data={"token": token_of(c)} | data)


def post_when_free(c, path, **data):
    """POST until the previous run has released its lock (it does so just after its last write)."""
    for _ in range(100):
        r = post(c, path, **data)
        if r.status_code != 409:
            return r
        time.sleep(0.05)
    raise AssertionError("the run never finished")


def wait_for(c, url, text, tries=100):
    for _ in range(tries):
        body = c.get(url).text
        if text in body:
            return body
        time.sleep(0.05)
    raise AssertionError(f"{text!r} never appeared on {url}")


# --- settings page -----------------------------------------------------------------

def test_settings_needs_login_and_csrf(tmp_path):
    settings = make_settings(tmp_path)
    seed(settings)
    with TestClient(create_app(settings, models_provider=Provider()), follow_redirects=False) as c:
        assert c.get("/settings").headers["location"] == "/login"
        assert c.post("/settings", data={"model": "beta", "token": "x"}).headers["location"] == "/login"
        login(c)
        assert c.post("/settings", data={"model": "beta"}).status_code == 403
        assert c.post("/settings", data={"model": "beta", "token": "wrong"}).status_code == 403
        assert c.get("/settings").status_code == 200


def test_settings_page_lists_the_models_and_the_source(env):
    c, provider, *_ = env
    body = c.get("/settings").text
    for name in ("Alpha", "beta", "m"):
        assert f'value="{name}"' in body
    assert 'value=""' in body and "Default model (m)" in body
    assert body.index('value="Alpha"') < body.index('value="beta"')
    assert "server&#39;s default model" in body and "next briefings" in body and "not rewritten" in body
    assert re.search(r'value="" checked', body)
    assert 'href="/settings"' in body  # the nav link
    assert "<script" not in body and "style=" not in body


def test_choice_is_stored_and_used_by_the_next_run(env):
    c, provider, log, gate, settings = env
    r = post(c, "/settings", model="beta")
    assert (r.status_code, r.headers["location"]) == (303, "/settings")
    body = c.get("/settings").text
    assert re.search(r'value="beta" checked', body) and "(chosen here)" in body
    post(c, "/run", day=DAY, category="News")
    for _ in range(100):
        if log:
            break
        time.sleep(0.05)
    assert log[0][0] == "beta"  # the scheduled/refresh path resolves the stored choice
    # and back to the configured default with the empty value
    assert post(c, "/settings", model="").status_code == 303
    body = c.get("/settings").text
    assert "server&#39;s default model" in body and "(chosen here)" not in body


def test_unknown_model_is_refused_and_nothing_changes(env):
    c, *_ = env
    assert post(c, "/settings", model="beta").status_code == 303
    assert post(c, "/settings", model="ghost").status_code == 400
    assert post(c, "/settings", model="BETA").status_code == 400
    assert re.search(r'value="beta" checked', c.get("/settings").text)


def test_save_redirects_only_to_a_local_page(env):
    c, *_ = env
    assert post(c, "/settings", model="beta", back="/d/2026-01-01/News/compare").headers["location"] == "/d/2026-01-01/News/compare"
    assert post(c, "/settings", model="beta", back="//evil.example").headers["location"] == "/settings"


def test_model_list_failure_shows_a_notice_and_no_form(env):
    c, provider, *_ = env
    provider.fail = True
    body = c.get("/settings", params={}).text
    assert "could not be read" in body and "refused" in body
    assert 'name="model"' not in body and 'action="/settings"' not in body
    assert post(c, "/settings", model="beta").status_code == 503
    assert post(c, "/settings", model="").status_code == 303  # going back to the default needs no list


def test_the_list_is_cached_for_a_minute(env, monkeypatch):
    c, provider, *_ = env
    clock = [1000.0]
    monkeypatch.setattr(web, "now", lambda: clock[0])
    c.get("/settings")
    c.get("/settings")
    assert provider.calls == 1
    clock[0] += 59
    c.get("/settings")
    assert provider.calls == 1
    clock[0] += 2
    provider.models.append("gamma")
    assert 'value="gamma"' in c.get("/settings").text and provider.calls == 2
    post(c, "/settings", model="gamma")  # a save asks again: only a freshly listed name is accepted
    assert provider.calls == 3


# --- compare action on the briefing page ------------------------------------------

def test_briefing_page_offers_the_other_models(env):
    c, provider, *_ = env
    body = c.get("/d/2026-01-01/News").text
    assert "Compare with another model" in body and 'action="/compare"' in body and '<details class="pop left">' in body
    assert '<option value="Alpha">' in body and '<option value="beta">' in body
    assert '<option value="m">' not in body  # the model that wrote the briefing is not offered
    assert "second version of this briefing" in body and "a few minutes" in body
    assert "See the comparison" not in body
    assert "<script" not in body and "style=" not in body


def test_no_compare_action_without_another_model_or_a_list(env):
    c, provider, *_ = env
    provider.models = ["m"]
    c.get("/settings")  # fills the cache with the single model
    assert 'action="/compare"' not in c.get("/d/2026-01-01/News").text


def test_no_compare_action_when_the_list_is_unavailable(tmp_path):
    settings = make_settings(tmp_path)
    seed(settings)
    provider = Provider()
    provider.fail = True
    with TestClient(create_app(settings, models_provider=provider), follow_redirects=False) as c:
        login(c)
        body = c.get("/d/2026-01-01/News").text
        assert 'action="/compare"' not in body and "Compare with another model" not in body


def test_no_compare_action_while_the_briefing_is_not_done(env):
    c, *_ = env
    db = Database(env[4].db_path)
    db.start_briefing(DAY, "Run", "m")
    db.close()
    assert 'action="/compare"' not in c.get("/d/2026-01-01/Run").text


# --- POST /compare ------------------------------------------------------------------

def test_compare_needs_login_and_csrf(tmp_path):
    settings = make_settings(tmp_path)
    seed(settings)
    with TestClient(create_app(settings, models_provider=Provider()), follow_redirects=False) as c:
        form = {"day": DAY, "category": "News", "model": "beta"}
        assert c.post("/compare", data=form | {"token": "x"}).headers["location"] == "/login"
        assert c.get("/d/2026-01-01/News/compare").headers["location"] == "/login"
        login(c)
        assert c.post("/compare", data=form).status_code == 403
        assert c.post("/compare", data=form | {"token": "wrong"}).status_code == 403
        assert Database(settings.db_path).briefing(DAY, "News", "compare") is None


def test_compare_refuses_unknown_same_or_missing(env):
    c, provider, log, gate, settings = env
    good = {"day": DAY, "category": "News"}
    assert post(c, "/compare", **good, model="ghost").status_code == 400
    assert post(c, "/compare", **good, model="").status_code == 400
    assert post(c, "/compare", **good, model="m").status_code == 400  # the model that wrote the briefing
    assert post(c, "/compare", day=DAY, category="Nope", model="beta").status_code == 404
    assert post(c, "/compare", day="2030-01-01", category="News", model="beta").status_code == 404
    assert post(c, "/compare", day="nope", category="News", model="beta").status_code == 404
    db = Database(settings.db_path)
    db.start_briefing(DAY, "Run", "m")  # running, not done
    db.close()
    assert post(c, "/compare", day=DAY, category="Run", model="beta").status_code == 409
    provider.fail = True
    assert post(c, "/compare", **good, model="beta").status_code == 503
    assert log == []


def test_compare_starts_a_run_with_that_model_and_variant(env):
    c, provider, log, gate, settings = env
    db = Database(settings.db_path)
    normal = db.briefing(DAY, "News")
    normal_stories = [tuple(s) for s in db.stories(normal["id"])]
    db.close()
    r = post(c, "/compare", day=DAY, category="News", model="beta")
    assert (r.status_code, r.headers["location"]) == (303, "/d/2026-01-01/News/compare")
    wait_for(c, r.headers["location"], "Headline of beta")
    assert log == [("beta", "compare", DAY, "News")]
    db = Database(settings.db_path)
    assert (db.briefing(DAY, "News", "compare")["model"], db.briefing(DAY, "News")["model"]) == ("beta", "m")
    assert [tuple(s) for s in db.stories(normal["id"])] == normal_stories  # the normal briefing is untouched
    assert tuple(db.briefing(DAY, "News")) == tuple(normal)
    db.close()
    # the briefing page now links to the comparison; the day page still shows one card
    assert "See the comparison" in c.get("/d/2026-01-01/News").text
    assert c.get("/d/2026-01-01").text.count('class="card ') == 1


def test_only_one_run_at_a_time(env):
    c, provider, log, gate, settings = env
    gate.open.clear()
    try:
        assert post(c, "/compare", day=DAY, category="News", model="beta").status_code == 303
        assert post(c, "/compare", day=DAY, category="News", model="Alpha").status_code == 409
        assert "Running" in c.get("/d/2026-01-01/News").text  # the nav shows the busy pill
    finally:
        gate.open.set()
    wait_for(c, "/d/2026-01-01/News/compare", "Headline of beta")


def test_a_new_comparison_replaces_the_previous_one(env):
    c, provider, log, gate, settings = env
    post(c, "/compare", day=DAY, category="News", model="beta")
    wait_for(c, "/d/2026-01-01/News/compare", "Headline of beta")
    post_when_free(c, "/compare", day=DAY, category="News", model="Alpha")
    body = wait_for(c, "/d/2026-01-01/News/compare", "Headline of Alpha")
    assert "Headline of beta" not in body


def test_a_failing_run_ends_on_the_page_as_failed(env, monkeypatch):
    c, provider, log, gate, settings = env

    def broken(settings, db, model=None):
        raise RuntimeError("cannot build")

    monkeypatch.setattr(web, "build", broken)
    post(c, "/compare", day=DAY, category="News", model="beta")
    body = wait_for(c, "/d/2026-01-01/News/compare", "cannot build")
    assert "Failed" in body and 'http-equiv="refresh"' not in body


# --- comparison page ------------------------------------------------------------------

def test_no_comparison_is_a_404(env):
    c, *_ = env
    assert c.get("/d/2026-01-01/News/compare").status_code == 404
    assert c.get("/d/2026-01-01/Nope/compare").status_code == 404
    assert c.get("/d/nope/News/compare").status_code == 404


def test_comparison_page_shows_both_models_side_by_side(env):
    c, provider, log, gate, settings = env
    post(c, "/compare", day=DAY, category="News", model="beta")
    body = wait_for(c, "/d/2026-01-01/News/compare", "Use this model")  # done: the story shows a moment earlier
    assert 'http-equiv="refresh"' not in body
    assert ">m</h2>" in body and ">beta</h2>" in body
    assert body.index(">m</h2>") < body.index(">beta</h2>")
    assert "Headline of beta" in body and "A sentence." in body and "Second opinion." in body
    assert "1 story" in body and "3 model calls" in body and "150 tokens" in body
    assert "1 flagged sentences" in body and "0 flagged sentences" in body
    assert "each model chooses its own stories" in body
    assert 'href="/d/2026-01-01/News"' in body  # back to the briefing
    assert "<script" not in body and "style=" not in body
    assert 'action="/verify"' not in body and 'action="/research"' not in body
    ids = re.findall(r'id="([^"]+)"', body)
    assert len(ids) == len(set(ids))  # two columns, no duplicated anchors
    assert body.count("Use this model for the next briefings") == 1  # only under the comparison
    assert body.index("Use this model") > body.index(">beta</h2>")


def test_use_this_model_button_stores_it_and_comes_back(env):
    c, *_ = env
    post(c, "/compare", day=DAY, category="News", model="beta")
    url = "/d/2026-01-01/News/compare"
    body = wait_for(c, url, "Use this model")
    form = re.search(r'<form class="use".*?</form>', body, re.S).group(0)
    assert 'action="/settings"' in form and 'name="model" value="beta"' in form
    back = re.search(r'name="back" value="([^"]+)"', form).group(1)
    r = post(c, "/settings", model="beta", back=back)
    assert r.headers["location"] == url
    assert "Use this model" not in c.get(url).text  # already the chosen model


def test_running_comparison_refreshes_and_failed_shows_the_error(env):
    c, provider, log, gate, settings = env
    gate.open.clear()
    try:
        post(c, "/compare", day=DAY, category="News", model="beta")
        body = c.get("/d/2026-01-01/News/compare").text
        assert 'http-equiv="refresh"' in body and "Comparison in progress" in body
        assert "Use this model" not in body and "Headline" in body  # the normal column is already there
    finally:
        gate.open.set()
    wait_for(c, "/d/2026-01-01/News/compare", "Use this model")  # done
    db = Database(settings.db_path)
    db.finish_briefing(db.briefing(DAY, "News", "compare")["id"], "failed", "ReadTimeout: model too slow")
    db.close()
    body = c.get("/d/2026-01-01/News/compare").text
    assert "model too slow" in body and "Failed" in body and 'http-equiv="refresh"' not in body
    assert "Use this model" not in body


# --- the pipeline and the CLI -----------------------------------------------------------

class NoFetch:
    def stream(self, *a, **kw):
        raise AssertionError("a comparison must not fetch from FreshRSS")


class OneStoryLLM:
    model = "fake"
    calls = tokens_in = tokens_out = 0

    def chat_json(self, system, user, model):
        return StoryDraft(headline="Fake headline", sentences=[Sentence(text="Fact.", sources=["S1"])])

    def embed(self, texts):
        raise AssertionError("stored embeddings must be reused")


def test_briefer_comparison_reuses_the_stored_articles_and_leaves_the_normal_briefing_alone(tmp_path):
    from panovist.freshrss import Article

    settings = Settings(_env_file=None, data_dir=tmp_path)
    db = Database(settings.db_path)
    db.upsert_article(Article("a1", "News", "f1", "Feed", "Title", "http://n.test/1", 0, 0, "Body of the article."), DAY)
    db.set_embedding("a1", np.array([1.0, 0.0], dtype=np.float32))
    normal = db.start_briefing(DAY, "News", "m")
    db.add_story(normal, 1, "Kept", "", [], ["a1"])
    db.finish_briefing(normal, "done")
    briefer = Briefer(settings, db, NoFetch(), OneStoryLLM())
    assert briefer.run(DAY, "News", variant="compare") == "done"
    compare = db.briefing(DAY, "News", "compare")
    assert (compare["status"], compare["model"], compare["n_articles"]) == ("done", "fake", 1)
    assert [s["headline"] for s in db.stories(compare["id"])] == ["Fake headline"]
    assert db.briefing(DAY, "News")["id"] == normal and [s["headline"] for s in db.stories(normal)] == ["Kept"]
    db.close()


def test_cli_model_flag_is_one_shot(tmp_path, monkeypatch):
    for k, v in {
        "PANOVIST_DATA_DIR": str(tmp_path),
        "PANOVIST_FRESHRSS_URL": "http://rss.test",
        "PANOVIST_FRESHRSS_USER": "u",
        "PANOVIST_FRESHRSS_API_PASSWORD": "x",
        "PANOVIST_LLM_MODEL": "m",
    }.items():
        monkeypatch.setenv(k, v)
    monkeypatch.chdir(tmp_path)
    log = []

    def fake_build(settings, db, model=None):
        log.append(model)
        return FakeBriefer(db, model or "stored-or-default", [], Gate())

    monkeypatch.setattr(cli, "build", fake_build)
    day = ["--day", DAY, "--category", "News"]
    assert cli.main(["run", "--model", "once", *day]) == 0
    assert cli.main(["run", *day]) == 0
    assert log == ["once", None]  # no flag: build() resolves the stored choice itself
    db = Database(tmp_path / "panovist.db")
    assert db.get_setting("llm_model") == ""  # the flag never changes the stored choice
    db.close()


def test_human_duration():
    assert [human_duration(s) for s in (0, 45, 90, 3720)] == ["0 s", "45 s", "1 min 30 s", "1 h 02 min"]


def test_french_ui_wording(tmp_path):
    settings = make_settings(tmp_path).model_copy(update={"language": "fr"})
    seed(settings)
    with TestClient(create_app(settings, models_provider=Provider()), follow_redirects=False) as c:
        login(c)
        body = c.get("/settings").text
        assert "Réglages" in body and "ne sont pas réécrits" in body
        assert "Comparer avec un autre modèle" in c.get("/d/2026-01-01/News").text


# --- the chosen model has been removed from the server ---------------------------

def test_build_falls_back_to_the_default_when_the_chosen_model_is_gone(tmp_path, monkeypatch, caplog):
    settings = make_settings(tmp_path)
    db = Database(settings.db_path)
    db.set_setting("llm_model", "stored")
    asked = []

    def offered(names):
        def models(self):
            asked.append(self.model)
            if names is None:
                raise LLMError("model list failed: refused")
            return list(names)
        return models

    monkeypatch.setattr(LLM, "models", offered(["m", "other"]))
    with caplog.at_level("WARNING", logger="panovist"):
        assert build(settings, db).llm.model == "m"  # gone: the default writes
    assert "stored" in caplog.text and db.get_setting("llm_model") == "stored"  # said, and the choice is kept
    monkeypatch.setattr(LLM, "models", offered(["m", "stored"]))
    assert build(settings, db).llm.model == "stored"  # back: used again
    monkeypatch.setattr(LLM, "models", offered(None))
    assert build(settings, db).llm.model == "stored"  # list unreadable: no proof it is gone
    monkeypatch.setattr(LLM, "models", offered([]))
    asked.clear()
    assert build(settings, db, "once").llm.model == "once"  # an explicit model is never second-guessed
    db.set_setting("llm_model", "")
    assert build(settings, db).llm.model == "m"
    db.set_setting("llm_model", "m")
    assert build(settings, db).llm.model == "m"
    assert asked == []  # and the list is only read when a choice differs from the default
    db.close()


def test_settings_page_says_when_the_chosen_model_is_gone(env):
    c, provider, *_ = env
    assert "no longer offered" not in c.get("/settings").text
    body = c.get("/settings").text
    token = re.search(r'name="token" value="([^"]+)"', body).group(1)
    assert c.post("/settings", data={"model": "beta", "token": token}).status_code in (302, 303)
    assert "no longer offered" not in c.get("/settings").text
    provider.models.remove("beta")
    from panovist import web

    saved = web.MODELS_TTL
    web.MODELS_TTL = 0
    try:
        body = c.get("/settings").text
    finally:
        web.MODELS_TTL = saved
    assert "The chosen model, beta, is no longer offered" in body
    assert "<strong>m</strong>" in body and "server&#39;s default model" in body
    assert "checked" not in body  # neither the default nor a listed model is marked as the choice
