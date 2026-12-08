import re
import time

import pytest
from fastapi.testclient import TestClient

from panovist.config import Settings
from panovist.db import Database
from panovist.freshrss import Article
from panovist.verify import Claim, Judgement, Verifier
from panovist.web import create_app
from test_verify import ARTICLE, QUOTE, WIRE, FakeFetcher, FakeLLM, hit, searx_for


@pytest.fixture
def client(tmp_path):
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path,
        password="test-password",
        scheduler=False,
        freshrss_url="http://127.0.0.1:9",  # nothing listens: a run fails fast and touches no real service
        freshrss_user="u",
        freshrss_api_password="x",
        llm_model="m",
    )
    with TestClient(create_app(settings), follow_redirects=False) as c:
        yield c


def login(client) -> None:
    assert client.post("/login", data={"password": "test-password"}).status_code == 303


def test_pages_require_login(client):
    for path in ("/", "/d/2026-01-01", "/d/2026-01-01/Techno"):
        r = client.get(path)
        assert (r.status_code, r.headers["location"]) == (303, "/login")
    assert client.post("/run").status_code == 303
    assert client.get("/health").status_code == 200


def test_wrong_password_is_refused_then_rate_limited(client):
    for _ in range(5):
        r = client.post("/login", data={"password": "nope"})
        assert r.status_code == 200 and "incorrect" in r.text
    assert "Trop d" in client.post("/login", data={"password": "test-password"}).text


def test_post_needs_the_csrf_token(client):
    login(client)
    assert client.post("/run").status_code == 403  # session without token: empty must not match empty
    page = client.get("/d/2026-01-01")
    assert page.status_code == 200
    assert client.post("/run", data={"token": "wrong"}).status_code == 403
    token = re.search(r'name="token" value="([^"]+)"', page.text).group(1)
    assert client.post("/run", data={"token": token, "day": "2026-01-01"}).status_code == 303


def test_unknown_day_or_briefing_is_404(client):
    login(client)
    assert client.get("/d/not-a-day").status_code == 404
    assert client.get("/d/2026-01-01/Nope").status_code == 404
    assert "Content-Security-Policy" in client.get("/d/2026-01-01").headers


def test_logout_invalidates_copied_session_cookies(client):
    login(client)
    stolen = client.cookies.get("session")
    token = re.search(r'name="token" value="([^"]+)"', client.get("/d/2026-01-01").text).group(1)
    assert client.post("/logout", data={"token": token}).status_code == 303
    client.cookies.set("session", stolen)
    assert client.get("/").headers["location"] == "/login"
    client.cookies.clear()
    login(client)
    assert client.get("/d/2026-01-01").status_code == 200


# --- verification ------------------------------------------------------------

def make_settings(tmp_path, **kw) -> Settings:
    return Settings(
        _env_file=None, data_dir=tmp_path, password="test-password", scheduler=False, llm_model="m", language="en", **kw
    )


def seed(settings: Settings) -> None:
    db = Database(settings.db_path)
    db.upsert_article(Article("a1", "News", "f1", "Feed", "Budget <b>voted</b>", "http://news.test/b", 0, 0, ARTICLE), "2026-01-01")
    bid = db.start_briefing("2026-01-01", "News", "m")
    db.add_story(bid, 1, "Headline", "", [{"text": "A sentence.", "sources": ["a1"], "flagged": False}], ["a1"])
    db.finish_briefing(bid, "done")
    db.close()


@pytest.fixture
def vclient(tmp_path):
    settings = make_settings(tmp_path, searxng_url="http://searx.test")
    seed(settings)
    claim = Claim(text="The council approved <i>48</i> million.", quote=QUOTE, query="council budget")
    answer = [Judgement(n=1, stance="supports", quote="approved the budget of 48 million francs")]

    def factory(db: Database) -> Verifier:
        searx = searx_for({"council budget": {"results": [hit("http://a.test/1", "Wire <u>copy</u>", WIRE)]}})
        return Verifier(settings, db, FakeLLM([claim], [answer]), searx, FakeFetcher())

    with TestClient(create_app(settings, verifier_factory=factory), follow_redirects=False) as c:
        yield c


def token_of(client) -> str:
    return re.search(r'name="token" value="([^"]+)"', client.get("/d/2026-01-01").text).group(1)


def test_verify_needs_login_and_csrf(vclient):
    assert vclient.post("/verify", data={"article": "a1"}).headers["location"] == "/login"
    assert vclient.get("/v/1").headers["location"] == "/login"
    login(vclient)
    assert vclient.post("/verify", data={"article": "a1"}).status_code == 403
    assert vclient.post("/verify", data={"article": "a1", "token": "wrong"}).status_code == 403
    assert vclient.post("/verify", data={"article": "nope", "token": token_of(vclient)}).status_code == 404


def test_verify_runs_and_the_page_shows_the_evidence(vclient):
    login(vclient)
    r = vclient.post("/verify", data={"article": "a1", "token": token_of(vclient)})
    assert r.status_code == 303
    url = r.headers["location"]
    assert re.fullmatch(r"/v/\d+", url)
    for _ in range(100):
        body = vclient.get(url).text
        if 'http-equiv="refresh"' not in body:
            break
        time.sleep(0.05)
    assert 'http-equiv="refresh"' not in body and "<script" not in body
    assert "Single source" in body and "does not establish what is true" in body
    assert "&lt;i&gt;48&lt;/i&gt;" in body and "<i>48</i>" not in body  # model and web text are escaped
    assert "Wire &lt;u&gt;copy&lt;/u&gt;" in body and "a.test" in body and "search snippet only" in body
    assert QUOTE in body
    assert vclient.get("/v/9999").status_code == 404
    assert vclient.get("/d/2026-01-01/News").text.count(f'href="{url}"') == 1  # the latest verification is linked


def test_verify_button_when_enabled(vclient):
    login(vclient)
    assert 'action="/verify"' in vclient.get("/d/2026-01-01/News").text


def test_verify_is_hidden_without_searxng(tmp_path):
    settings = make_settings(tmp_path)
    seed(settings)
    with TestClient(create_app(settings), follow_redirects=False) as c:
        login(c)
        assert 'action="/verify"' not in c.get("/d/2026-01-01/News").text
        assert c.post("/verify", data={"article": "a1", "token": token_of(c)}).status_code == 404
        assert c.get("/v/1").status_code == 404


def test_failed_verification_page_shows_the_error(tmp_path):
    settings = make_settings(tmp_path, searxng_url="http://searx.test")
    seed(settings)
    db = Database(settings.db_path)
    vid = db.start_verification("a1")
    db.finish_verification(vid, "failed", "Every search failed; check the SearXNG instance.")
    db.close()
    with TestClient(create_app(settings), follow_redirects=False) as c:
        login(c)
        assert "Every search failed" in c.get(f"/v/{vid}").text
