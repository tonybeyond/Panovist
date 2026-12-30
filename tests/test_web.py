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
    # retention off: the seeded days are old, and their articles must stay
    defaults = {"password": "test-password", "scheduler": False, "llm_model": "m", "language": "en", "retention_days": 0,
                "gdelt": False}
    return Settings(_env_file=None, data_dir=tmp_path, **(defaults | kw))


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


# --- the scheduler's slots --------------------------------------------------------

def test_run_due_serves_each_slot_once():
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from panovist.web import run_due

    tz = ZoneInfo("Europe/Zurich")
    at = lambda h, m=0: datetime(2026, 12, 9, h, m, tzinfo=tz)  # noqa: E731
    ts = lambda h, m=0: int(at(h, m).timestamp())  # noqa: E731
    assert not run_due(at(5, 59), [6, 18], None)  # before the first slot
    assert run_due(at(6, 0), [6, 18], None) and run_due(at(23, 0), [6, 18], None)
    assert not run_due(at(6, 5), [6, 18], ts(6, 1))  # the morning run has been made
    assert not run_due(at(17, 59), [6, 18], ts(6, 1))
    assert run_due(at(18, 0), [6, 18], ts(6, 1))  # the evening slot
    assert run_due(at(18, 0), [6, 18], ts(17, 30))  # a refresh by hand before the slot does not replace it
    assert not run_due(at(18, 30), [6, 18], ts(18, 1)) and not run_due(at(23, 59), [6, 18], ts(19, 0))
    assert not run_due(at(12, 0), [6], ts(6, 1)) and run_due(at(12, 0), [6], None)  # one slot: as before
    assert not run_due(at(3, 0), [6], ts(1, 0))


def test_schedule_hours_setting():
    S = lambda v: Settings(_env_file=None, schedule_hour=v).schedule_hours  # noqa: E731
    assert Settings(_env_file=None).schedule_hours == [6]
    assert S(7) == [7] and S("18, 6,6") == [6, 18] and S("0;23") == [0, 23]
    for bad in ("", "24", "-1", "six", "6,25"):
        with pytest.raises(ValueError):
            Settings(_env_file=None, schedule_hour=bad)


def test_the_day_page_names_every_slot(tmp_path):
    settings = make_settings(tmp_path, schedule_hour="6,18")
    seed(settings)
    with TestClient(create_app(settings), follow_redirects=False) as c:
        login(c)
        body = c.get("/", follow_redirects=True).text
    assert "6:00 and 18:00" in body or "6 h et 18 h" in body
    assert "{hours}" not in body and "{hour}" not in body


def test_counted_agrees_in_number():
    from panovist.web import TEXT, counted

    fr, en = TEXT["fr"], TEXT["en"]
    assert counted(1, "stories", fr, "fr") == "1 sujet"
    assert counted(0, "articles", fr, "fr") == "0 article"
    assert counted(2, "read_articles", fr, "fr") == "2 articles lus"
    assert counted(1, "read_articles", fr, "fr") == "1 article lu"
    assert counted(1, "categories", en, "en") == "1 category"
    assert counted(0, "stories", en, "en") == "0 stories"
    assert counted(3, "groups", en, "en") == "3 groups"


def test_tally_counts_statuses():
    from panovist.web import tally

    assert tally(["done", "empty", "done", "failed"]) == "2 done, 1 empty, 1 failed"
    assert tally([]) == "nothing"


def test_check_renders_the_pages_without_the_password(tmp_path, capsys):
    from panovist import cli

    settings = make_settings(tmp_path)
    seed(settings)
    assert settings.auth == "password"
    assert cli.check(settings) == 0
    out = capsys.readouterr().out
    assert "ok   200 /health" in out and "ok   200 /\n" in out and "FAIL" not in out
    assert re.search(r"ok   200 /d/\d{4}-\d\d-\d\d/", out)  # the briefing linked from the day page was rendered too
    assert "schedule: 6 h" in out


def test_check_fails_when_a_page_breaks(tmp_path, capsys, monkeypatch):
    from panovist import cli, web

    settings = make_settings(tmp_path)
    seed(settings)
    monkeypatch.setattr(web, "counted", lambda *a, **k: 1 / 0)
    assert cli.check(settings) == 1
    assert "FAIL 500 /" in capsys.readouterr().out


def test_footer_and_health_name_the_commit(tmp_path):
    settings = make_settings(tmp_path, commit="37904b1", auth="none")
    seed(settings)
    c = TestClient(create_app(settings))
    assert "Panovist 0.1.0 (37904b1)</footer>" in c.get("/d/2026-01-01").text
    assert c.get("/health").json()["commit"] == "37904b1"


@pytest.mark.parametrize("commit", ["", "<b>x</b>", "not-a-sha", "abc"])
def test_a_missing_or_odd_commit_is_left_out(tmp_path, commit):
    settings = make_settings(tmp_path, commit=commit, auth="none")
    seed(settings)
    c = TestClient(create_app(settings))
    assert "Panovist 0.1.0</footer>" in c.get("/d/2026-01-01").text
    assert c.get("/health").json()["commit"] == ""


def test_last_slot_and_schedule_state():
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from panovist.web import last_slot, schedule_state

    tz = ZoneInfo("Europe/Zurich")
    at = lambda d, h, m=0: datetime(2026, 12, d, h, m, tzinfo=tz)  # noqa: E731
    assert last_slot(at(9, 5, 59), [6, 18]) == at(8, 18)  # before the first slot: yesterday's last one
    assert last_slot(at(9, 6), [6, 18]) == at(9, 6)
    assert last_slot(at(9, 17, 59), [6, 18]) == at(9, 6)
    assert last_slot(at(9, 23, 30), [6, 18]) == at(9, 18)
    assert last_slot(at(1, 3), [6]) == datetime(2026, 11, 30, 6, tzinfo=tz)

    slot = at(9, 18)
    ts = lambda d, h, m=0: int(at(d, h, m).timestamp())  # noqa: E731
    assert schedule_state(at(9, 18, 20), slot, ts(9, 6), 0) == "ok"  # still awaited at the limit
    assert schedule_state(at(9, 18, 21), slot, ts(9, 6), 0) == "late"
    assert schedule_state(at(9, 18, 21), slot, None, 0) == "late"
    assert schedule_state(at(9, 18, 1), slot, ts(9, 6), 3) == "ok"  # the morning's failures are about to be rewritten
    assert schedule_state(at(9, 18, 21), slot, ts(9, 17, 59), 0) == "late"  # a refresh before the slot does not serve it
    assert schedule_state(at(9, 18, 30), slot, ts(9, 18), 0) == "ok"
    assert schedule_state(at(9, 18, 30), slot, ts(9, 18, 1), 1) == "failed"


def test_briefings_probe(tmp_path):
    settings = make_settings(tmp_path)  # scheduler off, as in every test
    assert TestClient(create_app(settings)).get("/health/briefings").json() == {"status": "off"}

    on = make_settings(tmp_path / "on", schedule_hour="0")
    on = on.model_copy(update={"scheduler": True})
    (tmp_path / "on").mkdir(exist_ok=True)
    c = TestClient(create_app(on))  # not entered: the scheduler task does not start
    r = c.get("/health/briefings")  # no login needed; nothing has ever run
    body = r.json()
    assert body["last_started"] is None and body["briefings"] == 0 and body["failed"] == 0
    assert (r.status_code, body["status"]) in ((503, "late"), (200, "ok"))  # ok only in the 20 minutes after midnight

    db = Database(on.db_path)
    from datetime import datetime
    from zoneinfo import ZoneInfo

    day = datetime.now(ZoneInfo(on.timezone)).date().isoformat()
    bid = db.start_briefing(day, "News", "m")
    db.finish_briefing(bid, "done")
    r = c.get("/health/briefings")
    assert r.status_code == 200 and r.json()["status"] == "ok" and r.json()["briefings"] == 1
    bid = db.start_briefing(day, "Tech", "m")
    db.finish_briefing(bid, "failed", "boom")
    r = c.get("/health/briefings")
    assert r.status_code == 503 and r.json()["status"] == "failed" and r.json()["failed"] == 1
    assert "boom" not in r.text and "Tech" not in r.text  # no detail without a login
    db.close()
