import re
import time

import pytest
from fastapi.testclient import TestClient

import panovist.web as web
from panovist.config import Settings
from panovist.db import Database
from panovist.deepresearch import DeepResearchError, Progress, Report
from panovist.web import create_app
from test_web import login, make_settings, seed, token_of
from test_verify import QUOTE


class FakeResearch:
    """Scripted stand-in for DeepResearch that counts its calls."""

    def __init__(self, progress=(), report=None, start_error=None):
        self.progress_script = list(progress)
        self.report_value = report
        self.start_error = start_error
        self.started: list[str] = []
        self.progress_calls = self.report_calls = 0

    def start(self, query):
        if self.start_error:
            raise self.start_error
        self.started.append(query)
        return "remote-1"

    def progress(self, rid):
        self.progress_calls += 1
        step = self.progress_script[min(self.progress_calls, len(self.progress_script)) - 1]
        if isinstance(step, Exception):
            raise step
        return step

    def report(self, rid):
        self.report_calls += 1
        return self.report_value


RUNNING = Progress("running", 42, "")
DONE = Progress("done", 100, "")
BODY = "# Title\n\nSome **bold** text <script>alert(1)</script>.\n\n| a | b |\n|---|---|\n| 1 | 2 |\n"
REPORT = Report(BODY, (("http://src.test/a", "Source <b>A</b>"), ("http://src.test/b", ""), ("javascript:x", "Bad")))


class Clock:
    def __init__(self):
        self.t = time.time()  # the stored creation time comes from the real clock

    def __call__(self):
        return self.t


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(web, "now", c)
    return c


def build(tmp_path, fake, **kw):
    settings = make_settings(tmp_path, ldr_url="http://ldr.test", ldr_user="u", ldr_password="p", **kw)
    seed(settings)
    return settings, TestClient(create_app(settings, research_client=fake), follow_redirects=False)


def launch(c, query="What is X?", back="", **extra):
    return c.post("/research", data={"token": token_of(c), "query": query, "back": back} | extra)


def test_disabled_without_configuration(tmp_path):
    settings = make_settings(tmp_path, ldr_url="http://ldr.test", ldr_user="u")  # no password
    assert not settings.research_enabled
    seed(settings)
    with TestClient(create_app(settings), follow_redirects=False) as c:
        login(c)
        assert 'action="/research"' not in c.get("/d/2026-01-01/News").text
        assert launch(c).status_code == 404
        assert c.get("/r/1").status_code == 404


def test_password_file_enables_the_feature(tmp_path):
    secret = tmp_path / "pw"
    secret.write_text("p\n")
    s = Settings(_env_file=None, ldr_url="http://ldr.test", ldr_user="u", ldr_password_file=secret)
    assert s.research_enabled and s.research_password == "p"


def test_research_needs_login_and_csrf(tmp_path):
    fake = FakeResearch([RUNNING])
    _, c = build(tmp_path, fake)
    with c:
        assert c.post("/research", data={"query": "q"}).headers["location"] == "/login"
        assert c.get("/r/1").headers["location"] == "/login"
        login(c)
        assert c.post("/research", data={"query": "q"}).status_code == 403
        assert c.post("/research", data={"query": "q", "token": "wrong"}).status_code == 403
        assert fake.started == []


def test_empty_and_long_queries_are_refused(tmp_path):
    fake = FakeResearch([RUNNING])
    _, c = build(tmp_path, fake)
    with c:
        login(c)
        assert launch(c, "  \n ").status_code == 400
        assert launch(c, "x" * 501).status_code == 400
        assert launch(c, "x " * 250).status_code == 303  # 499 characters once collapsed
        assert launch(c, "a  b\n c").status_code == 303
        assert fake.started[-1] == "a b c"


@pytest.mark.parametrize("back", ["//evil.example", "https://evil.example", "/\\evil", "evil", "/" + "a" * 200])
def test_unsafe_back_is_dropped(tmp_path, back):
    _, c = build(tmp_path, FakeResearch([RUNNING]))
    with c:
        login(c)
        url = launch(c, back=back).headers["location"]
        assert 'class="back"' not in c.get(url).text


def test_safe_back_is_kept(tmp_path):
    _, c = build(tmp_path, FakeResearch([RUNNING]))
    with c:
        login(c)
        url = launch(c, back="/d/2026-01-01/News#story-1").headers["location"]
        assert 'class="back" href="/d/2026-01-01/News#story-1"' in c.get(url).text


def test_start_error_shows_a_failed_page(tmp_path):
    fake = FakeResearch(start_error=DeepResearchError("service refused <login>"))
    _, c = build(tmp_path, fake)
    with c:
        login(c)
        r = launch(c)
        assert r.status_code == 303
        page = c.get(r.headers["location"])
        assert page.status_code == 200
        assert "service refused &lt;login&gt;" in page.text and 'http-equiv="refresh"' not in page.text
        assert fake.progress_calls == 0


def test_running_page_shows_percent_and_refreshes_and_polling_is_throttled(tmp_path, clock):
    fake = FakeResearch([RUNNING])
    _, c = build(tmp_path, fake)
    with c:
        login(c)
        url = launch(c).headers["location"]
        page = c.get(url).text
        assert "42 %" in page and 'http-equiv="refresh"' in page and "What is X?" in page
        clock.t += 3
        c.get(url)
        assert fake.progress_calls == 1
        clock.t += 2
        c.get(url)
        assert fake.progress_calls == 2


def test_done_renders_the_report_safely_and_stops_polling(tmp_path, clock):
    fake = FakeResearch([DONE], REPORT)
    _, c = build(tmp_path, fake, ldr_public_url="http://ldr.test/")
    with c:
        login(c)
        url = launch(c).headers["location"]
        page = c.get(url).text
        assert "<strong>bold</strong>" in page and "<table>" in page
        assert "<script>alert(1)</script>" not in page and "&lt;script&gt;" in page
        assert "Source &lt;b&gt;A&lt;/b&gt;" in page and 'rel="noopener noreferrer" target="_blank"' in page
        assert ">http://src.test/b</a>" in page and "javascript:" not in page
        assert 'href="http://ldr.test/results/remote-1"' in page
        assert 'http-equiv="refresh"' not in page and "can be wrong" in page
        clock.t += 60
        again = c.get(url).text
        assert "<strong>bold</strong>" in again and 'http-equiv="refresh"' not in again
        assert (fake.progress_calls, fake.report_calls) == (1, 1)


def test_failed_remote_stores_the_error(tmp_path, clock):
    _, c = build(tmp_path, FakeResearch([Progress("failed", None, "model unavailable")]))
    with c:
        login(c)
        page = c.get(launch(c).headers["location"]).text
        assert "model unavailable" in page and 'http-equiv="refresh"' not in page


def test_polling_error_keeps_running_then_times_out(tmp_path, clock):
    fake = FakeResearch([DeepResearchError("restarting"), RUNNING])
    settings, c = build(tmp_path, fake)
    with c:
        login(c)
        url = launch(c).headers["location"]
        page = c.get(url).text
        assert "restarting" in page and 'http-equiv="refresh"' in page
        assert "restarting" in c.get(url).text  # throttled: the notice stays
        clock.t += 10
        page = c.get(url).text
        assert "restarting" not in page and "42 %" in page
        fake.progress_script = [DeepResearchError("still down")]
        fake.progress_calls = 0
        clock.t += 46 * 60
        page = c.get(url).text
        assert "Timed out" in page and 'http-equiv="refresh"' not in page


def test_report_error_keeps_running(tmp_path, clock):
    fake = FakeResearch([DONE], None)
    fake.report = lambda rid: (_ for _ in ()).throw(DeepResearchError("report not ready"))
    _, c = build(tmp_path, fake)
    with c:
        login(c)
        page = c.get(launch(c).headers["location"]).text
        assert "report not ready" in page and 'http-equiv="refresh"' in page


def test_running_research_survives_a_restart(tmp_path):
    db = Database(tmp_path / "panovist.db")
    rid = db.start_research("q", "", "r1")
    db.close()
    assert Database(tmp_path / "panovist.db").research(rid)["status"] == "running"


def test_buttons_and_see_the_research_link(tmp_path):
    fake = FakeResearch([RUNNING])
    settings, c = build(tmp_path, fake, searxng_url="http://searx.test")
    db = Database(settings.db_path)
    vid = db.start_verification("a1")
    db.finish_verification(vid, "done")
    db.add_claim(vid, 0, "The council approved 48 million.", QUOTE, "unverified", 0, 0)
    db.close()
    with c:
        login(c)
        story = c.get("/d/2026-01-01/News").text
        assert 'action="/research"' in story and 'name="query" value="Headline"' in story
        assert 'name="back" value="/d/2026-01-01/News#story-1"' in story and "See the research" not in story
        claim = c.get(f"/v/{vid}").text
        assert 'name="query" value="The council approved 48 million."' in claim and f'name="back" value="/v/{vid}"' in claim
        rid = int(re.search(r"/r/(\d+)", launch(c, "Headline").headers["location"]).group(1))
        assert f'class="chip ok" href="/r/{rid}">See the research' in c.get("/d/2026-01-01/News").text
        assert "See the research" not in c.get(f"/v/{vid}").text
        rid2 = int(re.search(r"/r/(\d+)", launch(c, "The council approved 48 million.").headers["location"]).group(1))
        assert f'href="/r/{rid2}"' in c.get(f"/v/{vid}").text


def test_numbered_citation_links_of_a_report_are_rendered():
    from panovist.mdlite import render

    out = render("Fait [[24]](https://a.example/x%5Fy.html)[[1]](https://b.example/z) et [[3]](javascript:alert(1)) fin [2].")
    assert '<a href="https://a.example/x%5Fy.html" rel="noopener noreferrer" target="_blank">[24]</a>' in out
    assert '<a href="https://b.example/z" rel="noopener noreferrer" target="_blank">[1]</a>' in out
    assert "javascript" not in out and "[3]" in out and "fin [2]." in out


def test_sign_in_limit_is_reported_as_come_back_later():
    import httpx

    from panovist.deepresearch import DeepResearch, DeepResearchError

    def handler(request):
        if request.method == "GET":
            return httpx.Response(200, text='<form action="/auth/login"><input name="csrf_token" value="t"></form>')
        return httpx.Response(429, text="Too Many Requests")

    client = DeepResearch("http://ldr.test", "u", "p", client=httpx.Client(transport=httpx.MockTransport(handler)))
    with pytest.raises(DeepResearchError) as caught:
        client.start("question")
    assert caught.value.busy and not DeepResearchError("x").busy
