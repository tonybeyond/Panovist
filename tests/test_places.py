"""Countries of the stories: what the model answers, what is kept, and the links in both directions."""

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from html import unescape

import pytest
from fastapi.testclient import TestClient

from panovist import db as db_module
from panovist.db import Database
from panovist.freshrss import Article
from panovist.llm import LLMError
from panovist.pipeline import Briefer, Sentence, StoryDraft
from panovist.places import ALIASES, Placed, Places, codes, place
from panovist.texts import TEXT
from panovist.views import places_view
from panovist.web import create_app
from panovist.world import Atlas, World, period_for
from test_web import make_settings
from test_world import NOW, SLOT, event, fill

COUNTRIES = Atlas.load().countries
TODAY = datetime.fromtimestamp(NOW, timezone.utc).date()
SENTENCES = [{"text": "Text.", "sources": ["a1"], "flagged": False}]


class Model:
    """Writes one story per article, then answers ``places`` (or raises it)."""

    model, calls, tokens_in, tokens_out = "m", 0, 0, 0

    def __init__(self, places):
        self.places, self.asked, self.status = places, [], None

    def embed(self, texts):
        import numpy as np
        return [np.eye(8, dtype="float32")[i] for i in range(len(texts))]

    def chat_json(self, system, user, kind):
        self.calls += 1
        if kind is StoryDraft:
            return StoryDraft(headline="Strike on Havana", sentences=[Sentence(text="It was hit.", sources=["S1"])])
        assert kind is Places
        self.asked.append(user)
        self.status = self.db.briefing("2026-12-30", "News")["status"]
        if isinstance(self.places, Exception):
            raise self.places
        return self.places


class Feed:
    def stream(self, category, since):
        return [Article("a1", category, "f1", "Feed", "Strike", "http://news.test/b", 0, 0, "It was hit.")]


def write(tmp_path, answer, variant="", **kw):
    settings = make_settings(tmp_path, **({"gdelt": True, "fetch_fulltext": False} | kw))
    db, llm = Database(settings.db_path), Model(answer)
    llm.db = db
    if variant:
        db.upsert_article(Feed().stream("News", 0)[0], "2026-12-30")
    status = Briefer(settings, db, Feed(), llm).run("2026-12-30", "News", variant=variant)
    b = db.briefing("2026-12-30", "News", variant)
    return status, db.stories(b["id"])[0]["countries"], llm, b


# --- from names to codes ----------------------------------------------------------------

def test_names_become_codes():
    assert codes(["Cuba", " united  STATES ", "the Bahamas", "Ivory Coast"], COUNTRIES) == ["CU", "US", "BS"]  # three at most
    assert codes(["Gaza", "Palestine", "Türkiye", "Côte d’Ivoire"], COUNTRIES) == ["PS", "TR", "CI"]
    assert codes(["Geneva", "GE", "", "European Union", "<b>"], COUNTRIES) == []
    assert codes(["Georgia"], COUNTRIES) == ["GE"] and set(ALIASES.values()) <= set(COUNTRIES)


def test_answers_are_matched_to_the_stories():
    stories = [{"id": i, "headline": f"H{i}", "sentences": json.dumps(SENTENCES)} for i in (10, 11, 12)]
    llm = Model(Places(stories=[
        Placed(id=" n1", countries=["Cuba"]), Placed(id="N1", countries=["France"]), Placed(id="N9", countries=["Iran"]),
        Placed(id="N2")]))
    llm.db = type("D", (), {"briefing": lambda *a: {"status": ""}})()
    assert place(llm, stories, COUNTRIES) == {10: ["CU"], 11: []}  # N3 was left out: nobody knows
    assert "H12\nText." in llm.asked[0] and place(llm, [], COUNTRIES) == {} and len(llm.asked) == 1


# --- in a run ------------------------------------------------------------------------------

def test_countries_are_noted_once_the_briefing_is_done(tmp_path):
    status, stored, llm, b = write(tmp_path, Places(stories=[Placed(id="N1", countries=["Cuba", "United States"])]))
    assert (status, stored, llm.status) == ("done", '["CU", "US"]', "done")
    assert b["llm_calls"] == 2  # the call is counted


@pytest.mark.parametrize("trouble", [LLMError("no"), RuntimeError("bug")])
def test_a_failure_leaves_the_briefing_as_it_is(tmp_path, trouble, caplog):
    status, stored, _, b = write(tmp_path, trouble)
    assert (status, stored, b["status"], b["error"]) == ("done", None, "done", "") and "no country for" in caplog.text


def test_nothing_is_asked_when_off_or_for_a_comparison(tmp_path):
    assert write(tmp_path / "a", RuntimeError(), gdelt=False)[2].asked == []
    assert write(tmp_path / "b", RuntimeError(), variant="compare")[2].asked == []


# --- storage ----------------------------------------------------------------------------------

def test_a_version_2_file_gains_the_column_and_keeps_its_stories(tmp_path, monkeypatch):
    path = tmp_path / "p.db"
    with monkeypatch.context() as m:
        m.setattr(db_module, "MIGRATIONS", db_module.MIGRATIONS[:2])
        old = Database(path)
        old.add_story(old.start_briefing("2026-12-30", "News", "m"), 1, "H", "", SENTENCES, ["a1"])
        old.close()
    db = Database(path)
    assert db.stories(1)[0]["countries"] is None
    db.close()
    raw = sqlite3.connect(path)
    raw.execute("PRAGMA user_version=2")  # as if interrupted just before the version was written
    raw.commit()
    raw.close()
    assert Database(path).stories(1)[0]["headline"] == "H"


# --- pages -------------------------------------------------------------------------------------

def test_periods():
    assert [period_for(n) for n in (-1, 0, 1, 6, 7, 29, 30)] == ["", "24h", "7d", "7d", "30d", "30d", ""]


@pytest.fixture
def site(tmp_path):
    settings = make_settings(tmp_path, gdelt=True, auth="none", timezone="UTC")
    db = Database(settings.db_path)

    def brief(age, countries, headline="Strike on Havana", variant=""):
        day = (TODAY - timedelta(days=age)).isoformat()
        bid = db.start_briefing(day, "World news", "m", variant)
        db.add_story(bid, 1, headline, "", SENTENCES, [])
        if countries is not None:
            db.set_countries(db.stories(bid)[0]["id"], countries)
        db.finish_briefing(bid, "done")
        return f"/d/{day}/World%20news"

    with TestClient(create_app(settings)) as c:
        yield c, db, brief


def test_a_story_links_to_its_countries(site):
    c, db, brief = site
    fill(db, event(1, country="CU"), event(2, country="CU"), event(3, country="FR"))
    fill(db, event(4, country="CU"), slot=SLOT - 3 * 86400)
    body = unescape(c.get(brief(0, ["CU", "RU"])).text)
    assert '<a class="chip" href="/world?country=CU"' in body and "Cuba · 2 articles" in body
    assert "Russia" not in body  # nothing reported there: no link
    body = unescape(c.get(brief(3, ["CU"])).text)
    assert 'href="/world?period=7d&country=CU"' in body and "Cuba · 1 article<" in body


def test_an_old_briefing_keeps_the_figure_without_a_link(site):
    c, db, brief = site
    fill(db, event(1, country="CU"), slot=SLOT - 60 * 86400)
    db.purge_gdelt(SLOT - 30 * 86400)
    body = c.get(brief(60, ["CU"])).text
    assert "Cuba · 1 article<" in body and "country=CU" not in body


@pytest.mark.parametrize("countries", [None, []])
def test_other_stories_have_no_link(site, countries):
    c, db, brief = site
    fill(db, event(1, country="CU"))
    assert TEXT["en"]["placed"] not in c.get(brief(0, countries)).text


def test_a_briefing_opens_even_without_the_world(site, monkeypatch):
    c, db, brief = site
    monkeypatch.setattr(Database, "gdelt_since", lambda *a: 1 / 0)
    r = c.get(brief(0, ["CU"]))
    assert r.status_code == 200 and "Strike on Havana" in r.text and "In the world" not in r.text


def test_a_briefing_does_not_wait_for_a_long_view(site):
    c, db, brief = site
    fill(db, event(1, country="CU"))
    brief(0, ["CU"])
    world = World(db, lambda: NOW)
    with world._lock:  # someone is looking at a month
        day = TODAY.isoformat()
        stories = db.stories(db.briefing(day, "World news")["id"])
        assert places_view(stories, world, day, day, "fr")[stories[0]["id"]][0]["articles"] == 1


def test_a_country_shows_the_stories_of_the_briefings(site):
    c, db, brief = site
    fill(db, event(1, country="CU"))
    url = brief(0, ["US", "CU"])
    brief(5, ["CU"], "Older one")
    brief(0, ["CU"], "From the comparison", variant="compare")
    body = c.get("/world?country=CU").text
    assert f'<a href="{url}#story-1">Strike on Havana</a>' in body and "Older one" not in body and "comparison" not in body
    assert "Older one" in c.get("/world?country=CU&period=7d").text
    assert TEXT["en"]["world_not_briefed"] in c.get("/world?country=FR").text
    assert TEXT["en"]["world_briefed"] not in c.get("/world").text
