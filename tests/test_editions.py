"""Several runs a day: the briefings of the earlier ones are kept."""

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

from panovist.db import Database
from panovist.freshrss import Article
from panovist.pipeline import Briefer, Sentence, StoryDraft
from panovist.schedule import edition_kept
from panovist.web import create_app
from test_web import make_settings

TZ, DAY = ZoneInfo("Europe/Zurich"), "2026-12-30"


def at(hour, minute=0, day=30) -> int:
    return int(datetime(2026, 12, day, hour, minute, tzinfo=TZ).timestamp())


@pytest.mark.parametrize(("started", "now", "hours", "kept"), [
    (at(6, 5), at(18), [6, 18], "06"),
    (at(14), at(18, 1), [18, 6], "06"),  # refreshed by hand in between: still the first edition
    (at(3), at(6), [6, 18], "00"),
    (at(6, 5), at(17, 59), [6, 18], ""),  # a refresh corrects the current edition
    (at(18, 5), at(23), [6, 18], ""),
    (at(6, 5), at(18), [6], ""),
    (at(6, 5), at(18, day=31), [6, 18], ""),  # a past day written again
])
def test_what_is_kept(started, now, hours, kept):
    assert edition_kept(started, now, hours, TZ) == kept


class Model:
    model, calls, tokens_in, tokens_out = "m", 0, 0, 0
    headline = "Morning"

    def embed(self, texts):
        import numpy as np
        return [np.eye(8, dtype="float32")[i] for i in range(len(texts))]

    def chat_json(self, system, user, kind):
        if isinstance(self.headline, Exception):
            raise self.headline
        return StoryDraft(headline=self.headline, sentences=[Sentence(text="It was hit.", sources=["S1"])])


class Feed:
    def stream(self, category, since):
        return [Article("a1", category, "f1", "Feed", "Strike", "http://news.test/b", 0, 0, "It was hit.")]


@pytest.fixture
def paper(tmp_path):
    """Writes the briefing of an hour and gives what each edition then says."""
    settings = make_settings(tmp_path, gdelt=False, fetch_fulltext=False, schedule_hour="6,18", timezone="Europe/Zurich", auth="none", language="fr")
    db, llm = Database(settings.db_path), Model()

    def write(headline, now):
        llm.headline = headline
        Briefer(settings, db, Feed(), llm).run(DAY, "News", now=now)
        db.update_briefing(db.briefing(DAY, "News")["id"], started_at=now)
        return {e: [s["headline"] for s in db.stories(db.briefing(DAY, "News", e)["id"])] for e in ["", *db.editions(DAY)]}

    write.db, write.settings = db, settings
    yield write
    db.close()


def test_the_evening_keeps_the_morning(paper):
    assert paper("Morning", at(6)) == {"": ["Morning"]}
    assert paper("Corrected", at(9)) == {"": ["Corrected"]}
    morning = paper.db.stories(paper.db.briefing(DAY, "News")["id"])[0]["id"]
    assert paper("Evening", at(18)) == {"": ["Evening"], "06": ["Corrected"]}
    assert paper("Night", at(22)) == {"": ["Night"], "06": ["Corrected"]}
    assert paper.db.story(morning)["headline"] == "Corrected"  # its verifications and coverages still find it
    assert [b["variant"] for b in paper.db.briefings_for(DAY)] == [""] and paper.db.days() == [DAY]


def test_a_failed_evening_leaves_the_morning_and_is_not_kept(paper):
    paper("Morning", at(6))
    assert paper(RuntimeError("down"), at(18)) == {"": [], "06": ["Morning"]}
    assert paper.db.briefing(DAY, "News")["status"] == "failed"
    assert paper("Evening", at(19)) == {"": ["Evening"], "06": ["Morning"]}


def test_a_comparison_is_neither_kept_nor_an_edition(paper):
    paper("Morning", at(6))
    Briefer(paper.settings, paper.db, Feed(), Model()).run(DAY, "News", now=at(18), variant="compare")
    assert paper.db.editions(DAY) == []


def test_the_pages_link_the_editions(paper):
    paper("Du matin", at(6))
    with TestClient(create_app(paper.settings)) as c:
        assert "edition" not in c.get(f"/d/{DAY}").text and "edition" not in c.get(f"/d/{DAY}/News").text
        paper("Du soir", at(18))
        for path in (f"/d/{DAY}", f"/d/{DAY}/News"):
            latest, first = c.get(path).text, c.get(f"{path}?edition=06").text
            assert "Du soir" in latest and "Du matin" not in latest and f'href="{path}?edition=06">Édition de 6 h' in latest
            assert "Du matin" in first and "Du soir" not in first and f'href="{path}">Dernière édition' in first
            for wrong in ("18", "compare", "6", "%25%25"):
                assert c.get(f"{path}?edition={wrong}").status_code == 404
        assert f'href="/d/{DAY}/News?edition=06#story-1"' in c.get(f"/d/{DAY}?edition=06").text
        first = c.get(f"/d/{DAY}/News?edition=06").text
        assert f'href="/d/{DAY}?edition=06"' in first and 'action="/compare"' not in first
