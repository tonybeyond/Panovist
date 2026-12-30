"""Schema versions, retention of the articles and compaction of the file."""

from datetime import date

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

import panovist.db as storage
from panovist.config import Settings
from panovist.db import MIGRATIONS, Database
from panovist.freshrss import Article
from panovist.schedule import purge_before
from panovist.web import create_app
from test_models import old_database
from test_web import login, make_settings, seed, token_of

OLD, EDGE, NEW = "2026-01-01", "2026-03-01", "2026-03-02"


def version(db) -> int:
    return db._q("PRAGMA user_version")[0][0]


def article(aid: str, text: str = "Body") -> Article:
    return Article(aid, "News", "f1", "Feed", f"Title {aid}", f"http://news.test/{aid}", 0, 0, text)


def store(db, aid: str, day: str, text: str = "Body") -> None:
    db.upsert_article(article(aid, text), day)
    db.set_fulltext(aid, "Full " + text)
    db.set_embedding(aid, np.ones(4))


def state(db, aid: str) -> tuple:
    r = db.articles_by_id([aid])[aid]
    return r["content"], r["fulltext"], r["embedding"] is not None


# --- versions -----------------------------------------------------------------------

def test_new_and_old_files_end_at_the_same_version(tmp_path):
    old_database(tmp_path / "old.db")
    schemas = []
    for name in ("new.db", "old.db"):
        db = Database(tmp_path / name)
        assert version(db) == len(MIGRATIONS)
        schemas.append({r["name"]: [c["name"] for c in db._q(f"PRAGMA table_info({r['name']})")]
                        for r in db._q("SELECT name FROM sqlite_master WHERE type='table'")})
        db.close()
    assert schemas[0] == schemas[1]


def test_only_missing_migrations_run_and_each_is_recorded(tmp_path, monkeypatch):
    path, ran = tmp_path / "x.db", []
    Database(path).close()

    def second(conn):
        ran.append(2)
        conn.execute("CREATE TABLE IF NOT EXISTS extra (id INTEGER)")

    def third(conn):
        ran.append(3)
        raise RuntimeError("interrupted")

    monkeypatch.setattr(storage, "MIGRATIONS", [*MIGRATIONS, second, third])
    with pytest.raises(RuntimeError):
        Database(path)
    monkeypatch.setattr(storage, "MIGRATIONS", [*MIGRATIONS, second, lambda conn: ran.append("3 again")])
    db = Database(path)
    assert ran == [2, 3, "3 again"]  # the second one is not run twice, the interrupted one is
    assert version(db) == len(MIGRATIONS) + 2


def test_a_newer_file_opens_after_a_rollback(tmp_path, caplog):
    path = tmp_path / "x.db"
    db = Database(path)
    store(db, "a", OLD)
    db._x("PRAGMA user_version=99")
    db.close()
    db = Database(path)
    assert version(db) == 99 and state(db, "a")[0] == "Body"
    assert "newer" in caplog.text


# --- retention ----------------------------------------------------------------------

def test_purge_empties_only_old_articles_that_no_story_uses(tmp_path):
    db = Database(tmp_path / "x.db")
    for aid, day in (("unused", OLD), ("cited", OLD), ("compared", OLD), ("edge", EDGE), ("new", NEW)):
        store(db, aid, day)
    db.add_story(db.start_briefing(OLD, "News", "m"), 1, "H", "", [], ["cited"])
    db.add_story(db.start_briefing(OLD, "News", "m2", "compare"), 1, "H", "", [], ["compared"])
    assert db.purge_articles(EDGE) == 1
    assert state(db, "unused") == ("", None, False)
    for aid in ("cited", "compared", "edge", "new"):
        assert state(db, aid) == ("Body", "Full Body", True)
    row = db.articles_by_id(["unused"])["unused"]
    assert (row["title"], row["url"]) == ("Title unused", "http://news.test/unused")
    assert db.known_before(["unused"], NEW) == {"unused"}  # FreshRSS may send it again: still not news
    assert db.purge_articles(EDGE) == 0  # nothing left to do


def test_purge_without_any_story(tmp_path):
    db = Database(tmp_path / "x.db")
    store(db, "a", OLD)
    assert db.purge_articles(NEW) == 1


def test_purge_date():
    assert purge_before(date(2026, 3, 31), 90) == "2025-12-31"
    assert purge_before(date(2026, 3, 31), 0) == ""
    with pytest.raises(ValidationError):
        Settings(_env_file=None, retention_days=-1)


def test_compaction_shrinks_the_file_only_when_it_is_worth_it(tmp_path, monkeypatch):
    path = tmp_path / "x.db"
    db = Database(path)
    for i in range(60):
        store(db, f"a{i}", OLD, "x" * 20_000)
    assert db.compact() == 0  # nothing is free
    db.purge_articles(NEW)
    assert db.compact() == 0  # free, but too little to rewrite the file
    monkeypatch.setattr(storage, "COMPACT_MIN_BYTES", 100_000)
    disk = storage.shutil.disk_usage(tmp_path)
    monkeypatch.setattr(storage.shutil, "disk_usage", lambda p: disk._replace(free=10))
    assert db.compact() == 0  # no room for the copy
    monkeypatch.setattr(storage.shutil, "disk_usage", lambda p: disk)
    assert db.compact() > 1_000_000
    assert path.stat().st_size < 200_000
    assert len(db._q("SELECT id FROM articles")) == 60
    assert db._q("PRAGMA integrity_check")[0][0] == "ok"


# --- in the application ---------------------------------------------------------------

def serve(tmp_path, monkeypatch, **kw):
    """The application with its scheduler on, and no slot due."""
    monkeypatch.setattr("panovist.web.run_due", lambda *a: False)
    return TestClient(create_app(make_settings(tmp_path, scheduler=True, **kw)), follow_redirects=False)


@pytest.mark.parametrize(("days", "kept"), [(90, ""), (0, "Body")])
def test_the_scheduler_purges_unless_told_to_keep_everything(tmp_path, monkeypatch, days, kept):
    import time

    db = Database(make_settings(tmp_path).db_path)
    store(db, "a", OLD)
    with serve(tmp_path, monkeypatch, retention_days=days):
        for _ in range(100 if days else 10):
            if state(db, "a")[0] == "":
                break
            time.sleep(0.02)
    assert state(db, "a")[0] == kept


def test_a_purged_day_reads_as_before_but_cannot_be_compared(tmp_path):
    settings = make_settings(tmp_path, retention_days=90)
    seed(settings)
    with TestClient(create_app(settings, models_provider=lambda: ["m", "other"]), follow_redirects=False) as c:
        login(c)
        body = c.get(f"/d/{OLD}/News").text
        assert "A sentence." in body and "http://news.test/b" in body
        assert 'action="/compare"' not in body
        r = c.post("/compare", data={"token": token_of(c), "day": OLD, "category": "News", "model": "other"})
        assert r.status_code == 409 and "purged" in r.text
