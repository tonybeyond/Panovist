"""SQLite storage: one file, brought to the current schema on open by numbered migrations."""

from __future__ import annotations

import json
import logging
import os
import shutil
import sqlite3
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

log = logging.getLogger("panovist")

COMPACT_MIN_BYTES = 20_000_000
COMPACT_MIN_SHARE = 0.25  # of the file

BRIEFINGS_DDL = """
CREATE TABLE {name} (
    id INTEGER PRIMARY KEY,
    day TEXT NOT NULL,
    category TEXT NOT NULL,
    status TEXT NOT NULL,            -- running | done | empty | failed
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
    variant TEXT NOT NULL DEFAULT '',   -- '' the latest | 'compare' with another model | '06' an earlier edition of the day
    UNIQUE (day, category, variant)
);
"""
BRIEFING_COLUMNS = (
    "id, day, category, status, step, error, started_at, finished_at, n_articles, n_clusters, "
    "llm_calls, tokens_in, tokens_out, model"
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS articles (
    id TEXT PRIMARY KEY,
    category TEXT NOT NULL,
    feed_id TEXT NOT NULL,
    feed_title TEXT NOT NULL,
    title TEXT NOT NULL,
    url TEXT NOT NULL,
    published INTEGER NOT NULL,
    crawled INTEGER NOT NULL,
    content TEXT NOT NULL,
    fulltext TEXT,
    embedding BLOB,
    first_day TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS articles_day ON articles (first_day, category);

CREATE TABLE IF NOT EXISTS stories (
    id INTEGER PRIMARY KEY,
    briefing_id INTEGER NOT NULL REFERENCES briefings (id) ON DELETE CASCADE,
    rank INTEGER NOT NULL,
    headline TEXT NOT NULL,
    why TEXT NOT NULL,
    sentences TEXT NOT NULL,         -- JSON [{text, sources: [article_id], flagged}]
    article_ids TEXT NOT NULL        -- JSON, every article of the cluster
);

CREATE TABLE IF NOT EXISTS verifications (
    id INTEGER PRIMARY KEY,
    article_id TEXT NOT NULL,
    created INTEGER NOT NULL,
    status TEXT NOT NULL,            -- running | done | failed
    error TEXT NOT NULL DEFAULT '',
    degraded INTEGER NOT NULL DEFAULT 0,
    engines_down TEXT NOT NULL DEFAULT '[]',   -- JSON list of engine names
    llm_calls INTEGER NOT NULL DEFAULT 0,
    tokens_in INTEGER NOT NULL DEFAULT 0,
    tokens_out INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS verifications_article ON verifications (article_id, id);

CREATE TABLE IF NOT EXISTS claims (
    id INTEGER PRIMARY KEY,
    verification_id INTEGER NOT NULL REFERENCES verifications (id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    text TEXT NOT NULL,
    quote TEXT NOT NULL,             -- verbatim passage of the article
    status TEXT NOT NULL,            -- corroborated | single_source | contested | unverified
    origins_support INTEGER NOT NULL DEFAULT 0,
    origins_contradict INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS evidence (
    id INTEGER PRIMARY KEY,
    claim_id INTEGER NOT NULL REFERENCES claims (id) ON DELETE CASCADE,
    url TEXT NOT NULL,
    title TEXT NOT NULL,
    site TEXT NOT NULL,
    stance TEXT NOT NULL,            -- supports | contradicts | unrelated
    quote TEXT NOT NULL,             -- verbatim passage of the evidence text
    origin_group INTEGER NOT NULL DEFAULT 0,
    fulltext INTEGER NOT NULL DEFAULT 0,
    published TEXT
);

CREATE TABLE IF NOT EXISTS researches (
    id INTEGER PRIMARY KEY,
    created INTEGER NOT NULL,
    query TEXT NOT NULL,
    back TEXT NOT NULL DEFAULT '',   -- local path of the page to return to
    remote_id TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL,            -- running | done | failed
    percent INTEGER,
    error TEXT NOT NULL DEFAULT '',
    report TEXT NOT NULL DEFAULT '',
    sources TEXT NOT NULL DEFAULT '[]',   -- JSON [[url, title], ...]
    finished_at INTEGER
);
CREATE INDEX IF NOT EXISTS researches_query ON researches (query, id);

CREATE TABLE IF NOT EXISTS coverages (
    id INTEGER PRIMARY KEY,
    query TEXT NOT NULL,
    context TEXT NOT NULL,
    back TEXT NOT NULL,
    created INTEGER NOT NULL,
    status TEXT NOT NULL,            -- running | done | failed
    error TEXT NOT NULL DEFAULT '',
    results TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS coverages_query ON coverages (query, id);

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
""" + BRIEFINGS_DDL.format(name="IF NOT EXISTS briefings")


def _add_variant(conn: sqlite3.Connection) -> None:
    """Databases from before comparisons lack ``briefings.variant`` and its UNIQUE key: rebuild the table.

    SQLite cannot alter a UNIQUE constraint. Foreign keys are switched off for the rebuild (a DROP would
    otherwise cascade into ``stories``) and the ids are copied unchanged so ``stories.briefing_id`` stays valid.
    """
    if any(r["name"] == "variant" for r in conn.execute("PRAGMA table_info(briefings)")):
        return
    conn.commit()
    conn.execute("PRAGMA foreign_keys=OFF")  # a no-op inside a transaction, so set it first
    try:
        conn.executescript(
            "BEGIN;\nDROP TABLE IF EXISTS briefings_new;\n"
            + BRIEFINGS_DDL.format(name="briefings_new")
            + f"INSERT INTO briefings_new ({BRIEFING_COLUMNS}) SELECT {BRIEFING_COLUMNS} FROM briefings;\n"
            "DROP TABLE briefings;\nALTER TABLE briefings_new RENAME TO briefings;\nCOMMIT;"
        )
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.execute("PRAGMA foreign_keys=ON")


def _baseline(conn: sqlite3.Connection) -> None:
    """Version 1: the schema as it was when versions were introduced, from an empty file or any earlier one."""
    conn.executescript(SCHEMA)
    _add_variant(conn)


def _add_gdelt(conn: sqlite3.Connection) -> None:
    """Version 2: world events. ``gdelt_days`` outlives the events it is computed from."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS gdelt_events (
            id INTEGER PRIMARY KEY,          -- GLOBALEVENTID
            slot INTEGER NOT NULL,           -- time of the file it came in, unix seconds
            day TEXT NOT NULL,               -- when it happened according to GDELT
            country TEXT NOT NULL,           -- ISO 3166-1 alpha-2, or ''
            place TEXT NOT NULL,
            geo_type INTEGER NOT NULL,
            lat REAL,
            lon REAL,
            actor1 TEXT NOT NULL,
            actor2 TEXT NOT NULL,
            code TEXT NOT NULL,              -- CAMEO
            quad INTEGER NOT NULL,
            goldstein REAL NOT NULL,
            tone REAL NOT NULL,
            mentions INTEGER NOT NULL,
            sources INTEGER NOT NULL,
            articles INTEGER NOT NULL,
            url TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS gdelt_events_slot ON gdelt_events (slot);
        CREATE TABLE IF NOT EXISTS gdelt_files (
            slot INTEGER PRIMARY KEY,
            status TEXT NOT NULL,            -- ok | missing | bad
            events INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS gdelt_days (
            day TEXT NOT NULL,               -- UTC day of the files
            country TEXT NOT NULL,
            events INTEGER NOT NULL,
            urls INTEGER NOT NULL,           -- distinct articles: one article often gives several events
            goldstein REAL NOT NULL,         -- the lowest of the day
            PRIMARY KEY (day, country)
        ) WITHOUT ROWID;
        """
    )


def _add_countries(conn: sqlite3.Connection) -> None:
    """Version 3: the countries of a story, a JSON list of ISO codes; NULL when nobody looked for them."""
    if not any(r["name"] == "countries" for r in conn.execute("PRAGMA table_info(stories)")):
        conn.execute("ALTER TABLE stories ADD COLUMN countries TEXT")


def _add_titles(conn: sqlite3.Connection) -> None:
    """Version 4: titles of the world events, translated."""
    conn.execute(
        """CREATE TABLE IF NOT EXISTS titles (
               language TEXT NOT NULL,
               title TEXT NOT NULL,            -- as read in the address
               text TEXT NOT NULL,
               at INTEGER NOT NULL,            -- when it was translated, unix seconds
               PRIMARY KEY (language, title)
           ) WITHOUT ROWID"""
    )


def _add_kinds(conn: sqlite3.Connection) -> None:
    """Version 5: the type of conflict a title reports, a CAMEO root code, 'none' or ''; NULL when nobody asked."""
    if not any(r["name"] == "kind" for r in conn.execute("PRAGMA table_info(titles)")):
        conn.execute("ALTER TABLE titles ADD COLUMN kind TEXT")


def _add_title_countries(conn: sqlite3.Connection) -> None:
    """Version 6: the countries a title is about, ISO codes separated by spaces; NULL when nobody asked."""
    if not any(r["name"] == "countries" for r in conn.execute("PRAGMA table_info(titles)")):
        conn.execute("ALTER TABLE titles ADD COLUMN countries TEXT")


# Schema changes, in order; ``PRAGMA user_version`` holds how many a file has been through. Append, never edit or
# reorder. A migration that was interrupted runs again, so it must be repeatable. It must also only add (tables,
# columns with a default, indexes): a rollback runs the previous image on the already migrated file.
MIGRATIONS = [_baseline, _add_gdelt, _add_countries, _add_titles, _add_kinds, _add_title_countries]


class Database:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path = path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._migrate()
            # A run interrupted by a restart must not stay "running" forever.
            self._conn.execute(
                "UPDATE briefings SET status='failed', error='interrupted by a restart' WHERE status='running'"
            )
            self._conn.execute(
                "UPDATE verifications SET status='failed', error='interrupted by a restart' WHERE status='running'"
            )
            self._conn.execute(
                "UPDATE coverages SET status='failed', error='interrupted by a restart' WHERE status='running'"
            )
            self._conn.commit()

    def _migrate(self) -> None:
        version = self._conn.execute("PRAGMA user_version").fetchone()[0]
        if version > len(MIGRATIONS):
            log.warning("database schema %d is newer than this version of Panovist (%d)", version, len(MIGRATIONS))
        for n, migration in enumerate(MIGRATIONS[version:], version + 1):
            migration(self._conn)
            self._conn.execute(f"PRAGMA user_version={n}")
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _q(self, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, args).fetchall()

    def _x(self, sql: str, args: tuple = ()) -> int:
        with self._lock:
            cur = self._conn.execute(sql, args)
            self._conn.commit()
            return cur.lastrowid or 0

    # --- articles -----------------------------------------------------

    def known_before(self, ids: list[str], day: str) -> set[str]:
        """Ids already attached to an earlier day (FreshRSS returns modified articles again)."""
        out: set[str] = set()
        for i in range(0, len(ids), 500):
            chunk = ids[i : i + 500]
            marks = ",".join("?" * len(chunk))
            rows = self._q(f"SELECT id FROM articles WHERE first_day < ? AND id IN ({marks})", (day, *chunk))
            out.update(r["id"] for r in rows)
        return out

    def upsert_article(self, a, day: str) -> None:
        self._x(
            """INSERT INTO articles (id, category, feed_id, feed_title, title, url, published, crawled, content, first_day)
               VALUES (?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT (id) DO UPDATE SET title=excluded.title, content=excluded.content, url=excluded.url""",
            (a.id, a.category, a.feed_id, a.feed_title, a.title, a.url, a.published, a.crawled, a.content, day),
        )

    def day_articles(self, day: str, category: str) -> list[sqlite3.Row]:
        return self._q(
            "SELECT * FROM articles WHERE first_day=? AND category=? ORDER BY crawled, id", (day, category)
        )

    def articles_by_id(self, ids: list[str]) -> dict[str, sqlite3.Row]:
        if not ids:
            return {}
        marks = ",".join("?" * len(ids))
        return {r["id"]: r for r in self._q(f"SELECT * FROM articles WHERE id IN ({marks})", tuple(ids))}

    def set_embedding(self, article_id: str, vector: np.ndarray) -> None:
        self._x("UPDATE articles SET embedding=? WHERE id=?", (vector.astype(np.float32).tobytes(), article_id))

    def set_fulltext(self, article_id: str, text: str) -> None:
        self._x("UPDATE articles SET fulltext=? WHERE id=?", (text, article_id))

    # --- retention ----------------------------------------------------

    def purge_articles(self, before: str) -> int:
        """Drop the text and the vector of the articles first seen before the day ``before`` that no story uses.

        The rows stay, with title and link: they tell an old article that FreshRSS sends again from a new one.
        Returns how many articles were emptied.
        """
        with self._lock:
            cur = self._conn.execute(
                """UPDATE articles SET content='', fulltext=NULL, embedding=NULL
                   WHERE first_day < ? AND (content <> '' OR fulltext IS NOT NULL OR embedding IS NOT NULL)
                   AND id NOT IN (SELECT value FROM stories, json_each(stories.article_ids))""",
                (before,),
            )
            self._conn.commit()
            return cur.rowcount

    def compact(self) -> int:
        """Give the free space of the file back to the disk when there is a lot of it; returns the bytes freed.

        SQLite reuses free pages, so a daily purge needs no compaction: this serves after a large one. It rewrites
        the file, hence the thresholds and the check that the disk can hold the copies.
        """
        with self._lock:
            page, pages, free = (
                self._conn.execute(f"PRAGMA {p}").fetchone()[0] for p in ("page_size", "page_count", "freelist_count")
            )
            if free * page < COMPACT_MIN_BYTES or free < pages * COMPACT_MIN_SHARE:
                return 0
            needed = 2 * (pages - free) * page  # the temporary copy, then the write-ahead log
            if shutil.disk_usage(self._path.parent).free < 2 * needed:
                log.warning("database not compacted: not enough free disk space")
                return 0
            os.environ.setdefault("SQLITE_TMPDIR", str(self._path.parent))  # /tmp is in memory in the container
            self._conn.execute("VACUUM")
            self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            return (pages - self._conn.execute("PRAGMA page_count").fetchone()[0]) * page

    # --- world events (GDELT) -----------------------------------------

    def gdelt_slots(self, since: int) -> set[int]:
        """Files already dealt with, whatever came out of them."""
        return {r["slot"] for r in self._q("SELECT slot FROM gdelt_files WHERE slot>=?", (since,))}

    def gdelt_latest(self) -> int | None:
        """Time of the newest file that was read."""
        return self._q("SELECT MAX(slot) AS slot FROM gdelt_files WHERE status='ok'")[0]["slot"]

    def add_gdelt(self, slot: int, events: list, status: str = "ok") -> None:
        """Store the events of a file and refresh the totals of its day, all or nothing."""
        start = slot - slot % 86400
        with self._lock:
            try:
                self._conn.executemany(
                    """INSERT OR IGNORE INTO gdelt_events (id, slot, day, country, place, geo_type, lat, lon, actor1,
                       actor2, code, quad, goldstein, tone, mentions, sources, articles, url)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    [
                        (
                            e.id, slot, e.day, e.country, e.place, e.geo_type, e.lat, e.lon, e.actor1,
                            e.actor2, e.code, e.quad, e.goldstein, e.tone, e.mentions, e.sources, e.articles, e.url,
                        )
                        for e in events
                    ],
                )
                self._conn.execute(
                    "INSERT OR REPLACE INTO gdelt_files (slot, status, events) VALUES (?,?,?)", (slot, status, len(events))
                )
                self._conn.execute(
                    """INSERT OR REPLACE INTO gdelt_days (day, country, events, urls, goldstein)
                       SELECT date(?, 'unixepoch'), country, COUNT(*), COUNT(DISTINCT NULLIF(url, '')), MIN(goldstein)
                       FROM gdelt_events WHERE slot>=? AND slot<? GROUP BY country""",
                    (start, start, start + 86400),
                )
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise

    def gdelt_day(self, day: str) -> dict[str, int]:
        """Articles by country on a day (UTC); known long after the events themselves are gone."""
        return {r["country"]: r["urls"] for r in self._q("SELECT country, urls FROM gdelt_days WHERE day=?", (day,))}

    def purge_gdelt(self, before: int) -> None:
        """Delete the events older than ``before``, by whole days so that a kept day keeps its exact totals."""
        before -= before % 86400
        if self._q("SELECT 1 FROM gdelt_files WHERE slot<? LIMIT 1", (before,)):
            self._x("DELETE FROM gdelt_events WHERE slot<?", (before,))
            self._x("DELETE FROM gdelt_files WHERE slot<?", (before,))
            self._x("DELETE FROM titles WHERE at<?", (before,))

    def titles(self, language: str, titles: list[str]) -> dict[str, tuple[str, str, tuple[str, ...]]]:
        """Translation, kind and countries by title, of those that were asked for all three."""
        rows = self._q(
            f"""SELECT title, text, kind, countries FROM titles
                WHERE language=? AND kind IS NOT NULL AND countries IS NOT NULL AND title IN ({",".join("?" * len(titles))})""",
            (language, *titles),
        )
        return {r["title"]: (r["text"], r["kind"], tuple(r["countries"].split())) for r in rows}

    def add_titles(self, language: str, texts: dict[str, tuple[str, str, tuple[str, ...]]], at: int) -> None:
        with self._lock:
            try:
                self._conn.executemany(
                    "INSERT OR REPLACE INTO titles (language, title, text, kind, countries, at) VALUES (?,?,?,?,?,?)",
                    [(language, title, text, kind, " ".join(countries), at) for title, (text, kind, countries) in texts.items()],
                )
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise

    def _reader(self) -> sqlite3.Connection:
        """A read-only connection apart from the shared one, for what must neither wait for a writer nor hold it."""
        conn = sqlite3.connect(f"{self._path.absolute().as_uri()}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    def gdelt_since(self, slot: int, countries: set[str]) -> dict[str, int]:
        """Articles by country, for these countries, in the files from ``slot`` on."""
        conn = self._reader()
        try:
            rows = conn.execute(
                f"""SELECT country, COUNT(DISTINCT url) AS n FROM gdelt_events
                    WHERE slot>=? AND country IN ({",".join("?" * len(countries))}) GROUP BY country""",
                (slot, *countries),
            )
            return {r["country"]: r["n"] for r in rows}
        finally:
            conn.close()

    def gdelt_view(self, condition: str, args: list, country: str, read: Callable) -> tuple[list, object, int | None]:
        """Per country totals, what ``read`` makes of the articles (of one country if given) and time of the oldest file, for the "World" page.

        On a connection of its own, read only: adding up a month takes a while, and a briefing being written must not
        wait for it. ``condition`` is SQL made by ``world.where``; what the user typed is only ever in ``args``. ``read`` gets the articles one by one: a month of them is too much to hold in memory.
        """
        conn = self._reader()
        try:
            conn.execute("BEGIN")  # the three answers come from the same state
            totals = conn.execute(
                f"""SELECT country, COUNT(*) AS events, COUNT(DISTINCT url) AS articles
                    FROM gdelt_events WHERE {condition} GROUP BY country""",
                args,
            ).fetchall()
            one, more = (" AND country=?", [country]) if country else ("", [])
            # With a single MIN(), SQLite takes the other columns from the row that holds it.
            articles = read(conn.execute(
                f"""SELECT url, slot, code, place, country, MIN(goldstein) AS goldstein, COUNT(*) AS events
                    FROM gdelt_events WHERE url<>'' AND {condition}{one} GROUP BY url""",
                args + more,
            ))
            oldest = conn.execute("SELECT MIN(slot) AS slot FROM gdelt_files WHERE status='ok'").fetchone()["slot"]
        finally:
            conn.close()
        return totals, articles, oldest

    # --- settings -----------------------------------------------------

    def get_setting(self, key: str, default: str = "") -> str:
        rows = self._q("SELECT value FROM settings WHERE key=?", (key,))
        return rows[0]["value"] if rows else default

    def set_setting(self, key: str, value: str) -> None:
        self._x(
            "INSERT INTO settings (key, value) VALUES (?, ?) ON CONFLICT (key) DO UPDATE SET value=excluded.value",
            (key, value),
        )

    # --- briefings ----------------------------------------------------

    def keep_edition(self, day: str, category: str, edition: str) -> None:
        """Set the normal briefing aside as an earlier edition, with its stories, instead of having it replaced."""
        with self._lock:
            try:
                self._conn.execute("DELETE FROM briefings WHERE day=? AND category=? AND variant=?", (day, category, edition))
                self._conn.execute(
                    "UPDATE briefings SET variant=? WHERE day=? AND category=? AND variant=''", (edition, day, category)
                )
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise

    def start_briefing(self, day: str, category: str, model: str, variant: str = "") -> int:
        """Create or reset the (day, category, variant) briefing and return its id."""
        with self._lock:
            row = self._q("SELECT id FROM briefings WHERE day=? AND category=? AND variant=?", (day, category, variant))
            now = int(time.time())
            if row:
                bid = row[0]["id"]
                self._x("DELETE FROM stories WHERE briefing_id=?", (bid,))
                self._x(
                    """UPDATE briefings SET status='running', step='', error='', started_at=?, finished_at=NULL,
                       n_articles=0, n_clusters=0, llm_calls=0, tokens_in=0, tokens_out=0, model=? WHERE id=?""",
                    (now, model, bid),
                )
                return bid
            return self._x(
                "INSERT INTO briefings (day, category, status, started_at, model, variant) VALUES (?,?, 'running', ?, ?, ?)",
                (day, category, now, model, variant),
            )

    def update_briefing(self, bid: int, **fields) -> None:
        if not fields:
            return
        cols = ", ".join(f"{k}=?" for k in fields)
        self._x(f"UPDATE briefings SET {cols} WHERE id=?", (*fields.values(), bid))

    def finish_briefing(self, bid: int, status: str, error: str = "") -> None:
        self.update_briefing(bid, status=status, error=error[:2000], step="", finished_at=int(time.time()))

    def add_story(self, bid: int, rank: int, headline: str, why: str, sentences: list, article_ids: list) -> None:
        self._x(
            "INSERT INTO stories (briefing_id, rank, headline, why, sentences, article_ids) VALUES (?,?,?,?,?,?)",
            (bid, rank, headline, why, json.dumps(sentences, ensure_ascii=False), json.dumps(article_ids)),
        )

    def briefing(self, day: str, category: str, variant: str = "") -> sqlite3.Row | None:
        rows = self._q("SELECT * FROM briefings WHERE day=? AND category=? AND variant=?", (day, category, variant))
        return rows[0] if rows else None

    def briefings_for(self, day: str, edition: str = "") -> list[sqlite3.Row]:
        """The normal briefings of a day, or those of an earlier edition; comparisons are only reached through
        ``briefing(..., 'compare')``."""
        return self._q("SELECT * FROM briefings WHERE day=? AND variant=? ORDER BY category COLLATE NOCASE", (day, edition))

    def editions(self, day: str, category: str = "") -> list[str]:
        """Names of the earlier editions kept for a day (of one category if given), first to last."""
        rows = self._q(
            """SELECT DISTINCT variant FROM briefings
               WHERE day=? AND variant GLOB '[0-9][0-9]' AND (?='' OR category=?) ORDER BY variant""",
            (day, category, category),
        )
        return [r["variant"] for r in rows]

    def stories(self, bid: int) -> list[sqlite3.Row]:
        return self._q("SELECT * FROM stories WHERE briefing_id=? ORDER BY rank", (bid,))

    def story(self, sid: int) -> sqlite3.Row | None:
        rows = self._q("SELECT * FROM stories WHERE id=?", (sid,))
        return rows[0] if rows else None

    def set_countries(self, sid: int, codes: list[str]) -> None:
        self._x("UPDATE stories SET countries=? WHERE id=?", (json.dumps(codes), sid))

    def stories_in(self, country: str, since: str, limit: int) -> list[sqlite3.Row]:
        """Latest stories of the normal briefings that are about ``country`` (ISO code), from the day ``since`` on."""
        return self._q(
            """SELECT s.headline, s.rank, b.day, b.category FROM stories s JOIN briefings b ON b.id=s.briefing_id
               WHERE b.variant='' AND b.day>=? AND s.countries LIKE ? ORDER BY b.day DESC, b.category, s.rank LIMIT ?""",
            (since, f'%"{country}"%', limit),
        )

    def days(self, limit: int = 60) -> list[str]:
        rows = self._q("SELECT DISTINCT day FROM briefings WHERE variant='' ORDER BY day DESC LIMIT ?", (limit,))
        return [r["day"] for r in rows]

    def any_running(self) -> bool:
        return bool(self._q("SELECT 1 FROM briefings WHERE status='running' LIMIT 1"))

    # --- verifications ------------------------------------------------

    def start_verification(self, article_id: str) -> int:
        return self._x(
            "INSERT INTO verifications (article_id, created, status) VALUES (?,?, 'running')",
            (article_id, int(time.time())),
        )

    def update_verification(self, vid: int, **fields) -> None:
        if fields:
            cols = ", ".join(f"{k}=?" for k in fields)
            self._x(f"UPDATE verifications SET {cols} WHERE id=?", (*fields.values(), vid))

    def finish_verification(self, vid: int, status: str, error: str = "", **fields) -> None:
        self.update_verification(vid, status=status, error=error[:2000], **fields)

    def add_claim(
        self, vid: int, position: int, text: str, quote: str, status: str, support: int, contradict: int
    ) -> int:
        return self._x(
            """INSERT INTO claims (verification_id, position, text, quote, status, origins_support, origins_contradict)
               VALUES (?,?,?,?,?,?,?)""",
            (vid, position, text, quote, status, support, contradict),
        )

    def add_evidence(self, claim_id: int, e: dict) -> None:
        self._x(
            """INSERT INTO evidence (claim_id, url, title, site, stance, quote, origin_group, fulltext, published)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (
                claim_id, e["url"], e["title"], e["site"], e["stance"], e["quote"],
                e["origin_group"], int(e["fulltext"]), e["published"],
            ),
        )

    def verification(self, vid: int) -> sqlite3.Row | None:
        rows = self._q("SELECT * FROM verifications WHERE id=?", (vid,))
        return rows[0] if rows else None

    def latest_verification(self, article_id: str) -> sqlite3.Row | None:
        rows = self._q("SELECT * FROM verifications WHERE article_id=? ORDER BY id DESC LIMIT 1", (article_id,))
        return rows[0] if rows else None

    def running_verification(self) -> sqlite3.Row | None:
        rows = self._q("SELECT * FROM verifications WHERE status='running' ORDER BY id LIMIT 1")
        return rows[0] if rows else None

    def claims(self, vid: int) -> list[sqlite3.Row]:
        return self._q("SELECT * FROM claims WHERE verification_id=? ORDER BY position", (vid,))

    def evidence(self, claim_id: int) -> list[sqlite3.Row]:
        return self._q("SELECT * FROM evidence WHERE claim_id=? ORDER BY id", (claim_id,))

    # --- researches ---------------------------------------------------
    # A research left "running" is not failed on open: the remote job goes on and polling resumes.

    def start_research(self, query: str, back: str, remote_id: str, status: str = "running", error: str = "") -> int:
        now = int(time.time())
        return self._x(
            """INSERT INTO researches (created, query, back, remote_id, status, error, finished_at)
               VALUES (?,?,?,?,?,?,?)""",
            (now, query, back, remote_id, status, error[:2000], None if status == "running" else now),
        )

    def research(self, rid: int) -> sqlite3.Row | None:
        rows = self._q("SELECT * FROM researches WHERE id=?", (rid,))
        return rows[0] if rows else None

    def update_research(self, rid: int, **fields) -> None:
        if fields:
            cols = ", ".join(f"{k}=?" for k in fields)
            self._x(f"UPDATE researches SET {cols} WHERE id=?", (*fields.values(), rid))

    def finish_research(self, rid: int, status: str, error: str = "", report: str = "", sources: list | None = None) -> None:
        self.update_research(
            rid, status=status, error=error[:2000], report=report,
            sources=json.dumps(sources or [], ensure_ascii=False), finished_at=int(time.time()),
        )

    def latest_researches(self, queries: list[str]) -> dict[str, int]:
        """Id of the most recent research of each exact query."""
        out: dict[str, int] = {}
        uniq = sorted(set(queries))
        for i in range(0, len(uniq), 500):
            chunk = uniq[i : i + 500]
            marks = ",".join("?" * len(chunk))
            rows = self._q(f"SELECT query, MAX(id) AS id FROM researches WHERE query IN ({marks}) GROUP BY query", tuple(chunk))
            out.update({r["query"]: r["id"] for r in rows})
        return out

    # --- coverages ----------------------------------------------------

    def start_coverage(self, query: str, context: str, back: str) -> int:
        return self._x(
            "INSERT INTO coverages (query, context, back, created, status) VALUES (?,?,?,?, 'running')",
            (query, context, back, int(time.time())),
        )

    def coverage(self, cid: int) -> sqlite3.Row | None:
        rows = self._q("SELECT * FROM coverages WHERE id=?", (cid,))
        return rows[0] if rows else None

    def finish_coverage(self, cid: int, status: str, error: str = "", results: dict | None = None) -> None:
        self._x(
            "UPDATE coverages SET status=?, error=?, results=? WHERE id=?",
            (status, error[:2000], json.dumps(results or {}, ensure_ascii=False), cid),
        )

    def latest_coverages(self, queries: list[str]) -> dict[str, int]:
        """Id of the most recent coverage of each exact query."""
        out: dict[str, int] = {}
        uniq = sorted(set(queries))
        for i in range(0, len(uniq), 500):
            chunk = uniq[i : i + 500]
            marks = ",".join("?" * len(chunk))
            rows = self._q(f"SELECT query, MAX(id) AS id FROM coverages WHERE query IN ({marks}) GROUP BY query", tuple(chunk))
            out.update({r["query"]: r["id"] for r in rows})
        return out

    def running_coverage(self) -> sqlite3.Row | None:
        rows = self._q("SELECT * FROM coverages WHERE status='running' ORDER BY id LIMIT 1")
        return rows[0] if rows else None


def blob_to_vector(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)
