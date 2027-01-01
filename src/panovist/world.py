"""The "World" page: which conflicts are reported where, from the events collected by ``gdelt``.

An event has no title. The page reads one in the address of its article, and groups the articles that bear the same
one: the number of newsrooms that ran it ranks the list, where the sites of a chain that serve the same page under
several domains count once. The counters of GDELT (mentions, sources) cannot do that: they
stop at the first 15 minutes and put local weather bulletins first.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from urllib.parse import unquote, urlencode, urlsplit

from .db import Database
from .titles import NOT_A_CONFLICT

log = logging.getLogger("panovist")

PERIODS = {"24h": 86400, "7d": 7 * 86400, "30d": 30 * 86400}
KINDS = {"verbal": 3, "material": 4}  # QuadClass
LEVELS = {"high": -7.0, "extreme": -9.0}  # Goldstein score, or lower
QUERY_MAX = 80
QUERY_WORDS = 6
SHOWN = 40  # stories in the list
READ = 60  # stories handed to the page, which leaves out those that report no conflict
STEPS = 5  # colours of the map
CACHED = 32
VERBAL = ("10", "11", "12", "13")  # CAMEO root codes: words; the others are deeds
LEVEL_CODES = {"high": ("13", "14", "15", "17", "18", "19", "20"), "extreme": ("18", "19", "20")}  # that can score so low
MIN_WORDS = 4  # an address with fewer words has no title to read
TITLE_MAX = 160


@dataclass(frozen=True)
class Atlas:
    """Outlines and names of the countries; made by scripts/build_world_map.py."""

    views: dict[str, list[int]]
    countries: dict[str, dict]

    @classmethod
    def load(cls) -> Atlas:
        return cls(**json.loads(Path(__file__).with_name("world.json").read_text(encoding="utf-8")))

    def name(self, code: str, language: str) -> str:
        country = self.countries.get(code)
        return country["fr" if language == "fr" else "en"] if country else code


@dataclass(frozen=True)
class Filters:
    period: str = "24h"
    country: str = ""
    kind: str = ""
    level: str = ""
    q: str = ""
    region: str = "world"

    @classmethod
    def read(cls, params, atlas: Atlas) -> Filters:
        """From the address of the page; what is unknown falls back to the default."""
        def among(name, known, default=""):
            value = params.get(name, "")
            return value if value in known else default

        return cls(
            period=among("period", PERIODS, cls.period),
            country=among("country", atlas.countries),
            kind=among("kind", KINDS),
            level=among("level", LEVELS),
            q=" ".join("".join(c if c.isprintable() else " " for c in params.get("q", "")[:QUERY_MAX]).split()),
            region=among("region", atlas.views, cls.region),
        )

    def link(self, **changes) -> str:
        """Address of the page with these filters changed."""
        wanted = replace(self, **changes)
        params = {k: v for k, v in vars(wanted).items() if v != getattr(Filters, k)}
        return "/world" + ("?" + urlencode(params) if params else "")

    @cached_property
    def words(self) -> list[str]:
        return self.q.split()[:QUERY_WORDS]


def where(f: Filters, now: int) -> tuple[str, list]:
    """SQL condition of every filter but the country: the map goes on showing the others."""
    sql, args = "slot>=?", [now - PERIODS[f.period]]
    if f.kind:
        sql += " AND quad=?"
        args.append(KINDS[f.kind])
    if f.level:
        sql += " AND goldstein<=?"
        args.append(LEVELS[f.level])
    for word in f.words:
        like = "%" + re.sub(r"([\\%_])", r"\\\1", word) + "%"
        sql += " AND (url LIKE ? ESCAPE '\\' OR place LIKE ? ESCAPE '\\' OR actor1 LIKE ? ESCAPE '\\' OR actor2 LIKE ? ESCAPE '\\')"
        args += [like] * 4
    return sql, args


def site(url: str) -> str:
    try:
        host = urlsplit(url).hostname or ""
    except ValueError:  # e.g. a malformed IPv6 address
        return ""
    return host.removeprefix("www.")


def title(url: str) -> str:
    """The title an address carries ('/2026/12/30/russia-fires-missiles-on-kyiv.html'), or "" when it has none."""
    try:
        parts = unquote(urlsplit(url).path).split("/")
    except ValueError:
        return ""
    best = max(parts, key=lambda p: len(re.findall(r"[-_+ ]", p)))
    words = re.sub(r"\.[a-z]{2,5}$", "", best, flags=re.I)
    words = "".join(c if c.isalnum() or c in "'’%" else " " for c in words).split()
    while words and re.fullmatch(r"\d{5,}|(?=\w*\d)[0-9a-f]{8,}", words[-1], re.I):  # identifiers around the title
        words.pop()
    while words and re.fullmatch(r"\d{4,}", words[0]):
        del words[0]
        if len(words) > 1 and all(re.fullmatch(r"\d{1,2}", w) for w in words[:2]):  # the rest of a date
            del words[:2]
    if sum(any(c.isalpha() for c in w) for w in words) < MIN_WORDS:
        return ""
    text = " ".join(words)[:TITLE_MAX]
    return text[0].upper() + text[1:]


def judged(stories: list[dict], kinds: dict[str, str], f: Filters, countries: dict[str, tuple[str, ...]] | None = None) -> list[dict]:
    """The stories to show, under the type and the country read in their title when there are some rather than those of GDELT.

    Left out: those that report no conflict, and those whose type or countries are not what the filters ask for."""
    out = []
    for s in stories:
        kind = kinds.get(s["title"], "")
        if kind == NOT_A_CONFLICT:
            continue
        if kind:
            if f.kind and (f.kind == "verbal") != (kind in VERBAL):
                continue
            if f.level and kind not in LEVEL_CODES[f.level]:
                continue
        about = (countries or {}).get(s["title"], ())
        if about:
            if f.country and f.country not in about:
                continue
            if s["country"] != about[0]:
                s = s | {"country": about[0], "place": ""}  # the place GDELT gave is in the other country
        root = kind or s["code"][:2]
        out.append(s | {"root": root, "grave": root in LEVEL_CODES["extreme"] if kind else s["goldstein"] <= LEVELS["extreme"]})
    return out[:SHOWN]


def stories(rows, shown: int = READ) -> tuple[list[dict], int, int]:
    """Articles under one title are one story: the first ones, how many there are, how many articles. The most reprinted first, then the most recent and the gravest.

    Those GDELT could not place come after the others: a conflict that happens nowhere is most often a coding error."""
    found: dict[str, dict] = {}
    articles = 0
    for r in rows:
        articles += 1
        address = r["url"]
        name = title(address)
        story = found.setdefault(name.casefold() or address, {"title": name, "sites": {}, "pages": set(), "events": 0, "goldstein": 0.0, "slot": 0})
        where_from = site(address)
        if where_from:
            story["sites"].setdefault(where_from, address)
            story["pages"].add(urlsplit(address).path)  # the same path on several sites: one chain, one publication
        story["events"] += r["events"]
        story["slot"] = max(story["slot"], r["slot"])
        if r["goldstein"] < story["goldstein"]:  # the gravest event speaks for the story
            story.update(goldstein=r["goldstein"], code=r["code"], place=r["place"], country=r["country"])
    ranked = sorted(
        found.values(),
        key=lambda s: (not s["country"], -len(s["pages"]), -len(s["sites"]), -s["slot"], s["goldstein"], s["title"]),
    )
    return ranked[:shown], len(ranked), articles


def bounds(highest: int, steps: int = STEPS) -> list[int]:
    """Lowest count of each colour. Counts range from 1 to hundreds, so each step multiplies the previous one."""
    if highest < 1:
        return []
    ratio = highest ** (1 / steps)
    out = [1]
    for i in range(1, steps):
        low = max(round(ratio**i), out[-1] + 1)
        if low <= highest:
            out.append(low)
    return out


def step(n: int, lows: list[int]) -> int:
    """Colour of a count: 0 for none, then 1 (few) to the number of bounds (many)."""
    return sum(n >= low for low in lows)


def period_for(age: int) -> str:
    """The shortest period of the page that reaches ``age`` days back, or "" when none does."""
    return next((p for p, seconds in PERIODS.items() if 0 <= age * 86400 < seconds), "")


class World:
    """Answers of the page, kept until a new file comes in, or an hour for the long periods: a month takes seconds."""

    def __init__(self, db: Database, now: Callable[[], float]):
        self.db, self.now = db, now
        self.atlas = Atlas.load()
        self._cache: OrderedDict[tuple, dict] = OrderedDict()
        self._lock = threading.Lock()  # one computation at a time, whoever asks

    def view(self, f: Filters) -> dict:
        latest = self.db.gdelt_latest()
        now = int(self.now())
        fresh = (latest, now // 900) if f.period == "24h" else (latest is None, now // 3600)
        key = (replace(f, region="world"), *fresh)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            result = self._compute(f, now) | {"latest": latest}
            self._cache[key] = result
            while len(self._cache) > CACHED:
                self._cache.popitem(last=False)
            return result

    def activity(self, day: str, age: int, codes: set[str]) -> dict[str, int]:
        """Articles by country around the briefing of ``day``: the last 24 hours for today's, else that day's total.

        Shown beside a briefing, which must open even when this cannot be worked out, and at once: a question of its
        own rather than ``view``, whose lock may be held for seconds by someone looking at a month."""
        try:
            if age == 0:
                return self.db.gdelt_since(int(self.now()) - PERIODS["24h"], codes)
            return self.db.gdelt_day(day)
        except Exception:
            log.exception("no world activity for %s", day)
            return {}

    def _compute(self, f: Filters, now: int) -> dict:
        condition, args = where(f, now)
        countries, (listed, total, articles), oldest = self.db.gdelt_view(condition, args, f.country, stories)
        counts = {r["country"]: {"articles": r["articles"], "events": r["events"]} for r in countries}
        nowhere = counts.pop("", {"articles": 0, "events": 0})
        ranking = sorted(counts, key=lambda c: (-counts[c]["articles"], c))
        lows = bounds(counts[ranking[0]]["articles"] if ranking else 0)
        since = now - PERIODS[f.period]
        return {
            "counts": counts,
            "nowhere": nowhere["articles"],
            "ranking": ranking,
            "lows": lows,
            "steps": {c: step(counts[c]["articles"], lows) for c in counts},
            "stories": listed,
            "total": total,
            "articles": articles,
            "oldest": oldest if oldest and oldest > since + 3600 else None,  # the period is not covered yet
        }
