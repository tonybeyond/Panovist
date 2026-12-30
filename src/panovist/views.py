"""What the pages show: pure helpers that turn stored rows into template values."""

from __future__ import annotations

import json
from datetime import date

from .db import Database
from .texts import MONTHS, WEEKDAYS
from .world import Filters, World, period_for

BACK_MAX = 200
HUES = 6


def long_date(day: str, language: str) -> str:
    """'2026-12-08' -> 'Mardi 8 décembre 2026' / 'Tuesday, December 8, 2026'."""
    try:
        d = date.fromisoformat(day)
    except ValueError:
        return day
    lang = language if language in MONTHS else "en"
    weekday, month = WEEKDAYS[lang][d.weekday()], MONTHS[lang][d.month - 1]
    if lang == "fr":
        return f"{weekday.capitalize()} {d.day}{'er' if d.day == 1 else ''} {month} {d.year}"
    return f"{weekday}, {month} {d.day}, {d.year}"


def hue(category: str) -> int:
    """Stable colour index of a category."""
    return sum(category.encode()) % HUES


def _safe_url(url: str) -> str:
    return url if url.startswith(("http://", "https://")) else ""


def squash(query: str) -> str:
    """Strip and collapse whitespace: the form a research query is stored and looked up in."""
    return " ".join(query.split())


def local_path(back: str) -> str:
    """The path to return to after a research, or "" when it is not a plain local path."""
    ok = back.startswith("/") and not back.startswith("//") and "\\" not in back and len(back) <= BACK_MAX
    return back if ok and back.isprintable() else ""


def human_duration(seconds: int) -> str:
    """90 -> '1 min 30 s', 45 -> '45 s', 3720 -> '1 h 02 min' (non-breaking spaces)."""
    seconds = max(int(seconds), 0)
    if seconds < 60:
        return f"{seconds}\u00a0s"
    if seconds < 3600:
        return f"{seconds // 60}\u00a0min {seconds % 60:02d}\u00a0s"
    return f"{seconds // 3600}\u00a0h {seconds % 3600 // 60:02d}\u00a0min"


def counted(n: int, key: str, text: dict, language: str) -> str:
    """A number with its noun, singular or plural: French counts 0 and 1 as singular, English only 1."""
    single = n == 1 or (language == "fr" and n == 0)
    return f"{n} {text.get(key + '_one', text[key]) if single else text[key]}"


def story_view(story, articles: dict, latest: dict[str, int] | None = None, covered: dict[str, int] | None = None) -> dict:
    """Number the cited sources of a story and attach them to its sentences."""
    numbers: dict[str, int] = {}
    sentences = []
    for s in json.loads(story["sentences"]):
        refs = []
        for aid in s["sources"]:
            if aid in articles:
                numbers.setdefault(aid, len(numbers) + 1)
                refs.append(numbers[aid])
        sentences.append({"text": s["text"], "refs": refs, "flagged": s.get("flagged", False)})

    def source(aid: str, n: int | None = None) -> dict:
        a = articles[aid]
        return {
            "n": n,
            "id": aid,
            "title": a["title"],
            "feed": a["feed_title"],
            "url": _safe_url(a["url"]),
            "verification": (latest or {}).get(aid),
        }

    cited = [source(aid, n) for aid, n in numbers.items()]
    others = [source(aid) for aid in json.loads(story["article_ids"]) if aid in articles and aid not in numbers]
    return {
        "id": story["id"],
        "coverage": (covered or {}).get(story["headline"]),
        "rank": story["rank"],
        "headline": story["headline"],
        "why": story["why"],
        "sentences": sentences,
        "cited": cited,
        "others": others,
    }


def places_view(stories: list, world: World | None, day: str, today: str, language: str) -> dict[int, list[dict]]:
    """By story id, the countries it is about and what the "World" page has on them; nothing for a quiet country."""
    codes = {s["id"]: json.loads(s["countries"] or "[]") for s in stories}
    if world is None or not any(codes.values()):
        return {}
    age = (date.fromisoformat(today) - date.fromisoformat(day)).days
    activity, period = world.activity(day, age, {c for found in codes.values() for c in found}), period_for(age)
    return {
        sid: [
            {
                "name": world.atlas.name(c, language),
                "articles": activity[c],
                "url": Filters(country=c, period=period).link() if period else "",
            }
            for c in found
            if activity.get(c)
        ]
        for sid, found in codes.items()
    }


def evidence_view(db: Database, vid: int) -> list[dict]:
    """Claims of a verification with their evidence split by stance."""
    out = []
    for c in db.claims(vid):
        rows = [dict(e) for e in db.evidence(c["id"])]
        per_group: dict[int, int] = {}
        for e in rows:
            per_group[e["origin_group"]] = per_group.get(e["origin_group"], 0) + 1
        for e in rows:
            e["url"] = _safe_url(e["url"])
            e["shared"] = e["stance"] != "unrelated" and per_group[e["origin_group"]] > 1
        out.append(
            {
                "c": c,
                "supports": [e for e in rows if e["stance"] == "supports"],
                "contradicts": [e for e in rows if e["stance"] == "contradicts"],
                "unrelated": sum(e["stance"] == "unrelated" for e in rows),
            }
        )
    return out
