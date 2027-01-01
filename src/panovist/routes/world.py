"""World events: the map and the most reprinted articles."""

from __future__ import annotations

from datetime import date, timedelta
from urllib.parse import quote

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse

from ..context import Context
from ..gdelt import LATE_AFTER
from ..views import _safe_url, human_duration
from ..world import KINDS, LEVELS, PERIODS, Filters, judged

SITES_SHOWN = 6
BRIEFED = 10  # stories of the briefings shown for a country
TOP = 12  # countries listed before the fold


def register(app: FastAPI, ctx: Context) -> None:
    settings, text = ctx.settings, ctx.text
    world = ctx.world
    if world is None:
        return  # no page at all: the events are off
    atlas = world.atlas

    def named(code: str) -> str:
        return atlas.name(code, settings.language)

    def story(s: dict, translated: dict[str, str]) -> dict:
        links = [{"site": name, "url": _safe_url(url)} for name, url in s["sites"].items()]
        return s | {
            "title": translated.get(s["title"]) or s["title"] or text["world_untitled"],
            "original": s["title"] if translated.get(s["title"], s["title"]) != s["title"] else "",
            "url": links[0]["url"] if links else "",
            "links": links[:SITES_SHOWN],
            "more": max(len(links) - SITES_SHOWN, 0),
            "n_sites": len(links),
            "kind": text.get(f"cameo_{s['root']}", ""),
            "country_name": named(s["country"]) if s["country"] else "",
        }

    def briefed(f: Filters) -> list[dict]:
        """Stories of the briefings about the chosen country, over the chosen period."""
        if not f.country:
            return []
        since = date.fromisoformat(ctx.today()) - timedelta(seconds=PERIODS[f.period])
        rows = ctx.db.stories_in(f.country, since.isoformat(), BRIEFED)
        return [dict(r) | {"url": f"/d/{r['day']}/{quote(r['category'])}#story-{r['rank']}"} for r in rows]

    @app.get("/world", response_class=HTMLResponse)
    def world_page(request: Request):
        ctx.guard(request)
        f = Filters.read(request.query_params, atlas)
        v = world.view(f)
        known, coming = ctx.titles.read([s["title"] for s in v["stories"]]) if ctx.titles else ({}, False)
        translated = {title: words for title, (words, *_) in known.items()}
        listed = judged(v["stories"], {title: kind for title, (_, kind, _) in known.items()}, f,
                        {title: about for title, (*_, about) in known.items()})
        age = int(ctx.now()) - v["latest"] if v["latest"] else None
        x, y, width, height = atlas.views[f.region]
        lows = v["lows"]
        return ctx.page(
            request,
            "world.html",
            f=f,
            v=v,
            box=f"{x} {y} {width} {height}",
            dot=round(width / 260, 1),
            shapes=atlas.countries,
            named=named,
            briefed=briefed(f),
            stories=[story(s, translated) for s in listed],
            translating=coming,
            refresh=coming,
            legend=[(low, lows[i + 1] - 1 if i + 1 < len(lows) else None) for i, low in enumerate(lows)],
            top=v["ranking"][:TOP],
            rest=v["ranking"][TOP:],
            choices=sorted(atlas.countries, key=lambda c: named(c).casefold().translate(ACCENTS)),
            periods=PERIODS,
            kinds=KINDS,
            levels=LEVELS,
            regions=atlas.views,
            age=human_duration(age) if age is not None else "",
            late=age is not None and age > LATE_AFTER,
        )


ACCENTS = str.maketrans("éèîïôçåâê", "eeiiocaae")
