"""World events: the map and the most reprinted articles."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse

from ..context import Context
from ..gdelt import LATE_AFTER
from ..views import _safe_url, human_duration
from ..world import KINDS, LEVELS, PERIODS, Filters, World

SITES_SHOWN = 6
TOP = 12  # countries listed before the fold


def register(app: FastAPI, ctx: Context) -> None:
    settings, text = ctx.settings, ctx.text
    world = World(ctx.db, ctx.now)
    atlas = world.atlas

    def named(code: str) -> str:
        return atlas.name(code, settings.language)

    def story(s: dict) -> dict:
        links = [{"site": name, "url": _safe_url(url)} for name, url in s["sites"].items()]
        return s | {
            "title": s["title"] or text["world_untitled"],
            "url": links[0]["url"] if links else "",
            "links": links[:SITES_SHOWN],
            "more": max(len(links) - SITES_SHOWN, 0),
            "n_sites": len(links),
            "kind": text.get(f"cameo_{s['code'][:2]}", ""),
            "country_name": named(s["country"]) if s["country"] else "",
        }

    @app.get("/world", response_class=HTMLResponse)
    def world_page(request: Request):
        ctx.guard(request)
        if not settings.gdelt:
            raise HTTPException(status_code=404)
        f = Filters.read(request.query_params, atlas)
        v = world.view(f)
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
            stories=[story(s) for s in v["stories"]],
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
