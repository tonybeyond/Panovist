"""The daily pages, the refresh button and the comparison with another model."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from urllib.parse import quote

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from ..context import Context
from ..views import human_duration, places_view, squash, story_view

log = logging.getLogger("panovist")
DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
EDITION = re.compile(r"(\d{2})?")


def register(app: FastAPI, ctx: Context) -> None:
    settings, db, text, run_lock = ctx.settings, ctx.db, ctx.text, ctx.run_lock
    guard, check_csrf, page, today = ctx.guard, ctx.check_csrf, ctx.page, ctx.today
    list_models, chosen_model, run_day, build = ctx.list_models, ctx.chosen_model, ctx.run_day, ctx.build

    @app.get("/")
    def home(request: Request):
        guard(request)
        days = db.days(1)
        return RedirectResponse(f"/d/{days[0] if days else today()}", status_code=303)

    @app.get("/d/{day}", response_class=HTMLResponse)
    def day_page(request: Request, day: str, edition: str = ""):
        guard(request)
        editions = db.editions(day) if DAY.fullmatch(day) else []
        if not DAY.fullmatch(day) or (edition and edition not in editions):
            raise HTTPException(status_code=404)
        cards = []
        for b in db.briefings_for(day, edition):
            stories = db.stories(b["id"])
            cards.append({"b": b, "headlines": [s["headline"] for s in stories], "n": len(stories)})
        cards.sort(key=lambda c: c["b"]["category"].lower())
        refresh = not edition and (any(c["b"]["status"] == "running" for c in cards) or run_lock.locked())
        days = db.days()
        at = days.index(day) if day in days else -1
        return page(
            request,
            "day.html",
            day=day,
            cards=[c for c in cards if c["b"]["status"] != "empty"],
            quiet=[c["b"]["category"] for c in cards if c["b"]["status"] == "empty"],
            totals={
                "stories": sum(c["n"] for c in cards),
                "articles": sum(c["b"]["n_articles"] for c in cards),
                "updated": max((c["b"]["finished_at"] or 0 for c in cards), default=0),
            },
            newer=days[at - 1] if at > 0 else "",
            older=days[at + 1] if 0 <= at < len(days) - 1 else "",
            today=today(),
            refresh=refresh,
            edition=edition,
            editions=editions,
        )

    @app.get("/d/{day}/{category}", response_class=HTMLResponse)
    def briefing_page(request: Request, day: str, category: str, edition: str = ""):
        guard(request)
        b = db.briefing(day, category, edition) if DAY.fullmatch(day) and EDITION.fullmatch(edition) else None
        if b is None:
            raise HTTPException(status_code=404)
        stories = db.stories(b["id"])
        ids = {aid for s in stories for aid in json.loads(s["article_ids"])}
        articles = db.articles_by_id(sorted(ids))
        latest = {}
        if settings.verify_enabled:
            latest = {aid: v["id"] for aid in articles if (v := db.latest_verification(aid))}
        covered = db.latest_coverages([s["headline"] for s in stories]) if settings.verify_enabled else {}
        views = [story_view(s, articles, latest, covered) for s in stories]
        others: list[str] = []
        if b["status"] == "done" and not edition and not ctx.purged(day):
            models, _ = list_models()
            others = [m for m in models or [] if m != b["model"]]
        return page(
            request,
            "briefing.html",
            day=day,
            b=b,
            stories=views,
            compare_models=others,
            places=places_view(stories, ctx.world, day, today(), settings.language),
            has_compare=not edition and db.briefing(day, category, "compare") is not None,
            edition=edition,
            editions=db.editions(day, category),
            refresh=b["status"] == "running",
            today=today(),
            researched=ctx.researched([squash(s["headline"]) for s in views]),
        )

    @app.post("/run")
    def run(request: Request, token: str = Form(""), day: str = Form(""), category: str = Form("")):
        guard(request)
        check_csrf(request, token)
        day = day if DAY.fullmatch(day) else today()
        threading.Thread(target=run_day, args=(day, [category] if category else None), daemon=True).start()
        time.sleep(0.3)  # let the first briefing row appear before the redirect
        return RedirectResponse(f"/d/{day}/{category}" if category and db.briefing(day, category) else f"/d/{day}", status_code=303)

    def run_compare(bid: int, day: str, category: str, model: str) -> None:
        try:
            build(settings, db, model).run(day, category, variant="compare")
        except Exception as exc:  # e.g. the model client cannot be built: the page must still end in a state
            log.exception("comparison %s / %s failed", day, category)
            db.finish_briefing(bid, "failed", f"{type(exc).__name__}: {exc}")
        finally:
            run_lock.release()

    @app.post("/compare")
    def compare(
        request: Request,
        token: str = Form(""),
        day: str = Form(""),
        category: str = Form(""),
        model: str = Form(""),
    ):
        guard(request)
        check_csrf(request, token)
        b = db.briefing(day, category) if DAY.fullmatch(day) else None
        if b is None:
            raise HTTPException(status_code=404)
        if b["status"] != "done":
            raise HTTPException(status_code=409, detail=text["compare_not_done"])
        if ctx.purged(day):  # the articles it would choose from have lost their text
            raise HTTPException(status_code=409, detail=text["compare_purged"])
        models, error = list_models(fresh=True)
        if models is None:
            raise HTTPException(status_code=503, detail=f"{text['settings_unavailable']} {error}")
        if model not in models or model == b["model"]:
            raise HTTPException(status_code=400, detail=text["compare_bad"])
        if not run_lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail=text["compare_busy"])
        try:
            bid = db.start_briefing(day, category, model, "compare")  # the page exists before the run is under way
            threading.Thread(target=run_compare, args=(bid, day, category, model), daemon=True).start()
        except Exception:
            run_lock.release()
            raise
        return RedirectResponse(f"/d/{day}/{quote(category)}/compare", status_code=303)

    @app.get("/d/{day}/{category}/compare", response_class=HTMLResponse)
    def compare_page(request: Request, day: str, category: str):
        guard(request)
        b = db.briefing(day, category) if DAY.fullmatch(day) else None
        c = db.briefing(day, category, "compare") if b else None
        if b is None or c is None:
            raise HTTPException(status_code=404)
        rows = [(b, "l", text["compare_current"]), (c, "r", text["compare_other"])]
        stories = {r["id"]: db.stories(r["id"]) for r, _, _ in rows}
        ids = {aid for ss in stories.values() for s in ss for aid in json.loads(s["article_ids"])}
        articles = db.articles_by_id(sorted(ids))
        chosen = chosen_model() or settings.llm_model
        cols = []
        for r, p, label in rows:
            views = [story_view(s, articles) for s in stories[r["id"]]]
            cols.append(
                {
                    "b": r, "p": p, "label": label, "stories": views,
                    "flagged": sum(x["flagged"] for v in views for x in v["sentences"]),
                    "tokens": r["tokens_in"] + r["tokens_out"],
                    "duration": human_duration(r["finished_at"] - r["started_at"]) if r["finished_at"] else "",
                    "use": p == "r" and r["status"] == "done" and r["model"] != chosen,
                }
            )
        return page(request, "compare.html", day=day, category=category, cols=cols, refresh=c["status"] == "running")
