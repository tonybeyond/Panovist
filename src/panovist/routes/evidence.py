"""On demand: verification of an article, coverage of a story, hand-off to deep research."""

from __future__ import annotations

import json
import logging
import threading
from urllib.parse import quote

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from markupsafe import Markup

from ..context import Context
from ..deepresearch import DeepResearchError
from ..mdlite import render
from ..views import _safe_url, evidence_view, local_path, squash

log = logging.getLogger("panovist")
POLL_EVERY = 4  # seconds between two polls of the research service for one research
RESEARCH_TIMEOUT = 45 * 60
QUERY_MAX = 500
STATUSES = ("corroborated", "single_source", "contested", "unverified")


def register(app: FastAPI, ctx: Context) -> None:
    settings, db, text, research = ctx.settings, ctx.db, ctx.text, ctx.research
    guard, check_csrf, page = ctx.guard, ctx.check_csrf, ctx.page
    verify_lock = threading.Lock()
    coverage_lock = threading.Lock()
    polls: dict[int, tuple[float, str]] = {}  # research id -> (last poll time, soft notice)
    polls_lock = threading.Lock()

    def run_verification(vid: int) -> None:
        try:
            ctx.make_verifier(db).run(vid)
        except Exception as exc:  # e.g. the model client cannot be built: the page must still end in a state
            log.exception("verification %s failed", vid)
            db.finish_verification(vid, "failed", f"{type(exc).__name__}: {exc}")
        finally:
            verify_lock.release()

    @app.post("/verify")
    def verify(request: Request, token: str = Form(""), article: str = Form("")):
        guard(request)
        if not settings.verify_enabled:
            raise HTTPException(status_code=404)
        check_csrf(request, token)
        if not db.articles_by_id([article]):
            raise HTTPException(status_code=404)
        if not verify_lock.acquire(blocking=False):
            running = db.running_verification()
            if running:
                return RedirectResponse(f"/v/{running['id']}", status_code=303)
            raise HTTPException(status_code=503, detail=text["verify_busy"])
        try:
            vid = db.start_verification(article)
            threading.Thread(target=run_verification, args=(vid,), daemon=True).start()
        except Exception:
            verify_lock.release()
            raise
        return RedirectResponse(f"/v/{vid}", status_code=303)

    @app.get("/v/{vid}", response_class=HTMLResponse)
    def verification_page(request: Request, vid: int):
        guard(request)
        v = db.verification(vid) if settings.verify_enabled else None
        if v is None:
            raise HTTPException(status_code=404)
        article = db.articles_by_id([v["article_id"]]).get(v["article_id"])
        claims = evidence_view(db, vid) if v["status"] == "done" else []
        back = ""
        if article and db.briefing(article["first_day"], article["category"]):
            back = f"/d/{article['first_day']}/{quote(article['category'])}"
        return page(
            request,
            "verification.html",
            v=v,
            article=article,
            article_url=_safe_url(article["url"]) if article else "",
            claims=claims,
            counts={k: sum(c["c"]["status"] == k for c in claims) for k in STATUSES},
            back=back,
            engines=json.loads(v["engines_down"] or "[]"),
            refresh=v["status"] == "running",
            vid=vid,
            researched=ctx.researched([squash(c["c"]["text"]) for c in claims]),
        )

    def run_coverage(cid: int) -> None:
        try:
            ctx.make_coverer(db).run(cid)
        except Exception as exc:  # e.g. the model client cannot be built: the page must still end in a state
            log.exception("coverage %s failed", cid)
            db.finish_coverage(cid, "failed", f"{type(exc).__name__}: {exc}")
        finally:
            coverage_lock.release()

    @app.post("/coverage")
    def start_coverage(request: Request, token: str = Form(""), story: str = Form(""), back: str = Form("")):
        guard(request)
        if not settings.verify_enabled:
            raise HTTPException(status_code=404)
        check_csrf(request, token)
        rows = db.story(int(story)) if story.isdigit() else None
        if rows is None:
            raise HTTPException(status_code=404)
        if not coverage_lock.acquire(blocking=False):
            running = db.running_coverage()
            if running:
                return RedirectResponse(f"/c/{running['id']}", status_code=303)
            raise HTTPException(status_code=503, detail=text["coverage_busy"])
        try:
            sentences = " ".join(x["text"] for x in json.loads(rows["sentences"]))
            context = f"{rows['headline']}. {sentences}".strip()
            cid = db.start_coverage(rows["headline"], context, local_path(back) or "/")
            threading.Thread(target=run_coverage, args=(cid,), daemon=True).start()
        except Exception:
            coverage_lock.release()
            raise
        return RedirectResponse(f"/c/{cid}", status_code=303)

    @app.get("/c/{cid}", response_class=HTMLResponse)
    def coverage_page(request: Request, cid: int):
        guard(request)
        c = db.coverage(cid) if settings.verify_enabled else None
        if c is None:
            raise HTTPException(status_code=404)
        results = json.loads(c["results"] or "{}") if c["status"] == "done" else {}
        for o in results.get("outlets", []):
            for a in o["articles"]:
                a["url"] = _safe_url(a["url"])
        return page(request, "coverage.html", c=c, results=results, refresh=c["status"] == "running")

    @app.post("/research")
    def start_research(request: Request, token: str = Form(""), query: str = Form(""), back: str = Form("")):
        guard(request)
        if not settings.research_enabled:
            raise HTTPException(status_code=404)
        check_csrf(request, token)
        query = squash(query)
        if not query or len(query) > QUERY_MAX:
            raise HTTPException(status_code=400, detail=text["research_bad"])
        back = local_path(back)
        try:
            rid = db.start_research(query, back, research.start(query))
        except DeepResearchError as exc:
            rid = db.start_research(query, back, "", "failed", text["research_busy"] if exc.busy else str(exc))
        return RedirectResponse(f"/r/{rid}", status_code=303)

    def poll_research(r) -> str:
        """Advance a running research (at most one poll per POLL_EVERY seconds); returns a soft notice."""
        rid, t = r["id"], ctx.now()
        with polls_lock:
            last, notice = polls.get(rid, (0.0, ""))
            if t - last < POLL_EVERY:
                return notice
            polls[rid] = (t, notice)
        try:
            progress = research.progress(r["remote_id"])
            if progress.state == "failed":
                db.finish_research(rid, "failed", progress.error or text["failed"])
            elif progress.state == "done":
                report = research.report(r["remote_id"])
                db.finish_research(rid, "done", report=report.markdown, sources=[list(x) for x in report.sources])
                db.update_research(rid, percent=100)
            else:
                db.update_research(rid, percent=progress.percent)
            notice = ""
        except DeepResearchError as exc:
            if t - r["created"] > RESEARCH_TIMEOUT:
                db.finish_research(rid, "failed", text["research_timeout"])
                notice = ""
            else:
                notice = f"{text['research_soft']} ({exc})"
        with polls_lock:
            if db.research(rid)["status"] == "running":
                polls[rid] = (t, notice)
            else:
                polls.pop(rid, None)
        return notice

    @app.get("/r/{rid}", response_class=HTMLResponse)
    def research_page(request: Request, rid: int):
        guard(request)
        r = db.research(rid) if settings.research_enabled else None
        if r is None:
            raise HTTPException(status_code=404)
        notice = poll_research(r) if r["status"] == "running" else ""
        r = db.research(rid)
        done = r["status"] == "done"
        sources = [{"url": _safe_url(u), "title": ti} for u, ti in json.loads(r["sources"])] if done else []
        public = settings.ldr_public_url.strip().rstrip("/")
        return page(
            request,
            "research.html",
            r=r,
            report_html=Markup(render(r["report"])) if done else "",  # mdlite output is the only trusted markup
            sources=sources,
            service_url=f"{public}/results/{quote(r['remote_id'], safe='')}" if _safe_url(public) and r["remote_id"] else "",
            notice=notice,
            refresh=r["status"] == "running",
        )
