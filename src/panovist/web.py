"""Web UI: server-rendered pages, single-user login, daily scheduler."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import re
import secrets
import threading
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.middleware.sessions import SessionMiddleware

from . import __version__
from .config import Settings
from .db import Database
from .pipeline import build
from .searx import Searx
from .verify import Verifier, build_verifier

log = logging.getLogger("panovist")
HERE = Path(__file__).parent
DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
RETRY_AFTER = 30 * 60
SESSION_DAYS = 7

TEXT = {
    "fr": {
        "title": "Briefing",
        "login": "Connexion",
        "password": "Mot de passe",
        "enter": "Entrer",
        "bad_password": "Mot de passe incorrect.",
        "too_many": "Trop d'essais. Réessayez dans une minute.",
        "logout": "Déconnexion",
        "run": "Générer maintenant",
        "rerun": "Régénérer",
        "running": "En cours",
        "failed": "Échec",
        "empty": "Rien de nouveau",
        "no_briefing": "Aucun briefing pour ce jour.",
        "articles": "articles",
        "groups": "groupes",
        "stories": "sujets",
        "why": "À retenir",
        "sources": "Sources",
        "more": "Autres articles du même sujet",
        "flagged": "chiffre non retrouvé dans la source citée",
        "days": "Jours précédents",
        "all": "Toutes les catégories",
        "footer": "Résumés générés automatiquement à partir des articles cités. Vérifiez à la source.",
        "cost": "appels au modèle",
        "tokens": "jetons",
        "last_error": "Dernière erreur",
        "verify": "Vérifier",
        "verify_view": "Preuves",
        "verify_title": "Vérification",
        "verify_article": "Article vérifié",
        "verify_disclaimer": "Cette page montre ce que disent d'autres sources. Elle n'établit pas ce qui est vrai.",
        "verify_busy": "Une vérification est déjà en cours. Réessayez dans un instant.",
        "verify_degraded": "La couverture de la recherche était incomplète",
        "verify_engines": "moteurs sans réponse",
        "verify_failed_search": "recherche en échec ou sans résultat pour au moins une affirmation",
        "verify_in_article": "Dans l'article",
        "verify_supports": "Confirment",
        "verify_contradicts": "Contredisent",
        "verify_none": "Aucune source pertinente trouvée.",
        "verify_same_origin": "même origine que d'autres résultats",
        "verify_snippet": "extrait de recherche seulement",
        "verify_irrelevant": "résultats sans rapport avec l'affirmation",
        "verify_origins": "origines indépendantes",
        "st_corroborated": "Corroborée",
        "st_single_source": "Source unique",
        "st_contested": "Contestée",
        "st_unverified": "Non vérifiée",
    },
    "en": {
        "title": "Briefing",
        "login": "Sign in",
        "password": "Password",
        "enter": "Enter",
        "bad_password": "Wrong password.",
        "too_many": "Too many attempts. Try again in a minute.",
        "logout": "Sign out",
        "run": "Generate now",
        "rerun": "Regenerate",
        "running": "Running",
        "failed": "Failed",
        "empty": "Nothing new",
        "no_briefing": "No briefing for this day.",
        "articles": "articles",
        "groups": "groups",
        "stories": "stories",
        "why": "Why it matters",
        "sources": "Sources",
        "more": "Other articles on this story",
        "flagged": "figure not found in the cited source",
        "days": "Earlier days",
        "all": "All categories",
        "footer": "Summaries are generated automatically from the cited articles. Check the source.",
        "cost": "model calls",
        "tokens": "tokens",
        "last_error": "Last error",
        "verify": "Verify",
        "verify_view": "Evidence",
        "verify_title": "Verification",
        "verify_article": "Verified article",
        "verify_disclaimer": "This page shows what other sources say. It does not establish what is true.",
        "verify_busy": "A verification is already running. Try again in a moment.",
        "verify_degraded": "Search coverage was incomplete",
        "verify_engines": "engines not responding",
        "verify_failed_search": "search failed or returned nothing for at least one claim",
        "verify_in_article": "In the article",
        "verify_supports": "Supports",
        "verify_contradicts": "Contradicts",
        "verify_none": "No relevant source found.",
        "verify_same_origin": "same origin as other results",
        "verify_snippet": "search snippet only",
        "verify_irrelevant": "results unrelated to the claim",
        "verify_origins": "independent origins",
        "st_corroborated": "Corroborated",
        "st_single_source": "Single source",
        "st_contested": "Contested",
        "st_unverified": "Unverified",
    },
}


def _safe_url(url: str) -> str:
    return url if url.startswith(("http://", "https://")) else ""


def story_view(story, articles: dict, latest: dict[str, int] | None = None) -> dict:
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
        "rank": story["rank"],
        "headline": story["headline"],
        "why": story["why"],
        "sentences": sentences,
        "cited": cited,
        "others": others,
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


def create_app(settings: Settings, verifier_factory: Callable[[Database], Verifier] | None = None) -> FastAPI:
    db = Database(settings.db_path)
    templates = Jinja2Templates(directory=HERE / "templates")
    text = TEXT.get(settings.language, TEXT["en"])
    tz = ZoneInfo(settings.timezone)
    run_lock = threading.Lock()
    verify_lock = threading.Lock()
    searx = Searx(settings.searxng_url, min_interval=settings.searx_min_interval) if settings.verify_enabled else None
    state = {"last_error": "", "last_attempt": 0.0}
    failures: dict[str, list[float]] = {}
    failures_lock = threading.Lock()
    # Sessions carry this value; changing it (logout) invalidates every cookie issued before.
    epoch_path = settings.data_dir / "session_epoch"

    def new_epoch() -> str:
        value = secrets.token_urlsafe(16)
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        epoch_path.write_text(value, encoding="utf-8")
        epoch_path.chmod(0o600)
        return value

    state["epoch"] = epoch_path.read_text(encoding="utf-8").strip() if epoch_path.exists() else new_epoch()

    def signed_in(request: Request) -> bool:
        mine = request.session.get("epoch", "")
        return bool(request.session.get("user")) and bool(mine) and hmac.compare_digest(mine, state["epoch"])

    def today() -> str:
        return datetime.now(tz).date().isoformat()

    def run_day(day: str, categories: list[str] | None = None) -> None:
        if not run_lock.acquire(blocking=False):
            return
        try:
            state["last_attempt"] = time.time()
            briefer = build(settings, db)
            for category in categories or briefer.categories():
                briefer.run(day, category)
            state["last_error"] = ""
        except Exception as exc:
            log.exception("run for %s failed", day)
            state["last_error"] = f"{type(exc).__name__}: {exc}"[:500]
        finally:
            run_lock.release()

    async def scheduler() -> None:
        while True:
            try:
                now = datetime.now(tz)
                due = now.hour >= settings.schedule_hour and not db.briefings_for(now.date().isoformat())
                if due and not run_lock.locked() and time.time() - state["last_attempt"] > RETRY_AFTER:
                    await asyncio.to_thread(run_day, now.date().isoformat())
            except Exception:
                log.exception("scheduler tick failed")
            await asyncio.sleep(60)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        task = asyncio.create_task(scheduler()) if settings.scheduler else None
        yield
        if task:
            task.cancel()
        db.close()

    app = FastAPI(title="Panovist", version=__version__, docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.add_middleware(SessionMiddleware, secret_key=settings.session_secret(), same_site="lax", max_age=SESSION_DAYS * 86400)
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = "default-src 'self'; frame-ancestors 'none'; base-uri 'none'"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    def guard(request: Request) -> None:
        if settings.auth == "password" and not signed_in(request):
            raise HTTPException(status_code=303, headers={"Location": "/login"})

    def csrf(request: Request) -> str:
        if "csrf" not in request.session:
            request.session["csrf"] = secrets.token_urlsafe(24)
        return request.session["csrf"]

    def check_csrf(request: Request, token: str) -> None:
        expected = request.session.get("csrf", "")
        if not expected or not hmac.compare_digest(token, expected):
            raise HTTPException(status_code=403, detail="bad CSRF token")

    def page(request: Request, name: str, **context) -> HTMLResponse:
        base = {
            "t": text,
            "lang": settings.language,
            "csrf": csrf(request),
            "auth": settings.auth == "password",
            "version": __version__,
            "busy": run_lock.locked(),
            "last_error": state["last_error"],
            "verify_on": settings.verify_enabled,
        }
        return templates.TemplateResponse(request, name, base | context)

    @app.get("/health")
    def health():
        return {"status": "ok", "version": __version__}

    @app.get("/login", response_class=HTMLResponse)
    def login_form(request: Request):
        if settings.auth != "password" or signed_in(request):
            return RedirectResponse("/", status_code=303)
        return page(request, "login.html", error="")

    @app.post("/login", response_class=HTMLResponse)
    def login(request: Request, password: str = Form("")):
        if settings.auth != "password":
            return RedirectResponse("/", status_code=303)
        ip = request.client.host if request.client else "?"
        ok = hmac.compare_digest(password.encode(), settings.ui_password.encode())
        with failures_lock:
            recent = [t for t in failures.get(ip, []) if time.time() - t < 60]
            blocked = len(recent) >= 5
            if blocked:
                failures[ip] = recent
            elif ok:
                failures.pop(ip, None)
            else:
                failures[ip] = recent + [time.time()]
        if blocked:
            return page(request, "login.html", error=text["too_many"])
        if ok:
            request.session.clear()
            request.session["user"] = "owner"
            request.session["epoch"] = state["epoch"]
            return RedirectResponse("/", status_code=303)
        return page(request, "login.html", error=text["bad_password"])

    @app.post("/logout")
    def logout(request: Request, token: str = Form("")):
        check_csrf(request, token)
        request.session.clear()
        state["epoch"] = new_epoch()  # a copied cookie stops working too
        return RedirectResponse("/login", status_code=303)

    @app.get("/")
    def home(request: Request):
        guard(request)
        days = db.days(1)
        return RedirectResponse(f"/d/{days[0] if days else today()}", status_code=303)

    @app.get("/d/{day}", response_class=HTMLResponse)
    def day_page(request: Request, day: str):
        guard(request)
        if not DAY.fullmatch(day):
            raise HTTPException(status_code=404)
        cards = []
        for b in db.briefings_for(day):
            stories = db.stories(b["id"])
            cards.append({"b": b, "headlines": [s["headline"] for s in stories], "n": len(stories)})
        cards.sort(key=lambda c: (c["b"]["status"] not in ("running", "done", "failed"), c["b"]["category"].lower()))
        refresh = any(c["b"]["status"] == "running" for c in cards) or run_lock.locked()
        return page(request, "day.html", day=day, cards=cards, days=db.days(), today=today(), refresh=refresh)

    @app.get("/d/{day}/{category}", response_class=HTMLResponse)
    def briefing_page(request: Request, day: str, category: str):
        guard(request)
        b = db.briefing(day, category) if DAY.fullmatch(day) else None
        if b is None:
            raise HTTPException(status_code=404)
        stories = db.stories(b["id"])
        ids = {aid for s in stories for aid in json.loads(s["article_ids"])}
        articles = db.articles_by_id(sorted(ids))
        latest = {}
        if settings.verify_enabled:
            latest = {aid: v["id"] for aid in articles if (v := db.latest_verification(aid))}
        views = [story_view(s, articles, latest) for s in stories]
        return page(
            request, "briefing.html", day=day, b=b, stories=views, refresh=b["status"] == "running", today=today()
        )

    @app.post("/run")
    def run(request: Request, token: str = Form(""), day: str = Form(""), category: str = Form("")):
        guard(request)
        check_csrf(request, token)
        day = day if DAY.fullmatch(day) else today()
        threading.Thread(target=run_day, args=(day, [category] if category else None), daemon=True).start()
        time.sleep(0.3)  # let the first briefing row appear before the redirect
        return RedirectResponse(f"/d/{day}/{category}" if category and db.briefing(day, category) else f"/d/{day}", status_code=303)

    def run_verification(vid: int) -> None:
        try:
            (verifier_factory or (lambda d: build_verifier(settings, d, searx)))(db).run(vid)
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
        return page(
            request,
            "verification.html",
            v=v,
            article=article,
            article_url=_safe_url(article["url"]) if article else "",
            claims=evidence_view(db, vid) if v["status"] == "done" else [],
            engines=json.loads(v["engines_down"] or "[]"),
            refresh=v["status"] == "running",
        )

    return app
