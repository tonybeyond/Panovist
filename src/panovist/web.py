"""The web application: login, daily scheduler and shared context; the pages live in ``routes``."""

from __future__ import annotations

import asyncio
import hmac
import logging
import re
import secrets
import threading
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.middleware.sessions import SessionMiddleware

from . import __version__
from .config import Settings
from .context import Context
from .coverage import Coverer, build_coverer
from .db import Database
from .deepresearch import DeepResearch
from .gdelt import CHECK_EVERY, Collector
from .llm import LLM, LLMError
from .pipeline import LANGUAGES, build, connect
from .routes import briefings, evidence, preferences, world
from .schedule import last_slot, purge_before, run_due, schedule_state, tally
from .searx import Searx
from .texts import TEXT
from .titles import Titles
from .verify import Verifier, build_verifier
from .views import counted, hue, long_date, squash
from .world import Filters, World

log = logging.getLogger("panovist")
HERE = Path(__file__).parent
RETRY_AFTER = 30 * 60
SESSION_DAYS = 7
MODELS_TTL = 60  # seconds a list of models is reused
MODELS_RETRY = 10  # seconds a failed listing is remembered
MODELS_TIMEOUT = 4.0


def now() -> float:
    return time.time()


def create_app(
    settings: Settings,
    verifier_factory: Callable[[Database], Verifier] | None = None,
    research_client: DeepResearch | None = None,
    coverer_factory: Callable[[Database], Coverer] | None = None,
    models_provider: Callable[[], list[str]] | None = None,
    collector: Collector | None = None,
) -> FastAPI:
    commit = settings.commit.strip()[:12] if re.fullmatch(r"[0-9a-f]{7,40}", settings.commit.strip()) else ""
    release = f"{__version__} ({commit})" if commit else __version__
    db = Database(settings.db_path)
    templates = Jinja2Templates(directory=HERE / "templates")
    text = TEXT.get(settings.language, TEXT["en"])
    tz = ZoneInfo(settings.timezone)
    templates.env.filters["longdate"] = lambda day: long_date(day, settings.language)
    templates.env.filters["clock"] = lambda ts: datetime.fromtimestamp(ts, tz).strftime("%H:%M") if ts else ""
    templates.env.filters["moment"] = lambda ts: datetime.fromtimestamp(ts, tz).strftime(text["moment"])
    templates.env.filters["hue"] = hue
    templates.env.filters["squash"] = squash
    templates.env.filters["count"] = lambda n, key: counted(n, key, text, settings.language)
    run_lock = threading.Lock()
    searx = Searx(settings.searxng_url, min_interval=settings.searx_min_interval) if settings.verify_enabled else None
    research = research_client
    if research is None and settings.research_enabled:
        research = DeepResearch(settings.ldr_url, settings.ldr_user, settings.research_password)
    state = {"last_error": "", "last_attempt": 0.0, "purged": ""}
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

    _and = " et " if settings.language == "fr" else " and "
    _slots = [f"{h} h" if settings.language == "fr" else f"{h}:00" for h in settings.schedule_hours]
    hours_text = _slots[0] if len(_slots) == 1 else ", ".join(_slots[:-1]) + _and + _slots[-1]

    def today() -> str:
        return datetime.now(tz).date().isoformat()

    models_cache: dict = {"at": 0.0, "models": None, "error": ""}
    models_lock = threading.Lock()

    def fetch_models() -> list[str]:
        llm = LLM(
            settings.llm_api, settings.llm_url, settings.llm_model, settings.embed_model,
            api_key=settings.llm_key, timeout=MODELS_TIMEOUT,
        )
        try:
            return llm.models()
        finally:
            llm.close()

    def list_models(fresh: bool = False) -> tuple[list[str] | None, str]:
        """Models the server offers (None and a reason when it cannot be asked), cached for MODELS_TTL seconds."""
        with models_lock:
            t = now()
            ttl = MODELS_TTL if models_cache["models"] is not None else MODELS_RETRY
            if fresh or models_cache["at"] == 0.0 or t - models_cache["at"] >= ttl:
                try:
                    models_cache.update(models=(models_provider or fetch_models)(), error="")
                except LLMError as exc:
                    models_cache.update(models=None, error=str(exc))
                models_cache["at"] = t
            return models_cache["models"], models_cache["error"]

    def chosen_model() -> str:
        return db.get_setting("llm_model")

    def run_day(day: str, categories: list[str] | None = None) -> None:
        if not run_lock.acquire(blocking=False):
            return
        try:
            state["last_attempt"] = time.time()
            began = time.monotonic()
            briefer = build(settings, db)
            todo = categories or briefer.categories()
            log.info("run for %s started: %s", day, ", ".join(todo) or "no category")
            statuses = [briefer.run(day, category) for category in todo]
            log.info("run for %s finished in %.0f s: %s", day, time.monotonic() - began, tally(statuses))
            state["last_error"] = ""
        except Exception as exc:
            log.exception("run for %s failed", day)
            state["last_error"] = f"{type(exc).__name__}: {exc}"[:500]
        finally:
            run_lock.release()

    def purged(day: str) -> bool:
        return day < purge_before(datetime.now(tz).date(), settings.retention_days)

    def purge() -> None:
        """Once a day, drop the texts that are past the retention. Never while something is being written."""
        day = today()
        if state["purged"] == day or not settings.retention_days or not run_lock.acquire(blocking=False):
            return
        try:
            state["purged"] = day  # set first: a purge that fails is tried again the next day, not every minute
            emptied = db.purge_articles(purge_before(date.fromisoformat(day), settings.retention_days))
            freed = db.compact()
            if emptied or freed:
                log.info("purge: %d articles emptied, %.1f MB given back", emptied, freed / 1e6)
        finally:
            run_lock.release()

    async def scheduler() -> None:
        while True:
            try:
                now = datetime.now(tz)
                started = [b["started_at"] for b in db.briefings_for(now.date().isoformat())]
                due = run_due(now, settings.schedule_hours, max(started) if started else None)
                if due and not run_lock.locked() and time.time() - state["last_attempt"] > RETRY_AFTER:
                    log.info("scheduled run due at %s", now.strftime("%H:%M"))
                    await asyncio.to_thread(run_day, now.date().isoformat())
                await asyncio.to_thread(purge)
            except Exception:
                log.exception("scheduler tick failed")
            await asyncio.sleep(60)

    events_page = World(db, lambda: now()) if settings.gdelt else None
    titles = None
    if events_page and settings.language != "en":  # nearly all of them are in English already
        language = LANGUAGES.get(settings.language, settings.language)
        titles = Titles(db, settings.language, language, events_page.atlas.countries, lambda: connect(settings, db), lambda: now())

    def prepare_titles() -> None:
        """Have the titles of the page translated before someone opens it; the other views are done when asked for."""
        try:
            titles.read([s["title"] for s in events_page.view(Filters())["stories"]])
        except Exception:
            log.exception("titles of the world page not prepared")

    if collector is None and settings.scheduler and settings.gdelt:
        collector = Collector(settings, db)

    async def collect() -> None:
        """World events, in a task of their own: a slow or failing GDELT never holds up the briefings."""
        while True:
            await asyncio.to_thread(collector.check)
            if titles:
                await asyncio.to_thread(prepare_titles)
            await asyncio.sleep(CHECK_EVERY)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        task = asyncio.create_task(scheduler()) if settings.scheduler else None
        if task:
            log.info("scheduler on: runs at %s h (%s)", ", ".join(map(str, settings.schedule_hours)), settings.timezone)
        else:
            log.info("scheduler off")
        events = asyncio.create_task(collect()) if collector else None
        yield
        if task:
            task.cancel()
        if events:
            collector.stop()
            events.cancel()
        if titles:
            titles.close()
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
            "version": release,
            "busy": run_lock.locked(),
            "last_error": state["last_error"],
            "verify_on": settings.verify_enabled,
            "coverage_on": settings.verify_enabled,
            "research_on": settings.research_enabled,
            "world_on": settings.gdelt,
            "hours": hours_text,
            "show_settings": name != "login.html",
        }
        return templates.TemplateResponse(request, name, base | context)

    @app.get("/health")
    def health():
        return {"status": "ok", "version": __version__, "commit": commit}

    @app.get("/health/briefings")
    def health_briefings():
        """For a probe: 503 when the latest scheduled run did not start or left a failed briefing. No login."""
        if not settings.scheduler:
            return {"status": "off"}
        now = datetime.now(tz)
        slot = last_slot(now, settings.schedule_hours)
        rows = db.briefings_for(slot.date().isoformat())
        started = max((b["started_at"] for b in rows), default=None)
        failed = sum(b["status"] == "failed" for b in rows)
        status = schedule_state(now, slot, started, failed)
        body = {
            "status": status,
            "slot": slot.isoformat(timespec="minutes"),
            "last_started": datetime.fromtimestamp(started, tz).isoformat(timespec="minutes") if started else None,
            "briefings": len(rows),
            "failed": int(failed),
        }
        return JSONResponse(body, status_code=200 if status == "ok" else 503)

    @app.get("/health/gdelt")
    def health_gdelt():
        """For a probe: 503 when no world events came in for two hours. Says nothing about the briefings. No login."""
        if collector is None:
            return {"status": "off"}
        body = collector.status()
        return JSONResponse(body, status_code=503 if body["status"] == "late" else 200)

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

    def researched(queries: list[str]) -> dict[str, int]:
        return db.latest_researches(queries) if settings.research_enabled else {}

    ctx = Context(
        settings=settings,
        db=db,
        text=text,
        run_lock=run_lock,
        research=research,
        guard=guard,
        check_csrf=check_csrf,
        page=page,
        today=today,
        now=lambda: now(),
        list_models=list_models,
        chosen_model=chosen_model,
        run_day=run_day,
        build=lambda *args: build(*args),
        make_verifier=verifier_factory or (lambda d: build_verifier(settings, d, searx)),
        make_coverer=coverer_factory or (lambda d: build_coverer(settings, d, searx)),
        researched=researched,
        world=events_page,
        titles=titles,
        purged=purged,
    )
    for area in (briefings, preferences, evidence, world):
        area.register(app, ctx)
    return app
