"""Command line: ``panovist serve``, ``panovist run``, ``panovist categories``, ``panovist check``."""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

from .config import Settings
from .db import Database
from .pipeline import build


def today(settings: Settings) -> str:
    return datetime.now(ZoneInfo(settings.timezone)).date().isoformat()


def check(settings: Settings, limit: int = 12) -> int:
    """Render the home page and the pages it links to, in this process: no network, no password, nothing written.

    Meant to run right after a deployment (``docker compose exec panovist panovist check``). The app is built with
    the login off and is never started, so the scheduler does not run. Returns 1 when a page does not render.
    """
    import asyncio
    import re

    import httpx

    from .web import create_app

    app = create_app(settings.model_copy(update={"auth": "none", "scheduler": False}))

    async def render() -> int:
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        paths, seen, failed = ["/health", "/"], set(), 0
        async with httpx.AsyncClient(transport=transport, base_url="http://check", follow_redirects=True) as client:
            while paths:
                path = paths.pop(0)
                if path in seen:
                    continue
                seen.add(path)
                response = await client.get(path)
                ok = response.status_code == 200 and (path == "/health" or "</html>" in response.text)
                failed += not ok
                print(f"{'ok  ' if ok else 'FAIL'} {response.status_code} {path}")
                if path == "/" and ok:
                    links = re.findall(r'href="(/d/[^"#]+)"', response.text)
                    paths += list(dict.fromkeys(links))[:limit]
        return failed

    failed = asyncio.run(render())
    print(f"commit: {settings.commit.strip() or 'unknown'}")
    print(f"schedule: {', '.join(map(str, settings.schedule_hours))} h ({settings.timezone})")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="panovist", description="Daily cited briefings from FreshRSS categories.")
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="run the web UI and the daily scheduler")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=8080)
    run = sub.add_parser("run", help="build today's briefings now")
    run.add_argument("--category", action="append", help="only this category (repeatable)")
    run.add_argument("--day", help="day label, YYYY-MM-DD (default: today)")
    run.add_argument("--model", help="chat model for this run only (default: the model chosen in the web UI)")
    sub.add_parser("categories", help="list the FreshRSS categories that would get a briefing")
    sub.add_parser("check", help="render the pages in-process, read-only and without the password; exit 1 if one fails")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = Settings()
    problems = settings.problems()
    if args.command != "serve":
        problems = [p for p in problems if "PANOVIST_PASSWORD" not in p]
    if problems:
        for p in problems:
            print("configuration:", p, file=sys.stderr)
        return 2

    if args.command == "serve":
        import uvicorn

        from .web import create_app

        uvicorn.run(create_app(settings), host=args.host, port=args.port, log_level="info")
        return 0

    if args.command == "check":
        return check(settings)

    db = Database(settings.db_path)
    briefer = build(settings, db, getattr(args, "model", None))
    if args.command == "categories":
        for c in briefer.categories():
            print(c)
        return 0

    day = args.day or today(settings)
    failed = 0
    for category in args.category or briefer.categories():
        status = briefer.run(day, category)
        row = db.briefing(day, category)
        print(
            f"{category}: {status} — {row['n_articles']} articles, {row['n_clusters']} groups, "
            f"{row['llm_calls']} LLM calls, {row['tokens_in']}+{row['tokens_out']} tokens"
            + (f" — {row['error']}" if row["error"] else "")
        )
        failed += status == "failed"
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
