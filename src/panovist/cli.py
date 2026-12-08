"""Command line: ``panovist serve``, ``panovist run``, ``panovist categories``."""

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
