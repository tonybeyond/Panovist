"""What the route modules share: settings, storage and the helpers bound to one application."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass

from .config import Settings
from .coverage import Coverer
from .db import Database
from .deepresearch import DeepResearch
from .pipeline import Briefer
from .titles import Titles
from .verify import Verifier
from .world import World


@dataclass(frozen=True)
class Context:
    settings: Settings
    db: Database
    text: dict[str, str]
    run_lock: threading.Lock  # held while briefings or a comparison are being written
    research: DeepResearch | None
    guard: Callable  # sends to the login page unless signed in
    check_csrf: Callable
    page: Callable  # renders a template with what every page needs
    today: Callable[[], str]
    now: Callable[[], float]
    list_models: Callable[..., tuple[list[str] | None, str]]
    chosen_model: Callable[[], str]
    run_day: Callable[..., None]
    build: Callable[..., Briefer]
    make_verifier: Callable[[Database], Verifier]
    make_coverer: Callable[[Database], Coverer]
    researched: Callable[[list[str]], dict[str, int]]
    world: World | None  # None when the world events are off
    titles: Titles | None  # None when their titles stay as they are, in English
    purged: Callable[[str], bool]  # whether the unused articles of a day have lost their text
