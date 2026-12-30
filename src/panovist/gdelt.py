"""World events from GDELT 2.0: every 15 minutes a file of events is published; the conflicts are kept.

The collector has its own task and its own failures: nothing here is needed to write a briefing. Events carry no
title and no text, only a place, two actors, an event code, scores and the address of an article.

Format: https://data.gdeltproject.org/documentation/GDELT-Event_Codebook-V2.0.pdf (61 fixed columns, no header).
"""

from __future__ import annotations

import io
import logging
import math
import re
import shutil
import threading
import time
import zipfile
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone

import httpx

from .config import Settings
from .db import Database

log = logging.getLogger("panovist")

BASE = "https://data.gdeltproject.org/gdeltv2/"  # http:// only answers with a redirect
STEP = 15 * 60  # seconds between two files
CHECK_EVERY = 5 * 60
CATCH_UP = 24 * 3600  # how far back missed files are fetched after a stop
BATCH = 12  # files per check, newest first, so that catching up stays gentle on the server
PAUSE = 1.0  # seconds between two downloads
GIVE_UP = 3600  # a file still absent this long after its time was never published
LATE_AFTER = 2 * 3600
STARTING = 15 * 60
MAX_ZIP = 10_000_000  # usually under 100 KB
MAX_CSV = 100_000_000
MIN_FREE_DISK = 300_000_000  # collecting must never fill the disk the briefings need
COLUMNS = 61
CONFLICT = (3, 4)  # QuadClass: 1 verbal cooperation, 2 material cooperation, 3 verbal conflict, 4 material conflict
MAX_GOLDSTEIN = -3.0

# GDELT locates events with FIPS 10-4 country codes, which often mean another country in ISO 3166-1 (CH is China,
# AU is Austria). A code that is not listed (oceans, abolished countries) gives no country rather than a wrong one.
FIPS_TO_ISO = {
    "AA": "AW", "AC": "AG", "AE": "AE", "AF": "AF", "AG": "DZ", "AJ": "AZ", "AL": "AL", "AM": "AM", "AN": "AD", "AO": "AO",
    "AQ": "AS", "AR": "AR", "AS": "AU", "AU": "AT", "AV": "AI", "AY": "AQ", "BA": "BH", "BB": "BB", "BC": "BW", "BD": "BM",
    "BE": "BE", "BF": "BS", "BG": "BD", "BH": "BZ", "BK": "BA", "BL": "BO", "BM": "MM", "BN": "BJ", "BO": "BY", "BP": "SB",
    "BR": "BR", "BT": "BT", "BU": "BG", "BV": "BV", "BX": "BN", "BY": "BI", "CA": "CA", "CB": "KH", "CD": "TD", "CE": "LK",
    "CF": "CG", "CG": "CD", "CH": "CN", "CI": "CL", "CJ": "KY", "CK": "CC", "CM": "CM", "CN": "KM", "CO": "CO", "CQ": "MP",
    "CS": "CR", "CT": "CF", "CU": "CU", "CV": "CV", "CW": "CK", "CY": "CY", "DA": "DK", "DJ": "DJ", "DO": "DM", "DR": "DO",
    "EC": "EC", "EG": "EG", "EI": "IE", "EK": "GQ", "EN": "EE", "ER": "ER", "ES": "SV", "ET": "ET", "EZ": "CZ", "FG": "GF",
    "FI": "FI", "FJ": "FJ", "FK": "FK", "FM": "FM", "FO": "FO", "FP": "PF", "FR": "FR", "FS": "TF", "GA": "GM", "GB": "GA",
    "GG": "GE", "GH": "GH", "GI": "GI", "GJ": "GD", "GK": "GG", "GL": "GL", "GM": "DE", "GP": "GP", "GQ": "GU", "GR": "GR",
    "GT": "GT", "GV": "GN", "GY": "GY", "GZ": "PS", "HA": "HT", "HK": "HK", "HM": "HM", "HO": "HN", "HR": "HR", "HU": "HU",
    "IC": "IS", "ID": "ID", "IM": "IM", "IN": "IN", "IO": "IO", "IR": "IR", "IS": "IL", "IT": "IT", "IV": "CI", "IZ": "IQ",
    "JA": "JP", "JE": "JE", "JM": "JM", "JN": "SJ", "JO": "JO", "KE": "KE", "KG": "KG", "KN": "KP", "KR": "KI", "KS": "KR",
    "KT": "CX", "KU": "KW", "KV": "XK", "KZ": "KZ", "LA": "LA", "LE": "LB", "LG": "LV", "LH": "LT", "LI": "LR", "LO": "SK",
    "LS": "LI", "LT": "LS", "LU": "LU", "LY": "LY", "MA": "MG", "MB": "MQ", "MC": "MO", "MD": "MD", "MF": "YT", "MG": "MN",
    "MH": "MS", "MI": "MW", "MJ": "ME", "MK": "MK", "ML": "ML", "MN": "MC", "MO": "MA", "MP": "MU", "MR": "MR", "MT": "MT",
    "MU": "OM", "MV": "MV", "MX": "MX", "MY": "MY", "MZ": "MZ", "NC": "NC", "NE": "NU", "NF": "NF", "NG": "NE", "NH": "VU",
    "NI": "NG", "NL": "NL", "NN": "SX", "NO": "NO", "NP": "NP", "NR": "NR", "NS": "SR", "NU": "NI", "NZ": "NZ", "OD": "SS",
    "PA": "PY", "PC": "PN", "PE": "PE", "PK": "PK", "PL": "PL", "PM": "PA", "PO": "PT", "PP": "PG", "PS": "PW", "PU": "GW",
    "QA": "QA", "RB": "RS", "RE": "RE", "RI": "RS", "RM": "MH", "RN": "MF", "RO": "RO", "RP": "PH", "RQ": "PR", "RS": "RU",
    "RW": "RW", "SA": "SA", "SB": "PM", "SC": "KN", "SE": "SC", "SF": "ZA", "SG": "SN", "SH": "SH", "SI": "SI", "SL": "SL",
    "SM": "SM", "SN": "SG", "SO": "SO", "SP": "ES", "ST": "LC", "SU": "SD", "SV": "SJ", "SW": "SE", "SX": "GS", "SY": "SY",
    "SZ": "CH", "TB": "BL", "TD": "TT", "TH": "TH", "TI": "TJ", "TK": "TC", "TL": "TK", "TN": "TO", "TO": "TG", "TP": "ST",
    "TS": "TN", "TT": "TL", "TU": "TR", "TV": "TV", "TW": "TW", "TX": "TM", "TZ": "TZ", "UC": "CW", "UG": "UG", "UK": "GB",
    "UP": "UA", "US": "US", "UV": "BF", "UY": "UY", "UZ": "UZ", "VC": "VC", "VE": "VE", "VI": "VG", "VM": "VN", "VQ": "VI",
    "VT": "VA", "WA": "NA", "WE": "PS", "WF": "WF", "WI": "EH", "WS": "WS", "WZ": "SZ", "YM": "YE", "ZA": "ZM", "ZI": "ZW",
}


class GdeltError(RuntimeError):
    """GDELT cannot be read for now; the next check tries again."""


class BadFile(ValueError):
    """This file cannot be read, now or later."""


@dataclass(frozen=True, slots=True)
class Event:
    id: int
    day: str  # when it happened according to GDELT, YYYY-MM-DD; may be long before the article
    actor1: str
    actor2: str
    code: str  # CAMEO event code
    quad: int
    goldstein: float  # -10 (most conflictual) to 10: weight of that type of event, not its casualties
    tone: float  # of the article, negative when gloomy
    mentions: int
    sources: int
    articles: int
    geo_type: int  # 1 country, 2 US state, 3 US city, 4 city, 5 state or province, 0 unknown
    place: str
    country: str  # ISO 3166-1 alpha-2, or ""
    lat: float | None
    lon: float | None
    url: str


def _count(raw: str) -> int:
    value = int(raw)
    if not 0 <= value < 2**53:
        raise ValueError("count out of range")
    return value


def _number(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError("not a finite number")
    return value


def _position(lat: str, lon: str) -> tuple[float | None, float | None]:
    """Coordinates, or none when they are absent, impossible, or the 0,0 of a failed lookup."""
    if not lat.strip() or not lon.strip():
        return None, None
    x, y = _number(lat), _number(lon)
    if abs(x) > 90 or abs(y) > 180 or (x == 0 and y == 0):
        return None, None
    return x, y


def _event(c: list[str]) -> Event:
    lat, lon = _position(c[56], c[57])
    return Event(
        id=_count(c[0]),
        day=datetime.strptime(c[1], "%Y%m%d").date().isoformat(),
        actor1=c[6][:100],
        actor2=c[16][:100],
        code=c[26][:4],
        quad=_count(c[29]),
        goldstein=_number(c[30]),
        tone=_number(c[34]),
        mentions=_count(c[31]),
        sources=_count(c[32]),
        articles=_count(c[33]),
        geo_type=_count(c[51] or "0"),
        place=c[52][:200],
        country=FIPS_TO_ISO.get(c[53].strip().upper(), ""),
        lat=lat,
        lon=lon,
        url=c[60].strip() if c[60].startswith(("http://", "https://")) and len(c[60]) <= 2000 else "",
    )


def parse_export(text: str) -> list[Event]:
    """The conflicts of an export file. A malformed row is skipped; BadFile when most of them are."""
    lines = [line for line in text.split("\n") if line.strip()]
    out, bad = [], 0
    for line in lines:
        columns = line.rstrip("\r").split("\t")
        try:
            if len(columns) != COLUMNS:
                raise ValueError("wrong number of columns")
            event = _event(columns)
        except ValueError:
            bad += 1
            continue
        if event.quad in CONFLICT and event.goldstein <= MAX_GOLDSTEIN:
            out.append(event)
    if bad * 2 > len(lines):
        raise BadFile(f"{bad} of {len(lines)} rows cannot be read: has the format changed?")
    return out


def unpack(data: bytes) -> str:
    """The text of the single file of an export archive."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            names = archive.namelist()
            if len(names) != 1:
                raise BadFile(f"{len(names)} files in the archive")
            with archive.open(names[0]) as f:
                raw = f.read(MAX_CSV + 1)
    except (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError, RuntimeError) as exc:
        raise BadFile(f"unreadable archive: {exc}") from exc
    if len(raw) > MAX_CSV:
        raise BadFile("the file is too large")
    return raw.decode("utf-8", "replace")


def latest_slot(lastupdate: str) -> int | None:
    """Time (unix seconds) of the newest export named in ``lastupdate.txt``. Only its date is trusted, not its URL."""
    m = re.search(r"/(\d{14})\.export\.CSV\.zip\s*$", lastupdate, re.M)
    if not m:
        return None
    try:
        return int(datetime.strptime(m.group(1), "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc).timestamp())
    except ValueError:
        return None


def export_url(slot: int) -> str:
    return f"{BASE}{datetime.fromtimestamp(slot, timezone.utc):%Y%m%d%H%M%S}.export.CSV.zip"


class Collector:
    def __init__(
        self,
        settings: Settings,
        db: Database,
        client: httpx.Client | None = None,
        now: Callable[[], float] = time.time,
        pause: float = PAUSE,
    ):
        self.s = settings
        self.db = db
        self._client = client or httpx.Client(
            timeout=30.0, follow_redirects=False, trust_env=False, headers={"User-Agent": settings.user_agent}
        )
        self._now = now
        self._pause = pause
        self._stop = threading.Event()
        self._began = now()
        self.error = ""  # why the last check failed, or ""

    def stop(self) -> None:
        """Ask a check under way to end after the current file."""
        self._stop.set()

    def check(self) -> None:
        """Fetch what is new. Never raises: a failure is logged once, kept in ``error``, and tried again next time."""
        try:
            files, events = self._check()
        except Exception as exc:
            if self._stop.is_set():
                return  # the application is closing under this check
            message = str(exc) if isinstance(exc, GdeltError) else f"{type(exc).__name__}: {exc}"
            if not self.error:
                log.warning("gdelt: %s; trying again every %d min", message, CHECK_EVERY // 60)
            self.error = message[:300]
            return
        if self.error:
            log.info("gdelt: working again")
            self.error = ""
        if files:
            log.info("gdelt: %d file(s) read, %d conflict events", files, events)

    def _check(self) -> tuple[int, int]:
        if shutil.disk_usage(self.s.data_dir).free < MIN_FREE_DISK:
            raise GdeltError("not enough free disk space, nothing is collected")
        latest = latest_slot((self._get(BASE + "lastupdate.txt", 100_000) or b"").decode("utf-8", "replace"))
        if latest is None or latest > self._now() + 3600:
            raise GdeltError("lastupdate.txt does not name a usable file")
        keep = int(self._now()) - self.s.gdelt_days * 86400
        since = max(latest - CATCH_UP, keep)  # were GDELT frozen for weeks, its files would be purged and fetched again
        seen = self.db.gdelt_slots(since)
        todo = [slot for slot in range(latest, since, -STEP) if slot not in seen]
        files = events = 0
        for slot in todo[:BATCH]:
            if self._stop.wait(self._pause):
                break
            data = self._get(export_url(slot), MAX_ZIP)
            if data is None:
                if self._now() - slot > GIVE_UP:
                    self.db.add_gdelt(slot, [], "missing")
                continue
            try:
                found = parse_export(unpack(data))
            except BadFile as exc:
                log.warning("gdelt: %s skipped: %s", export_url(slot).rsplit("/", 1)[1], exc)
                self.db.add_gdelt(slot, [], "bad")
                continue
            self.db.add_gdelt(slot, found)
            files += 1
            events += len(found)
        self.db.purge_gdelt(keep)
        return files, events

    def _get(self, url: str, limit: int) -> bytes | None:
        """Body of ``url``, None when it does not exist."""
        try:
            with self._client.stream("GET", url) as r:
                if r.status_code == 404:
                    return None
                if r.status_code != 200:
                    raise GdeltError(f"GDELT answered HTTP {r.status_code}")
                body = b""
                for chunk in r.iter_bytes():
                    body += chunk
                    if len(body) > limit:
                        raise GdeltError("GDELT sent a file that is too large")
                return body
        except httpx.HTTPError as exc:
            raise GdeltError(f"GDELT cannot be reached ({type(exc).__name__})") from exc

    def status(self) -> dict:
        """For a probe: ``ok``, ``starting`` (nothing recent yet, just started) or ``late``."""
        t, latest = self._now(), self.db.gdelt_latest()
        if latest is not None and t - latest <= LATE_AFTER:
            state = "ok"
        else:
            state = "starting" if t - self._began < STARTING else "late"
        shown = datetime.fromtimestamp(latest, timezone.utc).isoformat(timespec="minutes") if latest is not None else None
        return {"status": state, "latest": shown, "failing": bool(self.error)}
