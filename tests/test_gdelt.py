"""World events: reading the files, catching up, and staying out of the way of the briefings."""

import io
import threading
import time
import zipfile
from datetime import datetime, timezone

import httpx
import pytest
from fastapi.testclient import TestClient

import panovist.gdelt as gdelt
from panovist.db import Database
from panovist.gdelt import FIPS_TO_ISO, STEP, BadFile, Collector, export_url, latest_slot, parse_export, unpack
from panovist.web import create_app
from test_web import make_settings

NOW = int(datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc).timestamp())


def row(eid=1, **kw) -> str:
    c = [""] * 61
    base = {0: str(eid), 1: "20261230", 6: "POLICE", 16: "CROWD", 26: "145", 27: "145", 28: "14", 29: "4", 30: "-7.5",
            31: "5", 32: "1", 33: "5", 34: "-2.5", 51: "4", 52: "Geneva, Genè, Switzerland", 53: "SZ", 56: "46.2",
            57: "6.15", 59: "20261230120000", 60: "https://news.test/a"}
    for i, v in (base | {int(k[1:]): v for k, v in kw.items()}).items():
        c[i] = v
    return "\t".join(c)


def zipped(text: str) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("x.export.CSV", text)
    return out.getvalue()


def lastupdate(slot: int) -> str:
    name = export_url(slot).replace("https:", "http:")
    return f"1 a {name}\n2 b {name.replace('export', 'mentions')}\n3 c {name.replace('export.CSV', 'gkg.csv')}\n"


class Server:
    """Stands in for GDELT: one conflict per file, unless told otherwise."""

    def __init__(self, latest=NOW):
        self.latest, self.special, self.down, self.asked = latest, {}, False, []

    def __call__(self, request):
        url = str(request.url)
        self.asked.append(url)
        if self.down:
            raise httpx.ConnectError("down")
        if url.endswith("lastupdate.txt"):
            return httpx.Response(200, text=lastupdate(self.latest))
        found = self.special.get(url)
        if found is not None:
            return found
        return httpx.Response(200, content=zipped(row(int(url.split("/")[-1][:14]))))


def make(tmp_path, server, clock=lambda: NOW, **kw):
    settings = make_settings(tmp_path, **kw)
    db = Database(settings.db_path)
    client = httpx.Client(transport=httpx.MockTransport(server))
    return Collector(settings, db, client, now=clock, pause=0), db


def count(db, table="gdelt_events") -> int:
    return db._q(f"SELECT COUNT(*) AS n FROM {table}")[0]["n"]


# --- reading a file --------------------------------------------------------------

def test_an_event_is_read_from_its_fixed_columns():
    (e,) = parse_export(row(7, _36="Moscow, Russia", _37="RS", _40="55.75", _41="37.6"))  # where the actor is: ignored
    assert (e.id, e.day, e.place, e.country, e.lat, e.lon) == (7, "2026-12-30", "Geneva, Genè, Switzerland", "CH", 46.2, 6.15)
    assert (e.actor1, e.actor2, e.code, e.quad, e.goldstein, e.tone) == ("POLICE", "CROWD", "145", 4, -7.5, -2.5)
    assert (e.mentions, e.sources, e.articles, e.url) == (5, 1, 5, "https://news.test/a")


def test_only_conflicts_are_kept():
    text = "\n".join([row(1, _29="1", _30="-9"), row(2, _29="2"), row(3, _29="3", _30="-2.9"), row(4, _29="3", _30="-3.0"), row(5)])
    assert [e.id for e in parse_export(text)] == [4, 5]


@pytest.mark.parametrize(("lat", "lon"), [("", ""), ("46.2", ""), ("0", "0"), ("91", "6"), ("46", "181")])
def test_an_event_without_a_usable_position_is_kept(lat, lon):
    (e,) = parse_export(row(_56=lat, _57=lon))
    assert (e.lat, e.lon, e.country) == (None, None, "CH")


@pytest.mark.parametrize("bad", [{"_30": "x"}, {"_30": "nan"}, {"_34": "inf"}, {"_0": ""}, {"_1": "20261399"},
                                 {"_31": "-1"}, {"_0": "9" * 30}, {"_56": "nan"}])
def test_a_malformed_row_costs_only_itself(bad):
    assert [e.id for e in parse_export("\n".join([row(1), row(2, **bad), row(3)]) + "\r\n")] == [1, 3]


def test_a_changed_format_is_refused():
    with pytest.raises(BadFile, match="format"):
        parse_export("\n".join(["a\tb\tc"] * 3 + [row(1)]))
    assert parse_export("") == []


def test_other_text_separators_do_not_cut_a_row():
    (e,) = parse_export(row(_52="Place\u2028with\x85odd marks"))
    assert e.place == "Place\u2028with\x85odd marks"


def test_an_address_that_is_not_a_web_page_is_dropped():
    assert [e.url for e in parse_export("\n".join([row(1, _60="javascript:alert(1)"), row(2, _60="BBC Monitoring")]))] == ["", ""]


def test_country_codes():
    traps = {"CH": "CN", "SZ": "CH", "AU": "AT", "AS": "AU", "GM": "DE", "NI": "NG", "NG": "NE", "IS": "IL", "IC": "IS",
             "EI": "IE", "TW": "TW", "MJ": "ME", "VT": "VA", "NS": "SR", "VC": "VC", "TT": "TL", "TD": "TT", "OS": None}
    assert {k: FIPS_TO_ISO.get(k) for k in traps} == traps
    assert parse_export(row(_53="OS"))[0].country == ""


def test_archives():
    assert unpack(zipped("abc")) == "abc"
    for data in (b"", b"<html>", zipped("abc" * 500)[:60]):
        with pytest.raises(BadFile):
            unpack(data)


def test_an_archive_that_swells_is_refused(monkeypatch):
    monkeypatch.setattr(gdelt, "MAX_CSV", 1000)
    with pytest.raises(BadFile, match="large"):
        unpack(zipped("a" * 5000))


def test_latest_slot_takes_the_date_and_nothing_else():
    assert latest_slot(lastupdate(NOW)) == NOW
    assert latest_slot("1 a http://evil.test/20261230120000.export.CSV.zip") == NOW
    assert export_url(NOW) == "https://data.gdeltproject.org/gdeltv2/20261230120000.export.CSV.zip"
    for text in ("", "<html>", "1 a http://x/20261399000000.export.CSV.zip"):
        assert latest_slot(text) is None


# --- collecting --------------------------------------------------------------------

def test_the_newest_files_come_first_then_the_missed_ones_once(tmp_path):
    server = Server()
    c, db = make(tmp_path, server)
    c.check()
    assert count(db) == gdelt.BATCH and db.gdelt_latest() == NOW
    assert server.asked[1] == export_url(NOW)
    for _ in range(10):
        c.check()
    files = [u for u in server.asked if "export" in u]
    assert len(files) == len(set(files)) == 96  # a day back, never twice
    server.latest = NOW + STEP
    c.check()
    assert count(db) == 97


def test_absent_and_unreadable_files_do_not_block_the_others(tmp_path, caplog):
    server = Server()
    server.special = {export_url(NOW): httpx.Response(404), export_url(NOW - STEP): httpx.Response(200, content=b"junk"),
                      export_url(NOW - 8 * STEP): httpx.Response(404)}
    c, db = make(tmp_path, server)
    c.check()
    status = {r["slot"]: r["status"] for r in db._q("SELECT * FROM gdelt_files")}
    assert NOW not in status  # too recent to give up on
    assert (status[NOW - STEP], status[NOW - 8 * STEP]) == ("bad", "missing")
    assert count(db) == gdelt.BATCH - 3 and c.error == "" and "skipped" in caplog.text


def test_an_outage_is_said_once_and_ends(tmp_path, caplog):
    caplog.set_level("INFO")
    server = Server()
    server.down = True
    c, db = make(tmp_path, server)
    for _ in range(3):
        c.check()
    assert "cannot be reached" in c.error and caplog.text.count("trying again") == 1
    server.down = False
    c.check()
    assert c.error == "" and "working again" in caplog.text and count(db) == gdelt.BATCH


@pytest.mark.parametrize("answer", [httpx.Response(301, headers={"location": "http://10.0.0.1/"}), httpx.Response(503)])
def test_other_answers_are_errors_and_redirects_are_not_followed(tmp_path, answer):
    server = Server()
    server.special = {export_url(NOW): answer}
    c, db = make(tmp_path, server)
    c.check()
    assert str(answer.status_code) in c.error and len(server.asked) == 2 and count(db, "gdelt_files") == 0


def test_a_file_dated_in_the_future_is_not_followed(tmp_path):
    c, db = make(tmp_path, Server(latest=NOW + 86400))
    c.check()
    assert c.error and count(db, "gdelt_files") == 0


def test_files_past_the_retention_are_not_fetched_over_and_over(tmp_path):
    server = Server(latest=NOW - 40 * 86400)
    c, db = make(tmp_path, server)
    c.check()
    c.check()
    assert count(db, "gdelt_files") == 0 and all(u.endswith("lastupdate.txt") for u in server.asked)


def test_nothing_is_collected_on_a_full_disk(tmp_path, monkeypatch):
    server = Server()
    c, db = make(tmp_path, server)
    monkeypatch.setattr(gdelt.shutil, "disk_usage", lambda p: type("U", (), {"free": 1000})())
    c.check()
    assert "disk" in c.error and server.asked == []


def test_day_totals_count_articles_and_outlive_the_events(tmp_path):
    server = Server()
    same = [row(1), row(2, _30="-10"), row(3, _60="https://news.test/b"), row(4, _53="UP", _60="ftp://x")]
    server.special = {export_url(NOW): httpx.Response(200, content=zipped("\n".join(same)))}
    clock = [NOW]
    c, db = make(tmp_path, server, clock=lambda: clock[0], gdelt_days=30)
    c.check()
    days = {r["country"]: (r["events"], r["urls"], r["goldstein"]) for r in db._q("SELECT * FROM gdelt_days")}
    assert days["CH"] == (3 + gdelt.BATCH - 1, 2, -10.0)  # the other files cite the same article
    assert days["UA"] == (1, 0, -7.5)
    before = [tuple(r) for r in db._q("SELECT * FROM gdelt_days")]
    clock[0] = server.latest = NOW + 32 * 86400
    server.special = {}
    c.check()
    assert db._q("SELECT MIN(slot) AS s FROM gdelt_events")[0]["s"] > NOW
    assert [tuple(r) for r in db._q("SELECT * FROM gdelt_days WHERE day='2026-12-30'")] == before


def test_a_file_is_stored_whole_or_not_at_all(tmp_path):
    c, db = make(tmp_path, Server())
    (good,) = parse_export(row(1))
    with pytest.raises(AttributeError):
        db.add_gdelt(NOW, [good, None])
    assert count(db) == 0 and count(db, "gdelt_files") == 0
    db.set_setting("k", "v")  # a later write must not bring the abandoned rows back
    assert count(db) == 0


# --- in the application ---------------------------------------------------------------

def wait_until(test, tries=200):
    for _ in range(tries):
        if test():
            return
        time.sleep(0.02)
    raise AssertionError("never happened")


def test_off_means_no_request_and_a_quiet_probe(tmp_path, monkeypatch):
    monkeypatch.setattr("panovist.web.run_due", lambda *a: False)
    monkeypatch.setattr("panovist.web.Collector", lambda *a: pytest.fail("a collector was built"))
    with TestClient(create_app(make_settings(tmp_path, scheduler=True, gdelt=False))) as c:
        assert (r := c.get("/health/gdelt")).status_code == 200 and r.json() == {"status": "off"}


def test_probe(tmp_path):
    clock, server = [NOW], Server()
    server.down = True
    c, db = make(tmp_path, server, clock=lambda: clock[0])
    with TestClient(create_app(make_settings(tmp_path), collector=c)) as client:
        wait_until(lambda: c.error)
        r = client.get("/health/gdelt")
        assert (r.status_code, r.json()) == (200, {"status": "starting", "latest": None, "failing": True})
        clock[0] += gdelt.STARTING
        assert client.get("/health/gdelt").status_code == 503
        server.down = False
        c.check()
        r = client.get("/health/gdelt")
        assert (r.status_code, r.json()["status"], r.json()["latest"]) == (200, "ok", "2026-12-30T12:00+00:00")
        clock[0] += gdelt.LATE_AFTER
        assert client.get("/health/gdelt").json()["status"] == "late"


@pytest.mark.parametrize("trouble", ["stuck", "broken"])
def test_the_scheduled_briefings_run_whatever_happens_to_gdelt(tmp_path, monkeypatch, trouble):
    entered, release, ran = threading.Event(), threading.Event(), []

    def server(request):
        entered.set()
        if trouble == "broken":
            raise RuntimeError("unexpected")
        release.wait(10)
        raise httpx.ConnectError("down")

    class Briefer:
        def categories(self):
            return ["News"]

        def run(self, day, category):
            assert entered.wait(5)  # GDELT is already in trouble
            ran.append(category)
            return "done"

    monkeypatch.setattr("panovist.web.run_due", lambda *a: not ran)
    monkeypatch.setattr("panovist.web.build", lambda *a: Briefer())
    c, db = make(tmp_path, server)
    try:
        with TestClient(create_app(make_settings(tmp_path, scheduler=True), collector=c)) as client:
            wait_until(lambda: ran)
            assert client.get("/health").status_code == 200
            assert client.get("/health/briefings").status_code in (200, 503)  # answers; its state does not depend on GDELT
            release.set()
    finally:
        release.set()
    assert ran == ["News"]


def test_a_check_ends_early_when_the_application_stops(tmp_path):
    server = Server()
    c, db = make(tmp_path, server)
    c.stop()
    c.check()
    assert len(server.asked) == 1 and c.error == ""
