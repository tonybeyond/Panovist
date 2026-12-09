"""Fetch public web pages safely and extract their main text.

The URLs come from feeds, so they are attacker-influenced: every hop is
checked so that the app cannot be used to reach private or local addresses
(SSRF). The connection then goes to the very address that was checked (the
host name is only sent as Host header and TLS server name), so a DNS answer
that changes between the check and the request cannot redirect it.
"""

from __future__ import annotations

import ipaddress
import socket
import time
import warnings
from urllib import robotparser
from urllib.parse import urljoin, urlsplit, urlunsplit

import httpx

MAX_BYTES = 3_000_000
MAX_REDIRECTS = 5


# Ranges that are not public but that ``is_global`` reports differently across Python versions.
BLOCKED = tuple(
    ipaddress.ip_network(n)
    for n in ("100.64.0.0/10", "192.0.0.0/24", "64:ff9b::/96", "64:ff9b:1::/48", "2002::/16", "2001::/32")
)


class UnsafeURL(ValueError):
    pass


def _resolve(host: str) -> list[str]:
    return [info[4][0] for info in socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)]


def check_public(url: str, resolve=_resolve) -> list[str]:
    """Addresses of the host of ``url``; raise UnsafeURL unless it is http(s) and all of them are public."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise UnsafeURL("only http and https URLs are fetched")
    if parts.username or parts.password:
        raise UnsafeURL("URLs with credentials are not fetched")
    try:
        addresses = resolve(parts.hostname)
    except OSError as exc:
        raise UnsafeURL(f"cannot resolve {parts.hostname}") from exc
    if not addresses:
        raise UnsafeURL(f"cannot resolve {parts.hostname}")
    checked: list[str] = []
    for raw in addresses:
        try:
            ip = ipaddress.ip_address(raw.split("%")[0])
        except ValueError as exc:
            raise UnsafeURL(f"cannot resolve {parts.hostname}") from exc
        if getattr(ip, "ipv4_mapped", None):
            ip = ip.ipv4_mapped
        if not ip.is_global or any(ip.version == net.version and ip in net for net in BLOCKED):
            raise UnsafeURL(f"{parts.hostname} resolves to a non-public address")
        if str(ip) not in checked:
            checked.append(str(ip))
    return checked


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return False
    return True


def pinned(url: str, address: str) -> tuple[str, dict[str, str], dict[str, str]]:
    """Rewrite ``url`` to connect to ``address``: (url, headers, request extensions)."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    literal = f"[{address}]" if ":" in address else address
    netloc = literal if parts.port is None else f"{literal}:{parts.port}"
    name = f"[{host}]" if ":" in host else host
    headers = {"Host": name if parts.port is None else f"{name}:{parts.port}", "Connection": "close"}
    extensions = {"sni_hostname": host} if parts.scheme == "https" and not _is_ip(host) else {}
    return urlunsplit((parts.scheme, netloc, parts.path or "/", parts.query, "")), headers, extensions


class Fetcher:
    def __init__(self, user_agent: str, client: httpx.Client | None = None, resolve=_resolve, delay: float = 1.0):
        self.user_agent = user_agent
        self._client = client or httpx.Client(
            timeout=15.0,
            follow_redirects=False,
            trust_env=False,  # no proxy or .netrc from the environment: they would bypass the address check
            headers={"User-Agent": user_agent, "Accept-Language": "*"},
        )
        self._resolve = resolve
        self._delay = delay
        self._last: dict[str, float] = {}
        self._robots: dict[str, robotparser.RobotFileParser | None] = {}

    def _get(self, url: str) -> httpx.Response:
        for _ in range(MAX_REDIRECTS + 1):
            addresses = check_public(url, self._resolve)
            host = urlsplit(url).netloc
            wait = self._delay - (time.monotonic() - self._last.get(host, 0.0))
            if wait > 0:
                time.sleep(wait)
            self._last[host] = time.monotonic()
            for n, address in enumerate(addresses[:3]):
                target, headers, extensions = pinned(url, address)
                try:
                    with self._client.stream("GET", target, headers=headers, extensions=extensions) as r:
                        if r.is_redirect and r.headers.get("location"):
                            url = urljoin(url, r.headers["location"])
                            break
                        body = b""
                        for chunk in r.iter_bytes():
                            body += chunk
                            if len(body) > MAX_BYTES:
                                break
                        # The body is already decoded: keep only the header the caller reads.
                        kept = {"content-type": r.headers.get("content-type", "text/html")}
                        return httpx.Response(r.status_code, headers=kept, content=body[:MAX_BYTES], request=r.request)
                except httpx.ConnectError:
                    if n + 1 >= len(addresses[:3]):
                        raise  # every checked address refused the connection
        raise UnsafeURL("too many redirects")

    def _allowed(self, url: str) -> bool:
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin not in self._robots:
            parser: robotparser.RobotFileParser | None = robotparser.RobotFileParser()
            try:
                r = self._get(origin + "/robots.txt")
                if r.status_code == 200:
                    parser.parse(r.text.splitlines())
                elif r.status_code in (401, 403):
                    parser.parse(["User-agent: *", "Disallow: /"])
                else:
                    parser = None
            except (httpx.HTTPError, UnsafeURL):
                parser = None
            self._robots[origin] = parser
        parser = self._robots[origin]
        return True if parser is None else parser.can_fetch(self.user_agent, url)

    def article_text(self, url: str) -> str:
        """Main text of the page, or '' when it cannot or must not be fetched."""
        with warnings.catch_warnings():
            # trafilatura loads urllib3, which warns that SOCKS proxies need PySocks; nothing here uses one
            warnings.filterwarnings("ignore", message="SOCKS support in urllib3")
            import trafilatura

        try:
            if not self._allowed(url):
                return ""
            r = self._get(url)
        except (httpx.HTTPError, UnsafeURL):
            return ""
        if r.status_code != 200 or "html" not in r.headers.get("content-type", "html"):
            return ""
        try:
            text = trafilatura.extract(r.text, include_comments=False, include_tables=False, favor_precision=True)
        except Exception:
            return ""
        return (text or "").strip()
