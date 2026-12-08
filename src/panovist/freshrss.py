"""Minimal read-only client for the FreshRSS Google Reader compatible API."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import quote

import httpx


@dataclass
class Article:
    id: str
    category: str
    feed_id: str
    feed_title: str
    title: str
    url: str
    published: int
    crawled: int
    content: str


class _Text(HTMLParser):
    SKIP = {"script", "style", "noscript", "iframe", "svg"}
    BLOCK = {"p", "br", "div", "li", "h1", "h2", "h3", "h4", "blockquote", "tr", "figcaption"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip:
            self._skip -= 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def html_to_text(markup: str) -> str:
    parser = _Text()
    try:
        parser.feed(markup or "")
        parser.close()
    except Exception:
        return re.sub(r"<[^>]+>", " ", markup or "")
    text = "".join(parser.parts)
    text = re.sub(r"[ \t\xa0]+", " ", text)
    return re.sub(r"\s*\n\s*", "\n", text).strip()


class FreshRSSError(RuntimeError):
    pass


class FreshRSS:
    def __init__(self, base_url: str, user: str, password: str, client: httpx.Client | None = None):
        self.api = base_url.rstrip("/") + "/api/greader.php"
        self.user = user
        self._password = password
        self._client = client or httpx.Client(timeout=60.0)
        self._auth: str | None = None

    def login(self) -> None:
        r = self._client.post(self.api + "/accounts/ClientLogin", data={"Email": self.user, "Passwd": self._password})
        if r.status_code != 200:
            raise FreshRSSError(f"FreshRSS login failed (HTTP {r.status_code}); check user and API password")
        for line in r.text.splitlines():
            if line.startswith("Auth="):
                self._auth = line[5:].strip()
                return
        raise FreshRSSError("FreshRSS login returned no Auth token")

    def _get(self, path: str, params: dict) -> dict:
        if self._auth is None:
            self.login()
        r = self._client.get(
            self.api + "/reader/api/0/" + path,
            params={"output": "json", **params},
            headers={"Authorization": f"GoogleLogin auth={self._auth}"},
        )
        if r.status_code != 200:
            raise FreshRSSError(f"FreshRSS {path.split('/')[0]} failed (HTTP {r.status_code})")
        return r.json()

    def categories(self) -> list[str]:
        """Names of the categories (FreshRSS reports them as tags of type ``folder``)."""
        tags = self._get("tag/list", {}).get("tags", [])
        return sorted(
            (t["id"].split("/label/", 1)[1] for t in tags if t.get("type") == "folder" and "/label/" in t["id"]),
            key=str.lower,
        )

    def stream(self, category: str, since: int, page_size: int = 250, max_items: int = 5000) -> list[Article]:
        """Articles of a category received or modified since ``since`` (unix seconds)."""
        path = "stream/contents/user/-/label/" + quote(category, safe="")
        out: list[Article] = []
        continuation = None
        while len(out) < max_items:
            params = {"n": page_size, "ot": since}
            if continuation:
                params["c"] = continuation
            data = self._get(path, params)
            for item in data.get("items", []):
                out.append(self._article(item, category))
            continuation = data.get("continuation")
            if not continuation:
                break
        return out

    @staticmethod
    def _article(item: dict, category: str) -> Article:
        links = item.get("canonical") or item.get("alternate") or [{}]
        origin = item.get("origin") or {}
        crawled = int(item.get("crawlTimeMsec") or 0) // 1000
        return Article(
            id=str(item["id"]).rsplit("/", 1)[-1],
            category=category,
            feed_id=str(origin.get("streamId", "")),
            feed_title=html.unescape(str(origin.get("title", ""))),
            title=html.unescape(str(item.get("title", ""))).strip(),
            url=str(links[0].get("href", "")),
            published=int(item.get("published") or crawled),
            crawled=crawled or int(item.get("published") or 0),
            content=html_to_text((item.get("summary") or {}).get("content", "")),
        )
