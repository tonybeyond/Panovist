from __future__ import annotations

import math
import re
import threading
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

import httpx


class DeepResearchError(RuntimeError):
    """Error raised by the local-deep-research client."""

    busy = False  # True when the service only asks to come back later (sign-in limit)


@dataclass(frozen=True)
class Progress:
    """Current progress of a research job."""

    state: str
    percent: int | None
    error: str


@dataclass(frozen=True)
class Report:
    """Final report of a research job."""

    markdown: str
    sources: tuple[tuple[str, str], ...]


_INPUT_TAG_RE = re.compile(r"<input\b[^>]*>", re.IGNORECASE)
_ATTR_RE = re.compile(
    r"""([^\s=/>]+)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>]+))"""
)
_LOGIN_FORM_ACTION_RE = re.compile(
    r"""<form\b[^>]*\baction\s*=\s*["'][^"']*/auth/login""",
    re.IGNORECASE,
)

_AUTH_REDIRECT_STATUSES = (301, 302, 303, 307, 308)
_SESSION_REDIRECT_STATUSES = (301, 302, 303, 307)


def _truncate(text: str, limit: int) -> str:
    """Truncate text to at most limit characters."""
    return text if len(text) <= limit else text[:limit]


def _redirect_location(response: httpx.Response) -> str:
    """Return the Location header, tolerating plain dict-like headers."""
    location = response.headers.get("location")
    if location is None:
        location = response.headers.get("Location", "")
    return location


def _input_attributes(html: str) -> list[dict[str, str]]:
    """Extract attributes from all input tags in an HTML fragment."""
    result: list[dict[str, str]] = []
    for tag_match in _INPUT_TAG_RE.finditer(html):
        attrs: dict[str, str] = {}
        for attr_match in _ATTR_RE.finditer(tag_match.group(0)):
            name = attr_match.group(1).lower()
            value = attr_match.group(2)
            if value is None:
                value = attr_match.group(3)
            if value is None:
                value = attr_match.group(4)
            attrs[name] = value or ""
        result.append(attrs)
    return result


def _extract_csrf(html: str) -> str | None:
    """Find the csrf_token input value in a login page."""
    for attrs in _input_attributes(html):
        if attrs.get("name", "").lower() == "csrf_token" and "value" in attrs:
            return attrs["value"]
    return None


def _looks_like_login_form(html: str) -> bool:
    """Return True when an HTML body looks like the login form again."""
    if _extract_csrf(html) is not None:
        return True

    for attrs in _input_attributes(html):
        if attrs.get("name", "").lower() == "password":
            return True
        if attrs.get("type", "").lower() == "password":
            return True

    return bool(_LOGIN_FORM_ACTION_RE.search(html))


def _percent_from(value: Any) -> int | None:
    """Convert a reported progress value to an integer percentage 0..100."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None

    try:
        rounded = int(round(value))
    except (ValueError, OverflowError):
        return None

    return max(0, min(100, rounded))


def _progress_error(data: dict[str, Any], status: str) -> str:
    """Extract and truncate the error text for a failed research job."""
    error = data.get("error")

    if isinstance(error, str):
        return _truncate(error, 500)

    if isinstance(error, dict):
        message = error.get("message")
        if isinstance(message, str):
            return _truncate(message, 500)

    metadata = data.get("metadata")
    if isinstance(metadata, dict):
        metadata_error = metadata.get("error")
        if isinstance(metadata_error, str):
            return _truncate(metadata_error, 500)

    return _truncate(status, 500)


class DeepResearch:
    """Small synchronous client for a local-deep-research service."""

    def __init__(
        self,
        base_url: str,
        username: str,
        password: str,
        client: httpx.Client | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._username = username
        self._password = password
        self._client = (
            client
            if client is not None
            else httpx.Client(timeout=30.0, follow_redirects=False)
        )
        self._lock = threading.Lock()
        self._logged_in = False
        self._csrf_token: str | None = None

    def start(self, query: str, mode: str = "quick") -> str:
        """Start a research job and return its research id."""
        with self._lock:
            cleaned_query = query.strip()
            if not cleaned_query:
                raise ValueError("query must not be empty")

            response = self._api_request(
                "POST",
                "/api/start_research",
                json_body={"query": cleaned_query, "mode": mode},
            )

            if response.status_code != 200:
                message = self._service_message(response, 300)
                suffix = f": {message}" if message else ""
                raise DeepResearchError(
                    f"start research failed with HTTP {response.status_code}{suffix}"
                )

            data = self._decode_json_object(response, "start research response")
            raw_message = data.get("message")
            message_text = (
                _truncate(str(raw_message), 300) if raw_message is not None else ""
            )

            if data.get("status") == "error":
                suffix = f": {message_text}" if message_text else ""
                raise DeepResearchError(f"start research failed{suffix}")

            research_id = data.get("research_id")
            if research_id is None or (
                isinstance(research_id, str) and not research_id.strip()
            ):
                suffix = f": {message_text}" if message_text else ""
                raise DeepResearchError(
                    f"start research response did not contain a research id{suffix}"
                )

            return str(research_id)

    def progress(self, research_id: str) -> Progress:
        """Return the current progress of a research job."""
        with self._lock:
            rid = quote(str(research_id), safe="")
            response = self._api_request(
                "GET", f"/api/research/{rid}/status"
            )

            if response.status_code == 404:
                return Progress("failed", None, "research not found")

            if response.status_code != 200:
                raise DeepResearchError(
                    f"research status request failed with HTTP {response.status_code}"
                )

            data = self._decode_json_object(response, "research status response")
            raw_status = data.get("status")
            status = raw_status if isinstance(raw_status, str) else ""

            if status == "completed":
                state = "done"
                error = ""
            elif status in ("failed", "suspended", "error"):
                state = "failed"
                error = _progress_error(data, status)
            else:
                state = "running"
                error = ""

            percent = _percent_from(data.get("progress"))
            return Progress(state, percent, error if state == "failed" else "")

    def report(self, research_id: str) -> Report:
        """Return the final report of a research job."""
        with self._lock:
            rid = quote(str(research_id), safe="")
            response = self._api_request("GET", f"/api/report/{rid}")

            if response.status_code != 200:
                raise DeepResearchError(
                    f"report request failed with HTTP {response.status_code}"
                )

            data = self._decode_json_object(response, "report response")

            content = data.get("content")
            if isinstance(content, str):
                markdown = content
            else:
                summary = data.get("summary")
                markdown = summary if isinstance(summary, str) else ""

            sources: list[tuple[str, str]] = []
            raw_sources = data.get("sources")

            if isinstance(raw_sources, list):
                seen: set[str] = set()

                for item in raw_sources:
                    if not isinstance(item, dict):
                        continue

                    url = item.get("url")
                    if not isinstance(url, str) or not url:
                        url = item.get("link")

                    if not isinstance(url, str):
                        continue
                    if not (url.startswith("http://") or url.startswith("https://")):
                        continue
                    if url in seen:
                        continue

                    seen.add(url)

                    raw_title = item.get("title")
                    title = (
                        " ".join(raw_title.split())
                        if isinstance(raw_title, str)
                        else ""
                    )
                    sources.append((url, title))

            return Report(markdown, tuple(sources))

    def _login(self) -> None:
        """Perform the three-step login sequence."""
        self._logged_in = False
        self._csrf_token = None

        login_page = self._request("GET", "/auth/login")
        if login_page.status_code != 200:
            raise DeepResearchError(
                f"login page not reachable (HTTP {login_page.status_code})"
            )

        form_csrf = _extract_csrf(login_page.text)
        if form_csrf is None:
            raise DeepResearchError("CSRF token not found in login page")

        login_response = self._request(
            "POST",
            "/auth/login",
            data={
                "username": self._username,
                "password": self._password,
                "csrf_token": form_csrf,
            },
        )

        if login_response.status_code == 429:
            # The service allows few sign-ins per quarter of an hour and address; nothing is wrong with the account.
            error = DeepResearchError("the research service is limiting sign-ins for now")
            error.busy = True
            raise error

        if self._login_was_refused(login_response):
            raise DeepResearchError("credentials refused by the research service")

        if login_response.status_code in _AUTH_REDIRECT_STATUSES:
            pass
        elif login_response.status_code == 200:
            pass
        else:
            raise DeepResearchError(
                f"login failed with HTTP {login_response.status_code}"
            )

        csrf_response = self._request("GET", "/auth/csrf-token")
        if csrf_response.status_code != 200:
            raise DeepResearchError(
                "API CSRF token request failed with "
                f"HTTP {csrf_response.status_code}"
            )

        csrf_data = self._decode_json_object(
            csrf_response, "API CSRF token response"
        )
        api_csrf = csrf_data.get("csrf_token")
        if not isinstance(api_csrf, str):
            raise DeepResearchError("API CSRF token missing from response")

        self._csrf_token = api_csrf
        self._logged_in = True

    def _api_request(
        self,
        method: str,
        path: str,
        *,
        json_body: Any | None = None,
    ) -> httpx.Response:
        """Send an API request, logging in and retrying once on session loss."""
        if not self._logged_in:
            self._login()

        for attempt in range(2):
            headers: dict[str, str] = {}
            if method.upper() == "POST":
                headers["X-CSRF-Token"] = self._csrf_token or ""

            response = self._request(
                method,
                path,
                json_body=json_body,
                headers=headers,
            )

            if not self._session_expired(response):
                return response

            if attempt == 1:
                raise DeepResearchError(
                    "session refused by the research service"
                )

            self._logged_in = False
            self._csrf_token = None
            self._login()

        raise DeepResearchError("session refused by the research service")

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: Any | None = None,
        data: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> httpx.Response:
        """Perform one raw HTTP request without following redirects."""
        url = f"{self._base_url}{path}"
        kwargs: dict[str, Any] = {"follow_redirects": False}

        if json_body is not None:
            kwargs["json"] = json_body
        if data is not None:
            kwargs["data"] = data
        if headers:
            kwargs["headers"] = headers

        try:
            return self._client.request(method, url, **kwargs)
        except httpx.HTTPError as exc:
            raise DeepResearchError(f"HTTP request failed: {exc}") from exc

    @staticmethod
    def _login_was_refused(response: httpx.Response) -> bool:
        """Return True when the login POST indicates refused credentials."""
        if response.status_code in (401, 403):
            return True

        if response.status_code in _AUTH_REDIRECT_STATUSES:
            return "/auth/login" in _redirect_location(response)

        if response.status_code == 200:
            return _looks_like_login_form(response.text)

        return False

    @staticmethod
    def _session_expired(response: httpx.Response) -> bool:
        """Return True when a response means the API session is expired."""
        if response.status_code in (401, 403):
            return True

        if response.status_code in _SESSION_REDIRECT_STATUSES:
            return "/auth/login" in _redirect_location(response)

        return False

    @staticmethod
    def _decode_json_object(
        response: httpx.Response,
        what: str,
    ) -> dict[str, Any]:
        """Decode a response body as a JSON object or raise DeepResearchError."""
        try:
            data = response.json()
        except (ValueError, UnicodeDecodeError) as exc:
            raise DeepResearchError(f"{what} is not valid JSON") from exc

        if not isinstance(data, dict):
            raise DeepResearchError(f"{what} is not a JSON object")

        return data

    @staticmethod
    def _service_message(response: httpx.Response, limit: int) -> str:
        """Extract a JSON message field from a response when available."""
        try:
            data = response.json()
        except (ValueError, UnicodeDecodeError):
            return ""

        if not isinstance(data, dict):
            return ""

        message = data.get("message")
        if message is None:
            return ""

        return _truncate(str(message), limit)
