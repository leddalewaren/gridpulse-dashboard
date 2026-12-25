"""Shared test tools. No test reaches the internet: every request goes to the stand-in below."""

import httpx
import pytest

import gridpulse._http as http
from gridpulse._cache import Cache


class Web:
    """A pretend internet. `web.on("api.eia.gov", answer)` says how one host or path answers.

    `answer` is text, bytes, a list or dict (sent as JSON), a status number, an exception to raise,
    or a function that gets the request and returns any of those.
    """

    def __init__(self):
        self.rules, self.requests = [], []

    def on(self, part, answer):
        self.rules.insert(0, (part, answer))

    def __call__(self, request):
        self.requests.append(request)
        for part, answer in self.rules:
            if part in str(request.url):
                if callable(answer) and not isinstance(answer, type):
                    answer = answer(request)
                if isinstance(answer, Exception):
                    raise answer
                if isinstance(answer, httpx.Response):
                    return answer
                if isinstance(answer, int):
                    return httpx.Response(answer, text="error page")
                if isinstance(answer, (dict, list)):
                    return httpx.Response(200, json=answer)
                return httpx.Response(200, content=answer)
        raise httpx.ConnectError(f"no stand-in for {request.url.host}")

    def asked(self, part):
        return [r for r in self.requests if part in str(r.url)]


@pytest.fixture(autouse=True)
def web(monkeypatch):
    web = Web()
    monkeypatch.setattr(http, "TRANSPORT", httpx.MockTransport(web))
    monkeypatch.setattr(http.time, "sleep", lambda seconds: None)
    for name in (
        "EIA_API_KEY",
        "ANTHROPIC_API_KEY",
        "PJM_API_KEY",
        "ISONE_USERNAME",
        "ISONE_PASSWORD",
        "ERCOT_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    Cache.clear_all()
    yield web
    Cache.clear_all()


@pytest.fixture
def clock_at(monkeypatch):
    """Set "now" for everything that asks the time through gridpulse._time."""
    import datetime as dt

    import gridpulse._time as t

    def set_now(text):
        now = dt.datetime.fromisoformat(text)
        import sys

        for module in list(sys.modules.values()):
            if getattr(module, "__name__", "").startswith(("gridpulse", "web")) and hasattr(module, "utc_now"):
                monkeypatch.setattr(module, "utc_now", lambda: now)
        monkeypatch.setattr(t, "utc_now", lambda: now)
        return now

    return set_now
