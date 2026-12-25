"""One polite HTTP client for every data source.

A request is tried up to three times, and each wait is longer. A source that says nothing at all is given up
after about 40 seconds. If it still fails, the error says which source failed and why. It never contains the web
address, because an address can hold a private key and error messages end up on the page and in the agent's prompt.
"""

from __future__ import annotations

import logging
import time
from urllib.parse import urlsplit

import httpx

# Requests carry httpx's own plain name. That says nothing about who runs GridPulse, and EIA refuses
# made-up names such as "GridPulse/0.1".
USER_AGENT = f"python-httpx/{httpx.__version__}"

TRIES = 3
PATIENCE = 30  # seconds after which no new try begins, so that a silent source can't hold up a whole page
TRANSPORT: httpx.BaseTransport | None = None  # the tests put a stand-in for the internet here
_BUSY = {429, 500, 502, 503, 504}  # worth asking again. Anything else will fail the same way


log = logging.getLogger("gridpulse.http")


class SourceError(RuntimeError):
    """A data source gave no usable answer. The text is safe to show to anyone."""

    def __init__(self, source: str, reason: str, status: int | None = None):
        super().__init__(f"{source} {reason}")
        self.source, self.reason, self.status = source, reason, status


def _wait(attempt: int, response: httpx.Response | None = None) -> float:
    """Seconds before the next try: 1, then 3, or what the source asks for, up to 10."""
    asked = response.headers.get("retry-after", "") if response is not None else ""
    if asked.isdigit():
        return min(10.0, float(asked))
    # "Too many requests". California's price server wants 5 quiet seconds, and says so only in the text
    return 6.0 if response is not None and response.status_code == 429 else 1.0 + 2.0 * attempt


class RetryClient:
    def __init__(self, timeout: float = 30, source: str | None = None, follow_redirects: bool = True, **kwargs):
        """With a key in the headers, `follow_redirects` has to be off: it would take the key along to any address."""
        headers = {"User-Agent": USER_AGENT, **(kwargs.pop("headers", None) or {})}
        self._source = source
        self._client = httpx.Client(
            timeout=timeout, follow_redirects=follow_redirects, headers=headers, transport=TRANSPORT, **kwargs
        )

    def get(self, url: str, **kwargs) -> httpx.Response:
        return self._ask("GET", url, **kwargs)

    def post(self, url: str, **kwargs) -> httpx.Response:
        """For a source that has its data behind a form. Asking twice must not change anything there."""
        return self._ask("POST", url, **kwargs)

    def _ask(self, way: str, url: str, **kwargs) -> httpx.Response:
        source = self._source or urlsplit(url).hostname or "The source"
        started = time.monotonic()
        for attempt in range(TRIES):
            response = None
            try:
                response = self._client.request(way, url, **kwargs)
            except httpx.TimeoutException:
                error = SourceError(source, "did not answer in time")
            except httpx.TransportError:
                error = SourceError(source, "could not be reached")
            else:
                if response.is_success:
                    return response
                error = SourceError(source, f"answered with error {response.status_code}", response.status_code)
                if response.status_code not in _BUSY:
                    raise error
            if attempt == TRIES - 1 or time.monotonic() - started > PATIENCE:
                break
            time.sleep(_wait(attempt, response))
        raise error

    def close(self):
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def readable(source: str, fetch):
    """`fetch`, but an answer that can't be read, such as a web page or a renamed column, is the source's failure."""

    def read():
        try:
            return fetch()
        except SourceError:
            raise
        except Exception:
            log.exception("The answer of %s could not be read", source)
            raise SourceError(source, "sent an answer that can't be read") from None

    return read


class Source:
    """What every data client has in common: a name for error messages and one HTTP client."""

    name = "The source"

    def __init__(self, timeout: float = 30, **kwargs):
        self._http = RetryClient(timeout, source=self.name, **kwargs)

    def close(self):
        self._http.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
