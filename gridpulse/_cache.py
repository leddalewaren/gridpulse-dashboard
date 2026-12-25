"""A small memory for slow requests, shared by every client.

- For `ttl` seconds the stored result is returned.
- If several threads want the same thing at once, one fetches it and the others wait. The page asks for
  ten things at the same moment, and used to send the same slow request several times.
- If a fetch fails or brings nothing, the last good result is returned for up to `keep` seconds. The
  source is then left alone for `retry` seconds.
- If a fetch takes longer than `patience` seconds, the last good result is returned as well. The fetch goes on in
  the background, and what it brings is there for whoever asks next.
"""

from __future__ import annotations

import copy
import threading
import time
import weakref
from collections.abc import Callable, Hashable
from typing import Any

import pandas as pd


def _is_empty(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, pd.DataFrame):
        return value.empty
    return isinstance(value, (list, dict)) and not value


def _copy(value: Any) -> Any:
    """Callers may change what they get, so they never get the stored object itself."""
    return value.copy() if isinstance(value, pd.DataFrame) else copy.deepcopy(value)


class Cache:
    _all: weakref.WeakSet[Cache] = weakref.WeakSet()

    # time.time, not time.monotonic: on a Mac the monotonic clock stops during sleep, and a laptop that
    # slept all night would show last night's numbers as fresh.
    def __init__(
        self,
        ttl: float,
        keep: float = 6 * 3600,
        retry: float = 20,
        patience: float = 6,  # the page waits 10 seconds for one of its parts, see _together.py
        now: Callable[[], float] = time.time,
    ):
        self.ttl, self.keep, self.retry, self.patience, self._now = ttl, keep, retry, patience, now
        self._good: dict[Hashable, tuple[Any, float]] = {}
        self._failed: dict[Hashable, tuple[Any, float]] = {}
        self._locks: dict[Hashable, threading.Lock] = {}
        self._begun: dict[Hashable, float] = {}  # when the newest fetch began
        self._guard = threading.Lock()
        Cache._all.add(self)

    def get(self, key: Hashable, fetch: Callable[[], Any]) -> Any:
        spare = self._younger(self._good, key, self.keep)
        with self._guard:
            lock = self._locks.setdefault(key, threading.Lock())
            if mine := lock.acquire(blocking=False):
                self._begun[key] = time.monotonic()
        if not mine:  # someone else is fetching it
            left = max(0, self._begun[key] + self.patience - time.monotonic())
            if not lock.acquire(timeout=left if spare else -1):
                return _copy(spare[0])
            self._begun[key] = time.monotonic()
        if self._younger(self._good, key, self.ttl) or self._younger(self._failed, key, self.retry):
            lock.release()
        elif spare:
            work = threading.Thread(target=self._refresh, args=(key, fetch, lock), daemon=True)
            work.start()
            work.join(self.patience)
        else:
            self._refresh(key, fetch, lock)
        failed = self._failed.get(key)
        if good := self._younger(self._good, key, self.keep) or spare:
            return _copy(good[0])
        if isinstance(failed[0], Exception):
            raise failed[0]
        return _copy(failed[0])

    def _younger(self, store: dict[Hashable, tuple[Any, float]], key: Hashable, seconds: float):
        """What is stored under this key with its time, unless it is older than that."""
        found = store.get(key)
        return found if found and self._now() - found[1] < seconds else None

    def _refresh(self, key: Hashable, fetch: Callable[[], Any], lock: threading.Lock) -> None:
        """Fetches and stores. Whoever calls this holds the lock, and it is given back here."""
        try:
            try:
                value = fetch()
            except Exception as error:
                value = error
            if isinstance(value, Exception) or _is_empty(value):
                self._failed[key] = (value, self._now())
            else:
                self._good[key] = (value, self._now())
                self._failed.pop(key, None)
        finally:
            lock.release()

    def fresh(self, key: Hashable) -> Any:
        """The stored result if it is still new, otherwise None. Never fetches anything."""
        good = self._good.get(key)
        return _copy(good[0]) if good and self._now() - good[1] < self.ttl else None

    def clear(self) -> None:
        with self._guard:
            self._good.clear()
            self._failed.clear()

    @classmethod
    def clear_all(cls) -> None:
        """Forget everything everywhere. The tests start each case this way."""
        for cache in list(cls._all):
            cache.clear()
