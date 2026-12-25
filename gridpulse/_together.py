"""Several look-ups at once, with a time limit, so that one slow source never holds up the others."""

from __future__ import annotations

import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, wait
from typing import Any

from ._http import SourceError

log = logging.getLogger("gridpulse")
SECONDS = 10  # the page waits this long for one of its parts
INNER = 8  # for look-ups that are part of another one. With the same limit, one slow market would cost all prices


def together(
    jobs: dict[str, Callable[[], Any]], seconds: float = SECONDS
) -> tuple[dict[str, Any], dict[str, Exception]]:
    """
    Runs all jobs at the same time. Returns the results by name, and the errors by name.

    A job that isn't done after `seconds` counts as an error, but it runs on. Its result goes into the cache of
    that source, so it is there for whoever asks next.
    """
    if not jobs:
        return {}, {}
    pool = ThreadPoolExecutor(max_workers=len(jobs))
    running = {name: pool.submit(job) for name, job in jobs.items()}
    wait(running.values(), timeout=seconds)
    pool.shutdown(wait=False)
    results, errors = {}, {}
    for name, job in running.items():
        if not job.done():
            errors[name] = SourceError("The source", "hasn't answered yet")
        elif error := job.exception():
            errors[name] = error
            if not isinstance(error, RuntimeError):  # a failed source or a missing key is one. This is our own fault
                log.error("%s failed", name, exc_info=error)
        else:
            results[name] = job.result()
    return results, errors


def optional(job: Callable[[], Any], seconds: float = 3) -> Any:
    """What `job` returns, or None if it fails or takes too long. For something that is good to have and no more."""
    found, failed = together({"it": job}, seconds)
    if failed:
        log.warning("Done without it: %s", failed["it"])
    return found.get("it")
