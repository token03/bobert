import os
import threading
import time
from collections.abc import Callable
from typing import TypeVar

import httpx
from dotenv import load_dotenv

from core.mirrors import parse_retry_after
from scripts.common.paths import PROJECT_ROOT

T = TypeVar("T")
load_dotenv(PROJECT_ROOT / ".env")

OSU_API_URL = "https://osu.ppy.sh/api/v2"
OSU_API_VERSION = "20241024"
MAX_FAILURES = 10


class BackoffExhaustedError(RuntimeError):
    pass


def retryable(error: Exception) -> bool:
    if isinstance(error, httpx.HTTPStatusError):
        status = error.response.status_code
        return status == 429 or status >= 500
    return isinstance(error, httpx.TransportError)


def retry_after(error: Exception) -> float | None:
    if not isinstance(error, httpx.HTTPStatusError):
        return None
    return parse_retry_after(error.response.headers.get("retry-after"))


class Throttle:
    def __init__(self, delay: float):
        self.delay = delay
        self.lock = threading.Lock()
        self.next = 0.0
        self.failures = 0
        self.backed_off_at = 0.0

    def wait(self) -> float:
        with self.lock:
            delay = self.next - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            started = time.monotonic()
            self.next = started + self.delay
            return started

    def back_off(self, error: Exception, started: float) -> None:
        with self.lock:
            if started < self.backed_off_at:
                return
            self.failures += 1
            if self.failures > MAX_FAILURES:
                raise BackoffExhaustedError(
                    f"giving up after {MAX_FAILURES} retries"
                ) from error
            now = time.monotonic()
            delay = retry_after(error)
            if delay is None:
                delay = 2.0 ** (self.failures - 1)
            self.backed_off_at = now
            self.next = max(self.next, now + delay)
            print(f"Backing off {delay:.0f}s after {error!r}", flush=True)

    def __call__(self, fn: Callable[..., T], *args, **kwargs) -> T:
        while True:
            started = self.wait()
            try:
                result = fn(*args, **kwargs)
            except Exception as error:
                if not retryable(error):
                    raise
                self.back_off(error, started)
                continue
            with self.lock:
                self.failures = 0
            return result


def osu_client(throttle: Throttle) -> httpx.Client:
    response = throttle(
        lambda: httpx.post(
            "https://osu.ppy.sh/oauth/token",
            json={
                "client_id": int(os.environ["OSU_CLIENT_ID"]),
                "client_secret": os.environ["OSU_CLIENT_SECRET"],
                "grant_type": "client_credentials",
                "scope": "public",
            },
            timeout=30,
        ).raise_for_status()
    )
    return httpx.Client(
        base_url=OSU_API_URL,
        timeout=30,
        headers={
            "Authorization": f"Bearer {response.json()['access_token']}",
            "x-api-version": OSU_API_VERSION,
        },
    )
