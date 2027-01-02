import hashlib
import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

import httpx

from core.osu import is_osu_file

log = logging.getLogger("uvicorn.error")

MAX_BACKOFF_SECONDS = 600.0
BUSY = "the beatmap mirrors are busy, try again in a moment"


class MirrorRefusedError(RuntimeError):
    pass


class MirrorsUnavailableError(RuntimeError):
    def __init__(self, message: str, retry_after: float):
        super().__init__(message)
        self.retry_after = retry_after


def parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    if value.isdigit():
        return float(value)
    try:
        until = parsedate_to_datetime(value)
    except ValueError:
        return None
    return max(0.0, (until - datetime.now(UTC)).total_seconds())


@dataclass
class Mirror:
    name: str
    url: str
    interval: float
    headers: dict[str, str] = field(default_factory=dict)
    next_request: float = 0.0
    backed_off_at: float = 0.0
    failures: int = 0


class MirrorPool:
    def __init__(self, contact: str, beatconnect_token: str | None = None):
        if not contact:
            raise ValueError(
                "MIRROR_CONTACT is required: a link where mirrors can reach you"
            )
        self.mirrors = [
            Mirror("catboy.best", "https://catboy.best/osu/{id}", 2.0),
            Mirror("nekoha", "https://mirror.nekoha.moe/api/osu/{id}", 1.0),
            Mirror("osu.direct", "https://osu.direct/api/osu/{id}/raw", 6.0),
            Mirror("hinamizawa", "https://mirror.hinamizawa.ai/api/osu/{id}", 2.0),
        ]
        if beatconnect_token:
            self.mirrors.append(
                Mirror(
                    "beatconnect",
                    "https://beatconnect.io/osu/{set_id}/{id}/",
                    1.0,
                    {"Token": beatconnect_token},
                )
            )
        self._lock = threading.Lock()
        self._client = httpx.Client(
            timeout=10, headers={"User-Agent": f"bobert/1.0 (+{contact})"}
        )

    def close(self) -> None:
        self._client.close()

    def download(
        self,
        beatmap_id: int,
        beatmapset_id: int,
        checksum: str | None,
        patience: float,
    ) -> bytes:
        deadline = time.monotonic() + patience
        untried = list(self.mirrors)
        reasons = []
        refused = False
        while untried:
            mirror = self._claim(untried, deadline)
            untried.remove(mirror)
            try:
                content = self._fetch(mirror, beatmap_id, beatmapset_id)
            except MirrorRefusedError as error:
                reasons.append(f"{mirror.name}: {error}")
                refused = True
                continue
            if content is None:
                reasons.append(f"{mirror.name}: no file")
            elif checksum and hashlib.md5(content).hexdigest() != checksum:
                reasons.append(f"{mirror.name}: different version")
            else:
                return content
        log.warning("beatmap %d not downloaded: %s", beatmap_id, ", ".join(reasons))
        if refused:
            ready_at = min(mirror.next_request for mirror in self.mirrors)
            raise MirrorsUnavailableError(BUSY, max(1.0, ready_at - time.monotonic()))
        raise MirrorsUnavailableError(
            f"no mirror has the current version of beatmap {beatmap_id} yet",
            MAX_BACKOFF_SECONDS,
        )

    def _claim(self, mirrors: list[Mirror], deadline: float) -> Mirror:
        while True:
            with self._lock:
                mirror = min(mirrors, key=lambda mirror: mirror.next_request)
                now = time.monotonic()
                ready_at = mirror.next_request
                if now >= ready_at:
                    mirror.next_request = now + mirror.interval
                    return mirror
            if ready_at > deadline:
                raise MirrorsUnavailableError(BUSY, ready_at - now)
            time.sleep(ready_at - now)

    def _fetch(
        self, mirror: Mirror, beatmap_id: int, beatmapset_id: int
    ) -> bytes | None:
        started = time.monotonic()
        url = mirror.url.format(id=beatmap_id, set_id=beatmapset_id)
        try:
            response = self._client.get(url, headers=mirror.headers)
        except httpx.TransportError as error:
            self._back_off(mirror, started, None)
            raise MirrorRefusedError(repr(error)) from error
        if response.status_code not in (200, 404):
            self._back_off(
                mirror,
                started,
                parse_retry_after(response.headers.get("retry-after")),
            )
            raise MirrorRefusedError(f"HTTP {response.status_code}")
        with self._lock:
            mirror.failures = 0
        found = response.status_code == 200 and is_osu_file(response.content)
        return response.content if found else None

    def _back_off(
        self, mirror: Mirror, started: float, retry_after: float | None
    ) -> None:
        with self._lock:
            now = time.monotonic()
            if started >= mirror.backed_off_at:
                mirror.failures += 1
                mirror.backed_off_at = now
            delay = max(
                retry_after or 0.0,
                min(2.0 ** (mirror.failures - 1), MAX_BACKOFF_SECONDS),
            )
            mirror.next_request = max(mirror.next_request, now + delay)
        log.warning("%s backoff for %.0fs", mirror.name, delay)
