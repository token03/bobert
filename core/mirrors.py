import hashlib
import json
import logging
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from core.osu import is_osu_file

log = logging.getLogger("uvicorn.error")

MAX_BACKOFF_SECONDS = 600.0


class BeatmapUnavailableError(RuntimeError):
    def __init__(self, beatmap_id: int):
        super().__init__(f"beatmap {beatmap_id} is unavailable")


class MirrorsBusyError(RuntimeError):
    def __init__(self, retry_after: float):
        super().__init__("the beatmap mirrors are busy, try again in a moment")
        self.retry_after = max(1.0, retry_after)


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
    interval: float
    file_url: str
    beatmap_url: str = ""
    set_url: str = ""
    headers: dict[str, str] = field(default_factory=dict)
    next_request: float = 0.0
    backed_off_at: float = 0.0
    failures: int = 0


class MirrorPool:
    def __init__(self, contact: str, beatconnect_token: str | None = None):
        if not contact:
            raise ValueError("MIRROR_CONTACT is required so mirrors can reach you")
        nekoha = Mirror(
            "nekoha",
            1.0,
            "https://mirror.nekoha.moe/api/osu/{id}",
            "https://mirror.nekoha.moe/api/beatmaps/{id}",
        )
        hinamizawa = Mirror(
            "hinamizawa",
            2.0,
            "https://mirror.hinamizawa.ai/api/osu/{id}",
            "https://mirror.hinamizawa.ai/api/v2/b/{id}",
        )
        catboy = Mirror(
            "catboy",
            2.0,
            "https://catboy.best/osu/{id}",
            "https://catboy.best/api/v2/b/{id}",
            "https://catboy.best/api/v2/s/{set_id}",
        )
        osu_direct = Mirror(
            "osu.direct",
            6.0,
            "https://osu.direct/api/osu/{id}/raw",
            "https://osu.direct/api/v2/b/{id}",
            "https://osu.direct/api/v2/s/{set_id}",
        )
        self.file_mirrors = [nekoha, hinamizawa, catboy, osu_direct]
        self.metadata_mirrors = [[nekoha, hinamizawa], [catboy, osu_direct]]
        if beatconnect_token:
            self.file_mirrors.append(
                Mirror(
                    "beatconnect",
                    1.0,
                    "https://beatconnect.io/osu/{set_id}/{id}/",
                    headers={"Token": beatconnect_token},
                )
            )
        self._lock = threading.Lock()
        self._client = httpx.Client(
            timeout=10, headers={"User-Agent": f"bobert/1.0 ({contact})"}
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
        untried = list(self.file_mirrors)
        busy = None
        while untried:
            mirror = self._claim(untried, deadline)
            untried.remove(mirror)
            url = mirror.file_url.format(id=beatmap_id, set_id=beatmapset_id)
            try:
                content = self._get(mirror, url)
            except MirrorsBusyError as error:
                busy = error
                continue
            if (
                content is not None
                and is_osu_file(content)
                and checksum in (None, hashlib.md5(content).hexdigest())
            ):
                return content
        raise busy or BeatmapUnavailableError(beatmap_id)

    def metadata(self, beatmap_id: int, patience: float) -> dict[str, Any]:
        deadline = time.monotonic() + patience
        busy = None
        for tier in self.metadata_mirrors:
            for mirror in sorted(tier, key=lambda mirror: mirror.next_request):
                try:
                    beatmap = self._beatmap(mirror, beatmap_id, deadline)
                except MirrorsBusyError as error:
                    busy = error
                    continue
                if beatmap is not None:
                    return beatmap
        raise busy or BeatmapUnavailableError(beatmap_id)

    def _beatmap(
        self, mirror: Mirror, beatmap_id: int, deadline: float
    ) -> dict[str, Any] | None:
        self._claim([mirror], deadline)
        content = self._get(mirror, mirror.beatmap_url.format(id=beatmap_id))
        if content is None:
            return None
        beatmap = json.loads(content)
        if mirror.set_url:
            self._claim([mirror], deadline)
            url = mirror.set_url.format(set_id=beatmap["beatmapset_id"])
            beatmapset = self._get(mirror, url)
            if beatmapset is None:
                return None
            beatmap["beatmapset"] = json.loads(beatmapset)
        return beatmap

    def _claim(self, mirrors: Sequence[Mirror], deadline: float) -> Mirror:
        while True:
            with self._lock:
                mirror = min(mirrors, key=lambda mirror: mirror.next_request)
                now = time.monotonic()
                ready_at = mirror.next_request
                if now >= ready_at:
                    mirror.next_request = now + mirror.interval
                    return mirror
            if ready_at > deadline:
                raise MirrorsBusyError(ready_at - now)
            time.sleep(ready_at - now)

    def _get(self, mirror: Mirror, url: str) -> bytes | None:
        started = time.monotonic()
        try:
            response = self._client.get(url, headers=mirror.headers)
        except httpx.TransportError as error:
            raise self._back_off(mirror, started, repr(error)) from error
        if response.status_code not in (200, 404):
            raise self._back_off(
                mirror,
                started,
                f"HTTP {response.status_code}",
                parse_retry_after(response.headers.get("retry-after")),
            )
        with self._lock:
            mirror.failures = 0
        return response.content if response.status_code == 200 else None

    def _back_off(
        self,
        mirror: Mirror,
        started: float,
        reason: str,
        retry_after: float | None = None,
    ) -> MirrorsBusyError:
        with self._lock:
            now = time.monotonic()
            if started >= mirror.backed_off_at:
                mirror.failures += 1
                mirror.backed_off_at = now
            backoff = min(2.0 ** (mirror.failures - 1), MAX_BACKOFF_SECONDS)
            delay = max(retry_after or 0.0, backoff)
            mirror.next_request = max(mirror.next_request, now + delay)
        log.warning("%s backoff for %.0fs: %s", mirror.name, delay, reason)
        return MirrorsBusyError(delay)
