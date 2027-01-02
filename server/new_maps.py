import asyncio
import sqlite3
import time
from collections.abc import Coroutine
from pathlib import Path
from typing import Any

import numpy as np
from starlette.concurrency import run_in_threadpool

from core.mirrors import BeatmapUnavailableError, MirrorPool
from server.osu import OsuClient, OsuUnavailableError, parse_beatmap_metadata
from server.runtime import Runtime, metadata_complete

FIRST_RETRY_SECONDS = 10 * 60
MAX_RETRY_SECONDS = 7 * 24 * 60 * 60
MIRROR_PATIENCE_SECONDS = 10.0
MAX_FOUND = 256

type Embedded = tuple[np.ndarray, dict[str, Any]]


async def shared[T](
    tasks: dict[int, asyncio.Task[T]], key: int, work: Coroutine[Any, Any, T]
) -> T:
    if key in tasks:
        work.close()
    else:
        tasks[key] = asyncio.create_task(work)
        tasks[key].add_done_callback(lambda _: tasks.pop(key))
    return await asyncio.shield(tasks[key])


class Misses:
    def __init__(self, path: Path):
        self._db = sqlite3.connect(path, isolation_level=None)
        self._db.executescript(
            """
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = NORMAL;
            CREATE TABLE IF NOT EXISTS misses (
                beatmap_id INTEGER PRIMARY KEY,
                wait INTEGER NOT NULL,
                retry_at INTEGER NOT NULL
            );
            """
        )

    def close(self) -> None:
        self._db.close()

    def waiting(self, beatmap_id: int) -> bool:
        return (
            self._db.execute(
                "SELECT 1 FROM misses WHERE beatmap_id = ? AND retry_at > ?",
                (beatmap_id, int(time.time())),
            ).fetchone()
            is not None
        )

    def add(self, beatmap_id: int) -> None:
        now = int(time.time())
        self._db.execute(
            """
            INSERT INTO misses VALUES (:id, :first, :now + :first)
            ON CONFLICT (beatmap_id) DO UPDATE SET
                wait = min(wait * 2, :longest),
                retry_at = :now + min(wait * 2, :longest)
            """,
            {
                "id": beatmap_id,
                "first": FIRST_RETRY_SECONDS,
                "longest": MAX_RETRY_SECONDS,
                "now": now,
            },
        )

    def remove(self, beatmap_id: int) -> None:
        self._db.execute("DELETE FROM misses WHERE beatmap_id = ?", (beatmap_id,))


class NewMaps:
    def __init__(self, osu: OsuClient, mirrors: MirrorPool, misses: Misses):
        self.osu = osu
        self.mirrors = mirrors
        self.misses = misses
        self._found: dict[int, dict[str, Any]] = {}
        self._finding: dict[int, asyncio.Task[dict[str, Any]]] = {}
        self._adding: dict[int, asyncio.Task[Embedded]] = {}

    async def metadata(self, beatmap_id: int) -> dict[str, Any]:
        if beatmap_id in self._found:
            return self._found[beatmap_id]
        return await shared(self._finding, beatmap_id, self._find(beatmap_id))

    async def add(self, runtime: Runtime, beatmap_id: int) -> Embedded:
        return await shared(self._adding, beatmap_id, self._add(runtime, beatmap_id))

    async def _find(self, beatmap_id: int) -> dict[str, Any]:
        if self.misses.waiting(beatmap_id):
            raise BeatmapUnavailableError(beatmap_id)
        try:
            metadata = await self._fetch_metadata(beatmap_id)
            if metadata.get("deleted_at") or not metadata_complete(metadata):
                raise BeatmapUnavailableError(beatmap_id)
        except BeatmapUnavailableError:
            self.misses.add(beatmap_id)
            raise
        self._found[beatmap_id] = metadata
        if len(self._found) > MAX_FOUND:
            self._found.pop(next(iter(self._found)))
        return metadata

    async def _fetch_metadata(self, beatmap_id: int) -> dict[str, Any]:
        try:
            return await self.osu.metadata(beatmap_id)
        except OsuUnavailableError:
            return parse_beatmap_metadata(
                await run_in_threadpool(
                    self.mirrors.metadata, beatmap_id, MIRROR_PATIENCE_SECONDS
                )
            )

    async def _add(self, runtime: Runtime, beatmap_id: int) -> Embedded:
        metadata = await self.metadata(beatmap_id)
        runtime.validate_source(beatmap_id, metadata)
        try:
            content = await run_in_threadpool(
                self.mirrors.download,
                beatmap_id,
                metadata["beatmapset_id"],
                metadata["checksum"],
                MIRROR_PATIENCE_SECONDS,
            )
            embedding = await run_in_threadpool(
                runtime.infer_and_store, beatmap_id, content, metadata
            )
        except (BeatmapUnavailableError, ValueError) as error:
            self._found.pop(beatmap_id, None)
            self.misses.add(beatmap_id)
            raise BeatmapUnavailableError(beatmap_id) from error
        self._found.pop(beatmap_id, None)
        self.misses.remove(beatmap_id)
        return embedding, metadata
