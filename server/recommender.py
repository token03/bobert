from __future__ import annotations

import asyncio
import sqlite3
import threading
import time
from collections.abc import Callable, Coroutine
from typing import Annotated, Any, Self

import polars as pl
from pydantic import BaseModel, Field, model_validator
from starlette.concurrency import run_in_threadpool

from core.artifacts import validate_run
from core.mirrors import BeatmapUnavailableError, MirrorPool
from core.modes import MODES, ModeName
from server.mods import mod_combo
from server.osu import OsuClient, OsuUnavailableError, parse_beatmap
from server.plays import group_plays
from server.runtime import (
    BEATMAPS_PATH,
    MODE_BY_LABEL,
    RUN_DIR,
    RecommendFilters,
    Runtime,
    beatmap_summary,
    release_memory,
)

MAX_TOP_K = 1000
MAX_DEPTH = 5000
MAX_SOURCES = 100
MAX_UNINDEXED_SOURCES = 5
FIRST_RETRY_SECONDS = 10 * 60
MAX_RETRY_SECONDS = 7 * 24 * 60 * 60
MIRROR_PATIENCE_SECONDS = 10.0
MAX_FOUND = 256
REQUIRED_FIELDS = (
    "title",
    "creator",
    "version",
    "difficulty_rating",
    "bpm",
    "total_length",
)


class InvalidRequestError(ValueError):
    pass


class RecommendRequest(BaseModel):
    mode: ModeName | None = None
    beatmap_ids: list[Annotated[int, Field(gt=0)]] = Field(
        min_length=1, max_length=MAX_SOURCES
    )
    top_k: int = Field(default=20, ge=1, le=MAX_TOP_K)
    offset: int = Field(default=0, ge=0)
    filters: RecommendFilters = Field(default_factory=RecommendFilters)
    distinct: bool = False

    @model_validator(mode="after")
    def check_depth(self) -> Self:
        if self.offset + self.top_k > MAX_DEPTH:
            raise ValueError(f"offset + top_k must be at most {MAX_DEPTH}")
        return self


async def shared[T](
    tasks: dict[int, asyncio.Task[T]],
    key: int,
    work: Callable[[], Coroutine[Any, Any, T]],
) -> T:
    def finish(task: asyncio.Task[T]) -> None:
        del tasks[key]
        if not task.cancelled():
            task.exception()

    if key not in tasks:
        tasks[key] = asyncio.create_task(work())
        tasks[key].add_done_callback(finish)
    return await asyncio.shield(tasks[key])


class Misses:
    def __init__(self, cache: sqlite3.Connection):
        self._cache = cache
        cache.execute(
            """
            CREATE TABLE IF NOT EXISTS misses (
                beatmap_id INTEGER PRIMARY KEY,
                wait INTEGER NOT NULL,
                retry_at INTEGER NOT NULL
            )
            """
        )

    def waiting(self, beatmap_id: int) -> bool:
        row = self._cache.execute(
            "SELECT 1 FROM misses WHERE beatmap_id = ? AND retry_at > ?",
            (beatmap_id, int(time.time())),
        ).fetchone()
        return row is not None

    def add(self, beatmap_id: int) -> None:
        self._cache.execute(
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
                "now": int(time.time()),
            },
        )

    def remove(self, beatmap_id: int) -> None:
        self._cache.execute("DELETE FROM misses WHERE beatmap_id = ?", (beatmap_id,))


class Recommender:
    def __init__(self, osu: OsuClient, mirrors: MirrorPool, cache: sqlite3.Connection):
        self.osu = osu
        self.mirrors = mirrors
        self.misses = Misses(cache)
        self.catalog_modes = (
            pl.scan_parquet(BEATMAPS_PATH).select("id", "mode").collect()
        )
        self.runtimes: dict[str, Runtime] = {}
        inference_lock = threading.Lock()
        for mode, artifacts in validate_run(RUN_DIR).items():
            self.runtimes[mode] = Runtime(artifacts, cache, inference_lock)
            release_memory()
        self._found: dict[int, dict[str, Any]] = {}
        self._finding: dict[int, asyncio.Task[dict[str, Any]]] = {}
        self._adding: dict[int, asyncio.Task[None]] = {}

    def runtime(self, mode: str) -> Runtime:
        if mode not in self.runtimes:
            raise InvalidRequestError(f"mode {mode} is unavailable")
        return self.runtimes[mode]

    async def recommend(self, request: RecommendRequest) -> dict[str, Any]:
        beatmap_ids = list(dict.fromkeys(request.beatmap_ids))
        mode = request.mode or await self._find_mode(beatmap_ids[0])
        runtime = self.runtime(mode)
        unindexed = [
            beatmap_id for beatmap_id in beatmap_ids if runtime.find(beatmap_id) is None
        ]
        if unindexed:
            self._check_modes(mode, unindexed)
        if len(unindexed) > MAX_UNINDEXED_SOURCES:
            raise InvalidRequestError(
                f"at most {MAX_UNINDEXED_SOURCES} unindexed beatmaps per request"
            )
        await asyncio.gather(
            *(self._add_shared(runtime, beatmap_id) for beatmap_id in unindexed)
        )
        response = await run_in_threadpool(self._search, runtime, beatmap_ids, request)
        return {**response, "mode": mode, "misses": len(unindexed)}

    def _search(
        self, runtime: Runtime, beatmap_ids: list[int], request: RecommendRequest
    ) -> dict[str, Any]:
        sources = [runtime.find(beatmap_id) for beatmap_id in beatmap_ids]
        summaries = runtime.with_difficulties(
            [beatmap_summary(pool.beatmap(row)) for pool, row in sources],
            request.filters.mods,
        )
        return {
            "sources": [
                {"beatmap_id": summary["beatmap_id"], "metadata": summary}
                for summary in summaries
            ],
            "results": runtime.search(
                sources,
                request.filters,
                top_k=request.top_k,
                offset=request.offset,
                distinct=request.distinct,
            ),
        }

    async def groups(
        self, mode: str, plays: list[tuple[int, list[str]]]
    ) -> dict[str, Any]:
        return await run_in_threadpool(self._group, self.runtime(mode), plays)

    def _group(
        self, runtime: Runtime, plays: list[tuple[int, list[str]]]
    ) -> dict[str, Any]:
        found = {beatmap_id: runtime.find(beatmap_id) for beatmap_id, _ in plays}
        missing = [beatmap_id for beatmap_id, source in found.items() if source is None]
        sources = {
            beatmap_id: source
            for beatmap_id, source in found.items()
            if source is not None
        }
        indexed = [
            (beatmap_id, mods) for beatmap_id, mods in plays if beatmap_id in sources
        ]
        embeddings = {
            beatmap_id: pool.vectors([row])[0]
            for beatmap_id, (pool, row) in sources.items()
        }
        ss_pp = []
        for beatmap_id, mods in indexed:
            pool, row = sources[beatmap_id]
            ss_pp.append(pool.difficulties.value("pp", mod_combo(mods), row))
        return {
            "groups": [
                {"label": label, "mods": mods, "beatmap_ids": ids}
                for label, mods, ids in group_plays(indexed, embeddings, runtime.labels)
            ],
            "sources": [
                beatmap_summary(pool.beatmap(row)) for pool, row in sources.values()
            ],
            "missing": missing,
            "ss_pp": [pp for pp in ss_pp if pp is not None],
        }

    async def _find_mode(self, beatmap_id: int) -> str:
        known = self.catalog_modes.filter(id=beatmap_id)
        if known.height:
            return MODE_BY_LABEL[known["mode"].item()]
        for mode, runtime in self.runtimes.items():
            if runtime.find(beatmap_id) is not None:
                return mode
        metadata = await self._metadata(beatmap_id)
        return MODE_BY_LABEL[metadata["mode"]]

    def _check_modes(self, mode: str, beatmap_ids: list[int]) -> None:
        wrong = self.catalog_modes.filter(
            pl.col("id").is_in(beatmap_ids), pl.col("mode") != MODES[mode].label
        )
        if wrong.height:
            beatmap_id, label = wrong.row(0)
            raise wrong_mode(beatmap_id, MODE_BY_LABEL[label], mode)

    async def _metadata(self, beatmap_id: int) -> dict[str, Any]:
        if beatmap_id in self._found:
            return self._found[beatmap_id]
        return await shared(self._finding, beatmap_id, lambda: self._find(beatmap_id))

    async def _find(self, beatmap_id: int) -> dict[str, Any]:
        if self.misses.waiting(beatmap_id):
            raise BeatmapUnavailableError(beatmap_id)
        try:
            metadata = await self._fetch_metadata(beatmap_id)
            complete = all(metadata[field] is not None for field in REQUIRED_FIELDS)
            if metadata["deleted_at"] or not complete:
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
            beatmap = await run_in_threadpool(
                self.mirrors.metadata, beatmap_id, MIRROR_PATIENCE_SECONDS
            )
            return parse_beatmap(beatmap)

    async def _add_shared(self, runtime: Runtime, beatmap_id: int) -> None:
        await shared(self._adding, beatmap_id, lambda: self._add(runtime, beatmap_id))

    async def _add(self, runtime: Runtime, beatmap_id: int) -> None:
        metadata = await self._metadata(beatmap_id)
        mode = MODE_BY_LABEL[metadata["mode"]]
        if mode != runtime.mode:
            raise wrong_mode(beatmap_id, mode, runtime.mode)
        try:
            content = await run_in_threadpool(
                self.mirrors.download,
                beatmap_id,
                metadata["beatmapset_id"],
                metadata["checksum"],
                MIRROR_PATIENCE_SECONDS,
            )
            await run_in_threadpool(runtime.add, content, metadata)
        except (BeatmapUnavailableError, ValueError) as error:
            self._found.pop(beatmap_id, None)
            self.misses.add(beatmap_id)
            raise BeatmapUnavailableError(beatmap_id) from error
        self._found.pop(beatmap_id, None)
        self.misses.remove(beatmap_id)


def wrong_mode(beatmap_id: int, actual: str, requested: str) -> InvalidRequestError:
    return InvalidRequestError(
        f"beatmap {beatmap_id} belongs to {actual}, not {requested}"
    )
