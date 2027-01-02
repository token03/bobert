from __future__ import annotations

import ctypes
import gc
import json
import math
import os
import random
import sqlite3
import threading
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Annotated, Any, Literal, Self

import numpy as np
import polars as pl
import pyarrow as pa
import torch
from parsecore_native import Beatmap
from pydantic import BaseModel, Field, model_validator

from core.artifacts import RunArtifacts, checksum, read_labels, unit_rows
from core.difficulties import COLUMNS, Difficulties, calculate_difficulties
from core.index import (
    DENSITY_WEIGHT,
    PackedEmbeddings,
    Scorer,
    from_bfloat16,
    pack_embeddings,
    read_index,
    to_bfloat16,
    unpack_embeddings,
)
from core.model import BobertEncoder
from core.modes import MODES
from server.mods import COMMON_COMBOS, ModCombo, modded_stat

RUN_DIR = Path(os.getenv("BOBERT_RUN_DIR", "/app/runs/current"))
DATA_DIR = Path(os.getenv("BOBERT_DATA_DIR", "/app/data"))
CACHE_DB = Path(os.getenv("BOBERT_CACHE_DB", "/app/cache/runtime.sqlite"))
BEATMAPS_PATH = DATA_DIR / "beatmaps.parquet"
FILTERED_SCORE_THRESHOLD = 0.1
SHORTLIST_ROWS_PER_SET = 16
COPY_SIMILARITY = 0.99
COPY_CANDIDATES = 50
COPY_CHUNK = 1024
DEFAULT_COUNTS = {5: 15, 6: 40, 7: 30, 8: 15}
DEFAULT_ERA_STARTS = (2018, 2021, 2023)
DEFAULT_FAVOURITE_PERCENTILE = 0.75
DEFAULT_MIN_FAVOURITES = 150
DEFAULT_FALLBACKS = 500
HISTOGRAM_BINS = {
    "ar": (0, 10, 1),
    "cs": (0, 10, 1),
    "bpm": (60, 320, 20),
    "total_length": (0, 480, 60),
    "stars": (0, 12, 1),
    "pp": (0, 4000, 10),
}
Status = Literal[
    "ranked",
    "approved",
    "qualified",
    "loved",
    "unranked",
    "graveyard",
    "wip",
    "pending",
]
STATUS_CODES: dict[Status, tuple[int, ...]] = {
    "ranked": (1, 2, 3),
    "approved": (2,),
    "qualified": (3,),
    "loved": (4,),
    "unranked": (-2, -1, 0),
    "graveyard": (-2,),
    "wip": (-1,),
    "pending": (0,),
}
UNKNOWN_STATUS = np.iinfo(np.int8).min
MAP_STATS = ("ar", "cs", "accuracy", "drain", "bpm", "total_length")
FILTERED_STATS = {
    "ar": "ar",
    "cs": "cs",
    "accuracy": "accuracy",
    "drain": "drain",
    "bpm": "bpm",
    "total_length": "length",
    "stars": "sr",
    "pp": "pp",
}
SUMMARY_COLUMNS = (
    "beatmapset_id",
    "artist",
    "title",
    "creator",
    "user_id",
    "version",
    "status",
    *MAP_STATS,
    "play_count",
    "ranked_date",
)
CATALOG_COLUMNS = (
    "id",
    *SUMMARY_COLUMNS,
    "difficulty_rating",
    "submitted_date",
    "favourite_count",
)
MODE_BY_LABEL = {mode.label: name for name, mode in MODES.items()}

Bound = Annotated[float | None, Field(ge=0)]
Month = Annotated[str | None, Field(pattern=r"^\d{4}-(0[1-9]|1[0-2])$")]


class RecommendFilters(BaseModel):
    min_sr: Bound = None
    max_sr: Bound = None
    min_ar: Bound = None
    max_ar: Bound = None
    min_cs: Bound = None
    max_cs: Bound = None
    min_accuracy: Bound = None
    max_accuracy: Bound = None
    min_drain: Bound = None
    max_drain: Bound = None
    min_bpm: Bound = None
    max_bpm: Bound = None
    min_length: Bound = None
    max_length: Bound = None
    status: list[Status] = Field(default_factory=list, max_length=16)
    min_date: Month = None
    max_date: Month = None
    mods: ModCombo | None = None
    min_pp: Bound = None
    max_pp: Bound = None
    exclude_same_set: bool = True

    @model_validator(mode="after")
    def check_pp_mods(self) -> Self:
        if self.mods is None and (self.min_pp is not None or self.max_pp is not None):
            raise ValueError("min_pp and max_pp require mods")
        return self


def open_cache() -> sqlite3.Connection:
    CACHE_DB.parent.mkdir(parents=True, exist_ok=True)
    cache = sqlite3.connect(CACHE_DB, isolation_level=None, check_same_thread=False)
    cache.execute("PRAGMA journal_mode = WAL")
    cache.execute("PRAGMA synchronous = NORMAL")
    return cache


def release_memory() -> None:
    gc.collect()
    pa.default_memory_pool().release_unused()
    ctypes.CDLL("libc.so.6").malloc_trim(0)


def month_number(month: str) -> int:
    return int(month.replace("-", ""))


def release_month() -> pl.Expr:
    return (
        pl.when(pl.col("status").is_in(["1", "2", "3", "4"]))
        .then(pl.coalesce("ranked_date", "submitted_date"))
        .otherwise("submitted_date")
        .str.slice(0, 7)
        .str.replace("-", "", literal=True)
        .cast(pl.Int32)
        .fill_null(0)
    )


def beatmap_summary(beatmap: dict[str, Any]) -> dict[str, Any]:
    return {
        "beatmap_id": beatmap["id"],
        "mode": MODE_BY_LABEL[beatmap["mode"]],
        "stars": beatmap["difficulty_rating"],
        "url": f"https://osu.ppy.sh/beatmaps/{beatmap['id']}",
        **{column: beatmap[column] for column in SUMMARY_COLUMNS},
    }


@dataclass(frozen=True, slots=True)
class CachedMap:
    metadata: dict[str, Any]
    embedding: np.ndarray
    density: float
    difficulties: np.ndarray


class CachedMaps:
    def __init__(self, cache: sqlite3.Connection, mode: str, version: str):
        self.cache = cache
        self.mode = mode
        self.version = version
        cache.execute(
            """
            CREATE TABLE IF NOT EXISTS maps (
                mode TEXT NOT NULL,
                beatmap_id INTEGER NOT NULL,
                version TEXT NOT NULL,
                embedding BLOB NOT NULL,
                density REAL NOT NULL,
                difficulties BLOB NOT NULL,
                metadata TEXT NOT NULL,
                PRIMARY KEY (mode, beatmap_id)
            )
            """
        )
        cache.execute(
            "DELETE FROM maps WHERE mode = ? AND version != ?", (mode, version)
        )

    def load(self) -> dict[int, CachedMap]:
        rows = self.cache.execute(
            """
            SELECT beatmap_id, metadata, embedding, density, difficulties
            FROM maps WHERE mode = ?
            """,
            (self.mode,),
        )
        return {
            beatmap_id: CachedMap(
                json.loads(metadata),
                from_bfloat16(np.frombuffer(embedding, dtype=np.uint16)),
                density,
                np.frombuffer(difficulties, dtype=np.uint16),
            )
            for beatmap_id, metadata, embedding, density, difficulties in rows
        }

    def add(self, beatmap_id: int, cached: CachedMap) -> None:
        self.cache.execute(
            "INSERT OR REPLACE INTO maps VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                self.mode,
                beatmap_id,
                self.version,
                to_bfloat16(cached.embedding).tobytes(),
                cached.density,
                cached.difficulties.tobytes(),
                json.dumps(cached.metadata),
            ),
        )


class Candidates:
    def __init__(
        self,
        mode: str,
        embeddings: PackedEmbeddings,
        densities: np.ndarray,
        metadata: pl.DataFrame,
        scorer: Scorer,
        difficulties: Difficulties,
    ):
        columns = metadata.select(
            pl.col("beatmapset_id").fill_null(-1),
            pl.col(*MAP_STATS).cast(pl.Float32).fill_null(float("nan")),
            pl.col("status").cast(pl.Int8, strict=False).fill_null(UNKNOWN_STATUS),
            release_month().alias("release_month"),
        )
        self.mode = mode
        self.embeddings = embeddings
        self.penalties = -DENSITY_WEIGHT * densities.astype(np.float32)
        self.metadata = metadata
        self.scorer = scorer
        self.difficulties = difficulties
        self.ids = metadata["id"].to_numpy()
        self.id_order = np.argsort(self.ids)
        self.set_ids = columns["beatmapset_id"].to_numpy()
        self.map_stats = {stat: columns[stat].to_numpy() for stat in MAP_STATS}
        self.statuses = columns["status"].to_numpy()
        self.release_months = columns["release_month"].to_numpy()
        self.recommendable = (self.set_ids != -1) & np.isfinite(self.stat("stars"))

    def row(self, beatmap_id: int) -> int | None:
        position = np.searchsorted(self.ids, beatmap_id, sorter=self.id_order)
        if position == len(self.ids):
            return None
        row = int(self.id_order[position])
        return row if self.ids[row] == beatmap_id else None

    def vectors(self, rows: list[int]) -> np.ndarray:
        return unpack_embeddings(self.embeddings, np.array(rows, dtype=np.int64))

    def beatmap(self, row: int) -> dict[str, Any]:
        return self.metadata.row(row, named=True)

    def has_status(self, statuses: list[Status]) -> np.ndarray:
        codes = [code for status in statuses for code in STATUS_CODES[status]]
        return np.isin(self.statuses, codes)

    def stat(self, name: str, mods: str = "nm") -> np.ndarray:
        if name in self.map_stats:
            return modded_stat(name, self.map_stats[name], self.mode, mods)
        return self.difficulties.column(name, mods)

    def histograms(self, mods: str) -> dict[str, dict[str, Any]]:
        result = {}
        for name, (low, high, width) in HISTOGRAM_BINS.items():
            if name == "ar":
                hardest = modded_stat(name, np.float32(high), self.mode, mods)
                high = max(high, math.ceil(hardest))
            values = self.stat(name, mods)
            values = values[~np.isnan(values)].clip(low, high)
            counts, _ = np.histogram(values, np.arange(low, high + width, width))
            result[name] = {"min": low, "width": width, "counts": counts.tolist()}
        return result

    def eligible(
        self, filters: RecommendFilters, source_ids: list[int], source_sets: list[int]
    ) -> np.ndarray:
        eligible = self.recommendable & ~np.isin(self.ids, source_ids)
        if filters.exclude_same_set:
            eligible &= ~np.isin(self.set_ids, source_sets)
        for name, field in FILTERED_STATS.items():
            minimum = getattr(filters, f"min_{field}")
            maximum = getattr(filters, f"max_{field}")
            if minimum is None and maximum is None:
                continue
            values = self.stat(name, filters.mods or "nm")
            if minimum is not None:
                eligible &= values >= minimum
            if maximum is not None:
                eligible &= values <= maximum
        if filters.status:
            eligible &= self.has_status(filters.status)
        if filters.min_date:
            eligible &= self.release_months >= month_number(filters.min_date)
        if filters.max_date:
            eligible &= self.release_months <= month_number(filters.max_date)
        return eligible

    def best_per_set(
        self, query: np.ndarray, eligible: np.ndarray, count: int
    ) -> tuple[np.ndarray, np.ndarray]:
        rows = np.flatnonzero(eligible)
        if len(rows) > len(self.ids) * FILTERED_SCORE_THRESHOLD:
            scores = self.scorer(self.embeddings, query)[rows]
        else:
            scores = self.scorer(self.embeddings, query, rows)
        scores += self.penalties[rows]
        size = count * SHORTLIST_ROWS_PER_SET
        while size < len(rows):
            shortlist = np.argpartition(scores, -size)[-size:]
            if len(np.unique(self.set_ids[rows[shortlist]])) >= count:
                rows, scores = rows[shortlist], scores[shortlist]
                break
            size *= 4
        order = np.lexsort((rows, scores))[::-1]
        rows, scores = rows[order], scores[order]
        _, first_of_set = np.unique(self.set_ids[rows], return_index=True)
        best = np.sort(first_of_set)[:count]
        return rows[best], scores[best]


@dataclass(frozen=True, slots=True)
class Hit:
    score: float
    pool: Candidates
    row: int


class DefaultMaps:
    def __init__(self, metadata: pl.DataFrame):
        released = metadata.filter(
            pl.col("status").is_in(["1", "4"]), pl.col("beatmapset_id").is_not_null()
        )
        year = pl.coalesce("ranked_date", "submitted_date").str.slice(0, 4)
        favourites = pl.col("favourite_count")
        popular = (
            released.sort("difficulty_rating", descending=True)
            .unique("beatmapset_id", keep="first", maintain_order=True)
            .with_columns(
                star=pl.col("difficulty_rating").floor().cast(pl.Int32),
                year=year.cast(pl.Int32),
            )
            .filter(pl.col("star").is_in(list(DEFAULT_COUNTS)))
            .filter(
                favourites.rank("average").over("year") / pl.len().over("year")
                >= DEFAULT_FAVOURITE_PERCENTILE,
                favourites >= DEFAULT_MIN_FAVOURITES,
            )
            .with_columns(
                era=pl.sum_horizontal(
                    pl.col("year") >= start for start in DEFAULT_ERA_STARTS
                )
            )
            .sort("id")
        )
        self.pools = {
            star: [
                [
                    beatmap_summary(beatmap)
                    for beatmap in popular.filter(star=star, era=era).iter_rows(
                        named=True
                    )
                ]
                for era in range(len(DEFAULT_ERA_STARTS) + 1)
            ]
            for star in DEFAULT_COUNTS
        }
        self.fallbacks = [
            beatmap_summary(beatmap)
            for beatmap in released.sort(
                "favourite_count",
                "difficulty_rating",
                descending=True,
                nulls_last=True,
            )
            .unique("beatmapset_id", keep="first", maintain_order=True)
            .head(DEFAULT_FALLBACKS)
            .iter_rows(named=True)
        ]

    def sample(self, seed: int | None) -> list[dict[str, Any]]:
        rng = random.Random(seed)
        picks = []
        for star, count in DEFAULT_COUNTS.items():
            queues = [rng.sample(pool, len(pool)) for pool in self.pools[star]]
            rng.shuffle(queues)
            wanted = len(picks) + count
            while len(picks) < wanted and any(queues):
                for queue in queues:
                    if queue and len(picks) < wanted:
                        picks.append(queue.pop())
        used = {beatmap["beatmapset_id"] for beatmap in picks}
        unused = [
            beatmap
            for beatmap in self.fallbacks
            if beatmap["beatmapset_id"] not in used
        ]
        missing = sum(DEFAULT_COUNTS.values()) - len(picks)
        picks += rng.sample(unused, min(len(unused), missing))
        rng.shuffle(picks)
        return picks


def index_metadata(mode: str, ids: np.ndarray, stars: np.ndarray) -> pl.DataFrame:
    label = MODES[mode].label
    catalog = (
        pl.scan_parquet(BEATMAPS_PATH)
        .filter(pl.col("mode") == label)
        .select(CATALOG_COLUMNS)
    )
    return (
        pl.LazyFrame({"id": ids, "stars": stars})
        .join(catalog, on="id", how="left", maintain_order="left")
        .with_columns(
            mode=pl.lit(label),
            difficulty_rating=pl.coalesce(
                pl.col("stars").fill_nan(None), "difficulty_rating"
            ),
        )
        .drop("stars")
        .collect()
    )


class Runtime:
    def __init__(
        self,
        artifacts: RunArtifacts,
        cache: sqlite3.Connection,
        inference_lock: threading.Lock,
    ):
        self.artifacts = artifacts
        self.mode = artifacts.mode
        self.labels = read_labels(artifacts)
        self.index = read_index(artifacts)
        self.inference_lock = inference_lock
        difficulties = Difficulties.from_file(artifacts.difficulties, self.index.ids)
        metadata = index_metadata(
            self.mode, self.index.ids, difficulties.column("stars", "nm")
        )
        self.defaults = DefaultMaps(metadata)
        self.static = Candidates(
            self.mode,
            self.index.packed,
            self.index.densities,
            metadata,
            self.index.scorer,
            difficulties,
        )
        self.dynamic: Candidates | None = None
        self.dynamic_lock = threading.Lock()
        version = f"{checksum(artifacts.model)}:{','.join(COLUMNS)}"
        self.cached_maps = CachedMaps(cache, self.mode, version)
        self.dynamic_maps = {
            beatmap_id: cached
            for beatmap_id, cached in self.cached_maps.load().items()
            if self.static.row(beatmap_id) is None
        }
        if self.dynamic_maps:
            self.build_dynamic()
        self._histograms: dict[str, dict[str, Any]] = {}

    def build_dynamic(self) -> None:
        cached = list(self.dynamic_maps.values())
        difficulties = Difficulties.from_rows(
            np.stack([entry.difficulties for entry in cached])
        )
        metadata = pl.DataFrame(
            [entry.metadata for entry in cached],
            schema=self.static.metadata.schema,
            strict=False,
        ).with_columns(difficulty_rating=difficulties.column("stars", "nm"))
        self.dynamic = Candidates(
            self.mode,
            pack_embeddings(
                np.stack([entry.embedding for entry in cached]), self.index.format
            ),
            np.array([entry.density for entry in cached]),
            metadata,
            self.index.scorer,
            difficulties,
        )

    @cached_property
    def model(self) -> BobertEncoder:
        return BobertEncoder.from_pretrained(
            self.artifacts.directory, torch.device("cpu")
        )

    def add(self, content: bytes, metadata: dict[str, Any]) -> None:
        beatmap_id = metadata["id"]
        with self.inference_lock:
            raw = self.model.embed_osu_bytes(content, beatmap_id=beatmap_id)
        if not np.isfinite(raw).all():
            raise ValueError(f"beatmap {beatmap_id} produced an invalid embedding")
        embedding = from_bfloat16(to_bfloat16(raw))
        cached = CachedMap(
            metadata,
            embedding,
            self.index.density(embedding),
            calculate_difficulties(Beatmap(content)),
        )
        self.cached_maps.add(beatmap_id, cached)
        with self.dynamic_lock:
            self.dynamic_maps[beatmap_id] = cached
            self.build_dynamic()

    def pools(self) -> list[Candidates]:
        return [pool for pool in (self.static, self.dynamic) if pool is not None]

    def find(self, beatmap_id: int) -> tuple[Candidates, int] | None:
        for pool in self.pools():
            if (row := pool.row(beatmap_id)) is not None:
                return pool, row
        return None

    def histograms(self, mods: str) -> dict[str, Any]:
        if mods not in self._histograms:
            self._histograms[mods] = self.static.histograms(mods)
        return self._histograms[mods]

    def default_maps(self, seed: int | None, mods: str | None) -> list[dict[str, Any]]:
        return self.with_difficulties(self.defaults.sample(seed), mods)

    def with_difficulties(
        self, summaries: list[dict[str, Any]], mods: str | None
    ) -> list[dict[str, Any]]:
        combos = dict.fromkeys((*COMMON_COMBOS, mods or "nm"))
        difficulties: dict[int, dict[str, dict[str, float | None]]] = {
            summary["beatmap_id"]: {combo: {} for combo in combos}
            for summary in summaries
        }
        for pool in self.pools():
            rows = {
                beatmap_id: row
                for beatmap_id in difficulties
                if (row := pool.row(beatmap_id)) is not None
            }
            if not rows:
                continue
            for combo in combos:
                for stat in ("stars", "pp"):
                    values = pool.difficulties.values(stat, combo, list(rows.values()))
                    for beatmap_id, value in zip(rows, values):
                        difficulties[beatmap_id][combo][stat] = value
        return [
            {**summary, "difficulties": difficulties[summary["beatmap_id"]]}
            for summary in summaries
        ]

    def search(
        self,
        sources: list[tuple[Candidates, int]],
        filters: RecommendFilters,
        *,
        top_k: int,
        offset: int,
        distinct: bool,
    ) -> list[dict[str, Any]]:
        source_vectors = np.stack([pool.vectors([row])[0] for pool, row in sources])
        query = unit_rows(source_vectors.mean(axis=0))
        source_ids = [int(pool.ids[row]) for pool, row in sources]
        source_sets = [int(pool.set_ids[row]) for pool, row in sources]
        wanted = offset + top_k
        spare = max(COPY_CANDIDATES, wanted // 20) if distinct else 0
        count = wanted + spare
        best_by_set: dict[int, Hit] = {}
        for pool in self.pools():
            eligible = pool.eligible(filters, source_ids, source_sets)
            rows, scores = pool.best_per_set(query, eligible, count)
            for row, score in zip(rows.tolist(), scores.tolist()):
                set_id = int(pool.set_ids[row])
                if set_id not in best_by_set or score > best_by_set[set_id].score:
                    best_by_set[set_id] = Hit(score, pool, row)
        hits = sorted(best_by_set.values(), key=lambda hit: hit.score, reverse=True)
        hits = hits[:count]
        if distinct and hits:
            hits = drop_copies(hits, source_vectors)
        page = hits[offset:wanted]
        summaries = self.with_difficulties(
            [beatmap_summary(hit.pool.beatmap(hit.row)) for hit in page], filters.mods
        )
        return [
            {**summary, "score": float(hit.score - hit.pool.penalties[hit.row])}
            for summary, hit in zip(summaries, page)
        ]


def drop_copies(hits: list[Hit], source_vectors: np.ndarray) -> list[Hit]:
    vectors = np.empty((len(hits), source_vectors.shape[1]), dtype=np.float32)
    for pool in {hit.pool for hit in hits}:
        positions = [i for i, hit in enumerate(hits) if hit.pool is pool]
        vectors[positions] = pool.vectors([hits[i].row for i in positions])
    ranked = np.array(
        [hit.pool.statuses[hit.row] in STATUS_CODES["ranked"] for hit in hits]
    )
    ids = np.array([hit.pool.ids[hit.row] for hit in hits])
    priority = np.lexsort((ids, ~ranked))
    vectors = vectors[priority]
    dropped = (vectors @ source_vectors.T).max(axis=1) >= COPY_SIMILARITY
    for start in range(0, len(vectors), COPY_CHUNK):
        similarity = vectors[start : start + COPY_CHUNK] @ vectors[start:].T
        for first, second in np.argwhere(similarity >= COPY_SIMILARITY) + start:
            if first < second and not dropped[first]:
                dropped[second] = True
    return [hits[position] for position in np.sort(priority[~dropped])]
