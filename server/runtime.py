from __future__ import annotations

import ctypes
import gc
import json
import math
import os
import random
import sqlite3
import sys
import threading
import time
from collections.abc import Collection
from dataclasses import dataclass
from datetime import UTC, datetime
from math import isnan
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa
import torch
from parsecore_native import Beatmap

from core.artifacts import RunArtifacts, checksum, read_labels, validate_run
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
from server.mod_stats import modded_stat
from server.mods import COMMON_COMBOS

RUN_DIR = Path(os.getenv("BOBERT_RUN_DIR", "/app/runs/current"))
DATA_DIR = Path(os.getenv("BOBERT_DATA_DIR", "/app/data"))
CACHE_DB = Path(os.getenv("BOBERT_CACHE_DB", "/app/cache/runtime.sqlite"))
BEATMAPS_PATH = DATA_DIR / "beatmaps.parquet"
FILTERED_SCORE_THRESHOLD = 0.1
SHORTLIST_ROWS_PER_SET = 16
COPY_SIMILARITY = 0.99
COPY_CANDIDATES = 50
COPY_CHUNK = 1024
DEFAULT_COUNTS = (15, 40, 30, 15)
DEFAULT_ERA_STARTS = (2018, 2021, 2023)
DEFAULT_FAVOURITE_PERCENTILE = 0.75
DEFAULT_MIN_FAVOURITES = 150
RANKED_STATUS_VALUES = {"1", "2", "3", "4", "ranked", "approved", "qualified", "loved"}
HISTOGRAM_BINS = {
    "ar": (0, 10, 1),
    "cs": (0, 10, 1),
    "bpm": (60, 320, 20),
    "total_length": (0, 480, 60),
    "stars": (0, 12, 1),
    "pp": (0, 4000, 10),
}
STATUS_GROUPS = {
    "ranked": {"1", "2", "3", "ranked", "approved", "qualified"},
    "loved": {"4", "loved"},
    "unranked": {"-2", "-1", "0", "graveyard", "wip", "pending"},
}
SEARCH_COLUMNS = [
    "id",
    "beatmapset_id",
    "user_id",
    "artist",
    "title",
    "creator",
    "version",
    "mode",
    "status",
    "ranked",
    "difficulty_rating",
    "ar",
    "cs",
    "accuracy",
    "drain",
    "bpm",
    "total_length",
    "hit_length",
    "url",
    "last_updated",
    "ranked_date",
    "submitted_date",
    "favourite_count",
    "play_count",
]


FILTER_RANGES = {
    "ar": ("min_ar", "max_ar"),
    "cs": ("min_cs", "max_cs"),
    "accuracy": ("min_accuracy", "max_accuracy"),
    "drain": ("min_drain", "max_drain"),
    "bpm": ("min_bpm", "max_bpm"),
    "total_length": ("min_length", "max_length"),
}
DIFFICULTY_FILTER_RANGES = {
    "stars": ("min_sr", "max_sr"),
    "pp": ("min_pp", "max_pp"),
}


def _release_memory() -> None:
    gc.collect()
    pa.default_memory_pool().release_unused()
    if sys.platform == "linux":
        ctypes.CDLL("libc.so.6").malloc_trim(0)


def _status_match_expr(accepted: Collection[str]) -> pl.Expr:
    values = list(accepted)
    status = (
        pl.col("status").cast(pl.String, strict=False).fill_null("").str.to_lowercase()
    )
    ranked = (
        pl.col("ranked").cast(pl.String, strict=False).fill_null("").str.to_lowercase()
    )
    return status.is_in(values) | ranked.is_in(values)


def _release_date_expr() -> pl.Expr:
    ranked = _status_match_expr(RANKED_STATUS_VALUES)
    return (
        pl.when(ranked & pl.col("ranked_date").is_not_null())
        .then(pl.col("ranked_date"))
        .otherwise(pl.col("submitted_date"))
        .cast(pl.String, strict=False)
        .str.to_datetime(strict=False, time_zone="UTC")
        .dt.epoch("us")
        .fill_null(np.iinfo(np.int64).min)
    )


@dataclass(frozen=True, slots=True)
class CachedEmbedding:
    beatmap_id: int
    embedding: np.ndarray
    density: float
    difficulties: np.ndarray
    metadata: dict[str, Any]


@dataclass(frozen=True, slots=True)
class Candidates:
    ids: np.ndarray
    rows: dict[int, int]
    embeddings: PackedEmbeddings
    penalties: np.ndarray
    scorer: Scorer
    metadata: pl.DataFrame
    set_ids: np.ndarray
    recommendable: np.ndarray
    mode: str
    stars: np.ndarray
    difficulties: Difficulties
    raw_stats: dict[str, np.ndarray]
    status_groups: dict[str, np.ndarray]
    release_dates: np.ndarray

    @classmethod
    def build(
        cls,
        embeddings: PackedEmbeddings,
        penalties: np.ndarray,
        metadata: pl.DataFrame,
        scorer: Scorer,
        mode: str,
        difficulties: Difficulties,
    ) -> Candidates:
        set_ids = metadata["beatmapset_id"].fill_null(-1).to_numpy().astype(np.int64)
        stars = difficulties.column("stars", "nm")
        columns = metadata.select(
            *(
                pl.col(column).cast(pl.Float32, strict=False).fill_null(float("nan"))
                for column in FILTER_RANGES
            ),
            *(
                _status_match_expr(accepted).alias(group)
                for group, accepted in STATUS_GROUPS.items()
            ),
            _release_date_expr().alias("release_date"),
        )
        return cls(
            ids=metadata["id"].to_numpy(),
            rows={beatmap_id: row for row, beatmap_id in enumerate(metadata["id"])},
            embeddings=embeddings,
            penalties=-penalties.astype(np.float32),
            scorer=scorer,
            metadata=metadata,
            set_ids=set_ids,
            recommendable=(set_ids != -1) & np.isfinite(stars),
            mode=mode,
            stars=stars,
            difficulties=difficulties,
            raw_stats={column: columns[column].to_numpy() for column in FILTER_RANGES},
            status_groups={group: columns[group].to_numpy() for group in STATUS_GROUPS},
            release_dates=columns["release_date"].to_numpy(),
        )

    def vectors(self, rows: list[int]) -> np.ndarray:
        return unpack_embeddings(self.embeddings, np.array(rows, dtype=np.int64))

    def stat(self, name: str, mods: str) -> np.ndarray:
        if name in FILTER_RANGES:
            return modded_stat(name, self.raw_stats[name], self.mode, mods)
        if name == "stars" and mods == "nm":
            return self.stars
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

    def status_mask(self, status: str) -> np.ndarray:
        if status in self.status_groups:
            return self.status_groups[status]
        return self.metadata.select(_status_match_expr({status}))[:, 0].to_numpy()

    def eligible(
        self, filters: Any, source_ids: list[int], source_set_ids: list[int]
    ) -> np.ndarray:
        eligible = self.recommendable & ~np.isin(self.ids, source_ids)
        if filters.exclude_same_set:
            eligible &= ~np.isin(self.set_ids, source_set_ids)
        ranges = FILTER_RANGES | DIFFICULTY_FILTER_RANGES
        for name, (minimum_field, maximum_field) in ranges.items():
            minimum = getattr(filters, minimum_field)
            maximum = getattr(filters, maximum_field)
            if minimum is None and maximum is None:
                continue
            values = self.stat(name, filters.mods or "nm")
            if minimum is not None:
                eligible &= values >= minimum
            if maximum is not None:
                eligible &= values <= maximum
        if filters.status:
            eligible &= np.logical_or.reduce(
                [self.status_mask(status.lower()) for status in filters.status]
            )
        if filters.min_date:
            eligible &= self.release_dates >= month_start_us(filters.min_date)
        if filters.max_date:
            eligible &= self.release_dates < month_end_exclusive_us(filters.max_date)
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


def mean_embedding(embeddings: list[np.ndarray]) -> np.ndarray:
    vectors = np.asarray(embeddings, dtype=np.float32)
    if vectors.ndim != 2 or not len(vectors):
        raise ValueError("embeddings must be a non-empty matrix")
    combined = vectors.mean(axis=0)
    norm = float(np.linalg.norm(combined))
    if not np.isfinite(combined).all() or not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError("combined embedding is invalid")
    return np.asarray(combined / norm, dtype=np.float32)


def _cached_embedding(
    beatmap_id: int,
    blob: bytes,
    density: float,
    difficulties: bytes,
    metadata_json: str,
) -> CachedEmbedding:
    return CachedEmbedding(
        int(beatmap_id),
        from_bfloat16(np.frombuffer(blob, dtype=np.uint16)),
        float(density),
        np.frombuffer(difficulties, dtype=np.uint16),
        json.loads(metadata_json),
    )


class SQLiteCache:
    def __init__(self, path: Path, run_id: str):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS cache_metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            row = conn.execute(
                "SELECT value FROM cache_metadata WHERE key = 'run_id'"
            ).fetchone()
            if row is not None and row[0] != run_id:
                conn.execute("DROP TABLE IF EXISTS embeddings")
                conn.execute("DROP TABLE IF EXISTS unavailable_beatmaps")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS embeddings (beatmap_id INTEGER PRIMARY KEY, embedding BLOB NOT NULL, density REAL NOT NULL, difficulties BLOB NOT NULL, metadata_json TEXT NOT NULL, created_at INTEGER NOT NULL)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS unavailable_beatmaps (beatmap_id INTEGER PRIMARY KEY, reason TEXT NOT NULL, created_at INTEGER NOT NULL)"
            )
            conn.execute(
                "INSERT OR REPLACE INTO cache_metadata (key, value) VALUES ('run_id', ?)",
                (run_id,),
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def get(self, beatmap_id: int) -> CachedEmbedding | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT embedding, density, difficulties, metadata_json FROM embeddings WHERE beatmap_id = ?",
                (int(beatmap_id),),
            ).fetchone()
        if row is None:
            return None
        return _cached_embedding(beatmap_id, *row)

    def list_all(self) -> list[CachedEmbedding]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT beatmap_id, embedding, density, difficulties, metadata_json FROM embeddings"
            ).fetchall()
        return [_cached_embedding(*row) for row in rows]

    def upsert(self, entry: CachedEmbedding) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO embeddings (beatmap_id, embedding, density, difficulties, metadata_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    entry.beatmap_id,
                    to_bfloat16(entry.embedding).tobytes(),
                    entry.density,
                    entry.difficulties.tobytes(),
                    json.dumps(entry.metadata, separators=(",", ":")),
                    int(time.time()),
                ),
            )

    def delete(self, beatmap_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM embeddings WHERE beatmap_id = ?", (beatmap_id,))

    def is_unavailable(self, beatmap_id: int) -> bool:
        with self._connect() as conn:
            return (
                conn.execute(
                    "SELECT 1 FROM unavailable_beatmaps WHERE beatmap_id = ?",
                    (beatmap_id,),
                ).fetchone()
                is not None
            )

    def mark_unavailable(self, beatmap_id: int, reason: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO unavailable_beatmaps (beatmap_id, reason, created_at) VALUES (?, ?, ?)",
                (beatmap_id, reason, int(time.time())),
            )


def mode_beatmaps(mode: str, ids: list[int], stars: np.ndarray) -> pl.DataFrame:
    calculated = pl.DataFrame({"id": ids, "stars": stars}).with_columns(
        pl.col("stars").fill_nan(None)
    )
    return (
        pl.scan_parquet(BEATMAPS_PATH)
        .select(SEARCH_COLUMNS)
        .filter(pl.col("mode") == MODES[mode].label)
        .join(calculated.lazy(), on="id", how="left")
        .with_columns(difficulty_rating=pl.coalesce("stars", "difficulty_rating"))
        .drop("stars")
        .collect()
    )


class Runtime:
    def __init__(self, artifacts: RunArtifacts):
        self.mode = artifacts.mode
        self.index = read_index(artifacts)
        self.labels = read_labels(artifacts)
        self.static_ids = [int(value) for value in self.index.ids]
        difficulties = Difficulties.from_file(artifacts.difficulties, self.index.ids)
        stars = difficulties.column("stars", "nm")
        beatmaps = mode_beatmaps(self.mode, self.static_ids, stars)
        defaults = (
            beatmaps.filter(
                pl.col("status").is_in(["1", "4"]),
                pl.col("mode") == MODES[self.mode].label,
            )
            .sort("difficulty_rating", descending=True)
            .unique("beatmapset_id", keep="first", maintain_order=True)
            .join(pl.DataFrame({"id": self.static_ids}), on="id", how="semi")
            .filter(pl.col("difficulty_rating").is_between(5, 9, closed="left"))
            .with_columns(
                pl.coalesce("ranked_date", "submitted_date")
                .cast(pl.String)
                .str.slice(0, 4)
                .cast(pl.Int32, strict=False)
                .alias("_year")
            )
            .filter(
                pl.col("favourite_count").rank("average").over("_year")
                / pl.len().over("_year")
                >= DEFAULT_FAVOURITE_PERCENTILE,
                pl.col("favourite_count") >= DEFAULT_MIN_FAVOURITES,
            )
            .with_columns(
                pl.sum_horizontal(
                    pl.col("_year") >= start for start in DEFAULT_ERA_STARTS
                ).alias("_era")
            )
            .sort("id")
        )
        static_order = pl.DataFrame(
            {"id": self.static_ids, "_static_index": range(len(self.static_ids))}
        )
        self.static_metadata = (
            static_order.join(
                beatmaps.unique("id", maintain_order=True), on="id", how="left"
            )
            .sort("_static_index")
            .drop("_static_index")
            .with_columns(pl.lit(MODES[self.mode].label).alias("mode"))
        )
        self.static = Candidates.build(
            self.index.packed,
            self.index.penalties,
            self.static_metadata,
            self.index.scorer,
            self.mode,
            difficulties,
        )
        self.histograms: dict[str, dict[str, Any]] = {}
        self.fallback_defaults = [
            public_summary(int(row["id"]), row)
            for row in beatmaps.join(
                pl.DataFrame({"id": self.static_ids}), on="id", how="semi"
            )
            .filter(pl.col("status").is_in(["1", "4", "ranked", "loved"]))
            .sort("favourite_count", descending=True, nulls_last=True)
            .unique("beatmapset_id", keep="first", maintain_order=True)
            .head(500)
            .iter_rows(named=True)
        ]
        self.default_pools = [
            [
                [
                    public_summary(int(row["id"]), row)
                    for row in defaults.filter(
                        pl.col("difficulty_rating").floor() == star,
                        pl.col("_era") == era,
                    ).iter_rows(named=True)
                ]
                for era in range(len(DEFAULT_ERA_STARTS) + 1)
            ]
            for star in range(5, 9)
        ]
        del beatmaps
        self.inference_semaphore = threading.Semaphore(1)
        cache_path = CACHE_DB.with_name(f"{CACHE_DB.stem}-{self.mode}{CACHE_DB.suffix}")
        self.cache = SQLiteCache(
            cache_path, f"{checksum(artifacts.model)}:{','.join(COLUMNS)}"
        )
        self._dynamic_lock = threading.Lock()
        self._dynamic_entries: dict[int, CachedEmbedding] = {}
        self.dynamic: Candidates | None = None
        self._hydrate_dynamic()

        self.artifacts = artifacts
        self._model = None

    def _hydrate_dynamic(self) -> None:
        entries = []
        for entry in self.cache.list_all():
            if metadata_complete(entry.metadata):
                entries.append(entry)
            else:
                self.cache.delete(entry.beatmap_id)
        self._add_dynamic(entries)

    def _add_dynamic(self, entries: list[CachedEmbedding]) -> None:
        with self._dynamic_lock:
            for entry in entries:
                if entry.beatmap_id not in self.static.rows:
                    self._dynamic_entries[entry.beatmap_id] = entry
            if not self._dynamic_entries:
                return
            cached = list(self._dynamic_entries.values())
            difficulties = Difficulties.from_rows(
                np.stack([entry.difficulties for entry in cached])
            )
            metadata = pl.DataFrame(
                [{**entry.metadata, "id": entry.beatmap_id} for entry in cached],
                schema=self.static.metadata.schema,
                strict=False,
            ).with_columns(
                pl.lit(MODES[self.mode].label).alias("mode"),
                difficulty_rating=difficulties.column("stars", "nm"),
            )
            self.dynamic = Candidates.build(
                pack_embeddings(
                    np.stack([entry.embedding for entry in cached]), self.index.format
                ),
                DENSITY_WEIGHT
                * np.array([entry.density for entry in cached], dtype=np.float32),
                metadata,
                self.index.scorer,
                self.mode,
                difficulties,
            )

    @property
    def model(self) -> BobertEncoder:
        if self._model is None:
            device = torch.device("cpu")
            self._model = BobertEncoder.from_pretrained(
                self.artifacts.directory, device
            )
        return self._model

    def validate_source(self, beatmap_id: int, metadata: dict[str, Any]) -> None:
        if metadata_mode(metadata) != self.mode:
            raise ValueError(
                f"beatmap {beatmap_id} belongs to {metadata_mode(metadata)}, not {self.mode}"
            )

    def mode_histograms(self, mods: str) -> dict[str, Any]:
        if mods not in self.histograms:
            self.histograms[mods] = self.static.histograms(mods)
        return self.histograms[mods]

    def default_summaries(
        self, seed: int | None = None, mods: str | None = None
    ) -> list[dict[str, Any]]:
        rng = random.Random(seed)
        results = []
        for eras, count in zip(self.default_pools, DEFAULT_COUNTS):
            queues = [rng.sample(pool, len(pool)) for pool in eras]
            rng.shuffle(queues)
            picked = 0
            while picked < count and any(queues):
                for queue in queues:
                    if queue and picked < count:
                        results.append(queue.pop())
                        picked += 1
        if len(results) < sum(DEFAULT_COUNTS):
            used = {row["beatmapset_id"] for row in results}
            remaining = [
                row
                for row in self.fallback_defaults
                if row["beatmapset_id"] not in used
            ]
            results.extend(
                rng.sample(
                    remaining, min(len(remaining), sum(DEFAULT_COUNTS) - len(results))
                )
            )
        rng.shuffle(results)
        return self.with_difficulties(results, mods)

    def memory_embedding(
        self, beatmap_id: int
    ) -> tuple[np.ndarray, dict[str, Any]] | None:
        row = self.static.rows.get(beatmap_id)
        if row is not None:
            return self.static.vectors([row])[0], self.static_metadata.row(
                row, named=True
            )
        return None

    def unindexed(self, beatmap_ids: list[int]) -> list[int]:
        return [
            beatmap_id
            for beatmap_id in beatmap_ids
            if beatmap_id not in self.static.rows and self.cache.get(beatmap_id) is None
        ]

    def cached_embedding(
        self, beatmap_id: int
    ) -> tuple[np.ndarray, dict[str, Any]] | None:
        cached = self.cache.get(beatmap_id)
        if cached is None:
            return None
        if not metadata_complete(cached.metadata):
            self.cache.delete(beatmap_id)
            return None
        return cached.embedding, cached.metadata

    def infer_and_store(
        self, beatmap_id: int, content: bytes, metadata: dict[str, Any]
    ) -> np.ndarray:
        self.validate_source(beatmap_id, metadata)
        with self.inference_semaphore:
            raw = self.model.embed_osu_bytes(content, beatmap_id=beatmap_id)
        if not np.isfinite(raw).all():
            raise ValueError(f"beatmap {beatmap_id} produced an invalid embedding")
        embedding = from_bfloat16(to_bfloat16(raw))
        entry = CachedEmbedding(
            beatmap_id,
            embedding,
            self.index.density(embedding),
            calculate_difficulties(Beatmap(content)),
            metadata,
        )
        self.cache.upsert(entry)
        self._add_dynamic([entry])
        return embedding

    def pools(self) -> list[Candidates]:
        return [pool for pool in (self.static, self.dynamic) if pool is not None]

    def difficulty(self, stat: str, beatmap_id: int, mods: str) -> float | None:
        for candidates in self.pools():
            if (row := candidates.rows.get(beatmap_id)) is not None:
                return candidates.difficulties.value(stat, mods, row)
        return None

    def with_difficulties(
        self, summaries: list[dict[str, Any]], mods: str | None
    ) -> list[dict[str, Any]]:
        combos = (
            COMMON_COMBOS if mods in (None, *COMMON_COMBOS) else (*COMMON_COMBOS, mods)
        )
        difficulties: dict[int, dict[str, dict[str, float | None]]] = {
            summary["beatmap_id"]: {combo: {} for combo in combos}
            for summary in summaries
        }
        for candidates in self.pools():
            rows = {
                beatmap_id: row
                for beatmap_id in difficulties
                if (row := candidates.rows.get(beatmap_id)) is not None
            }
            if not rows:
                continue
            for combo in combos:
                for stat in ("stars", "pp"):
                    values = candidates.difficulties.values(
                        stat, combo, list(rows.values())
                    )
                    for beatmap_id, value in zip(rows, values):
                        difficulties[beatmap_id][combo][stat] = value
        return [
            {**summary, "difficulties": difficulties[summary["beatmap_id"]]}
            for summary in summaries
        ]

    def recommended_summaries(
        self, beatmaps: list[tuple[int, dict[str, Any]]], mods: str | None
    ) -> list[dict[str, Any]]:
        return self.with_difficulties(
            [public_summary(beatmap_id, metadata) for beatmap_id, metadata in beatmaps],
            mods,
        )

    def search(
        self,
        source_ids: list[int],
        source_embeddings: list[np.ndarray],
        source_metadata: list[dict[str, Any]],
        top_k: int,
        filters: Any,
        distinct: bool,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        query_embedding = mean_embedding(source_embeddings)
        wanted = offset + top_k
        source_set_ids = [
            beatmapset_id
            for metadata in source_metadata
            if (beatmapset_id := metadata_set_id(metadata)) is not None
        ]
        spare = max(COPY_CANDIDATES, wanted // 20) if distinct else 0
        count = wanted + spare
        best_by_set: dict[int, tuple[float, Candidates, int]] = {}
        for candidates in self.pools():
            eligible = candidates.eligible(filters, source_ids, source_set_ids)
            rows, scores = candidates.best_per_set(query_embedding, eligible, count)
            for row, score in zip(rows.tolist(), scores.tolist()):
                set_id = int(candidates.set_ids[row])
                if set_id not in best_by_set or score > best_by_set[set_id][0]:
                    best_by_set[set_id] = (score, candidates, row)
        hits = sorted(best_by_set.values(), key=lambda hit: hit[0], reverse=True)
        hits = hits[:count]
        if distinct and hits:
            vectors = np.empty((len(hits), len(query_embedding)), dtype=np.float32)
            for candidates in {id(pool): pool for _, pool, _ in hits}.values():
                positions = [i for i, hit in enumerate(hits) if hit[1] is candidates]
                vectors[positions] = candidates.vectors([hits[i][2] for i in positions])
            ranked = np.array(
                [candidates.status_groups["ranked"][row] for _, candidates, row in hits]
            )
            ids = np.array([candidates.ids[row] for _, candidates, row in hits])
            hits = [
                hits[i]
                for i in distinct_positions(
                    np.stack(source_embeddings),
                    vectors,
                    np.lexsort((ids, ~ranked)),
                    wanted,
                )
            ]

        page = hits[offset:wanted]
        summaries = self.recommended_summaries(
            [
                (int(candidates.ids[row]), candidates.metadata.row(row, named=True))
                for _, candidates, row in page
            ],
            filters.mods,
        )
        return [
            {**summary, "score": float(score - candidates.penalties[row])}
            for summary, (score, candidates, row) in zip(summaries, page)
        ]


def distinct_positions(
    sources: np.ndarray,
    embeddings: np.ndarray,
    priority: np.ndarray,
    top_k: int,
) -> list[int]:
    embeddings = embeddings[priority]
    dropped = (embeddings @ sources.T).max(axis=1) >= COPY_SIMILARITY
    for start in range(0, len(embeddings), COPY_CHUNK):
        similarity = embeddings[start : start + COPY_CHUNK] @ embeddings[start:].T
        for first, second in np.argwhere(similarity >= COPY_SIMILARITY) + start:
            if first < second and not dropped[first]:
                dropped[second] = True
    return np.sort(priority[~dropped])[:top_k].tolist()


class RuntimeRegistry:
    def __init__(self):
        selected = validate_run(RUN_DIR)
        self.source_modes = (
            pl.scan_parquet(BEATMAPS_PATH).select("id", "mode").collect()
        )
        self.runtimes = {}
        inference_semaphore = threading.Semaphore(1)
        for mode, artifacts in selected.items():
            self.runtimes[mode] = Runtime(artifacts)
            self.runtimes[mode].inference_semaphore = inference_semaphore
            _release_memory()

    def validate_sources(self, mode: str, ids: list[int]) -> None:
        known = self.source_modes.filter(pl.col("id").is_in(ids))
        wrong = known.filter(pl.col("mode") != MODES[mode].label)
        if wrong.height:
            row = wrong.row(0, named=True)
            raise ValueError(
                f"beatmap {row['id']} belongs to {metadata_mode(row)}, not {mode}"
            )

    def source_mode(self, beatmap_id: int) -> str | None:
        rows = self.source_modes.filter(pl.col("id") == beatmap_id)
        if rows.height:
            return metadata_mode(rows.row(0, named=True))
        for mode, runtime in self.runtimes.items():
            if beatmap_id in runtime.static.rows:
                return mode
            cached = runtime.cache.get(beatmap_id)
            if cached is not None:
                return metadata_mode(cached.metadata)
        return None

    def get(self, mode: str) -> Runtime:
        if mode not in self.runtimes:
            raise ValueError(f"mode {mode} is unavailable")
        return self.runtimes[mode]


def metadata_mode(metadata: dict[str, Any]) -> str:
    value = metadata.get("mode")
    for name, mode in MODES.items():
        if value in (name, mode.label, mode.mode_int):
            return name
    raise ValueError("beatmap metadata has no supported mode")


def public_summary(beatmap_id: int, metadata: dict[str, Any]) -> dict[str, Any]:
    return {
        "beatmap_id": beatmap_id,
        "mode": metadata_mode(metadata),
        "beatmapset_id": json_value(metadata.get("beatmapset_id")),
        "artist": json_value(metadata.get("artist")),
        "title": json_value(metadata.get("title")),
        "creator": json_value(metadata.get("creator")),
        "user_id": json_value(metadata.get("user_id")),
        "version": json_value(metadata.get("version")),
        "status": json_value(metadata.get("status")),
        "stars": json_value(metadata.get("difficulty_rating", metadata.get("stars"))),
        "ar": json_value(metadata.get("ar")),
        "cs": json_value(metadata.get("cs")),
        "accuracy": json_value(metadata.get("accuracy")),
        "drain": json_value(metadata.get("drain")),
        "bpm": json_value(metadata.get("bpm")),
        "total_length": json_value(metadata.get("total_length")),
        "play_count": json_value(metadata.get("play_count")),
        "favourite_count": json_value(metadata.get("favourite_count")),
        "last_updated": json_value(metadata.get("last_updated")),
        "ranked_date": json_value(metadata.get("ranked_date")),
        "submitted_date": json_value(metadata.get("submitted_date")),
        "release_date": json_value(metadata_release_date(metadata)),
        "url": json_value(metadata.get("url")) or f"https://osu.ppy.sh/b/{beatmap_id}",
    }


def metadata_complete(metadata: dict[str, Any] | None) -> bool:
    if not metadata:
        return False
    required = (
        metadata.get("title"),
        metadata.get("creator"),
        metadata.get("version"),
        metadata.get("difficulty_rating", metadata.get("stars")),
        metadata.get("bpm"),
        metadata.get("total_length", metadata.get("hit_length")),
    )
    return all(json_value(value) is not None for value in required) and (
        json_value(metadata.get("status")) is not None
        or json_value(metadata.get("ranked")) is not None
    )


def metadata_set_id(metadata: dict[str, Any] | None) -> int | None:
    value = (metadata or {}).get("beatmapset_id")
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def metadata_release_date(metadata: dict[str, Any]) -> Any:
    if any(
        str(json_value(metadata.get(key))).lower() in RANKED_STATUS_VALUES
        for key in ("status", "ranked")
    ):
        ranked_date = json_value(metadata.get("ranked_date"))
        if ranked_date is not None:
            return ranked_date
    return json_value(metadata.get("submitted_date"))


def month_start_us(value: str | None) -> int | None:
    if not value:
        return None
    parsed = datetime.strptime(value, "%Y-%m").replace(tzinfo=UTC)
    return int(parsed.timestamp() * 1_000_000)


def month_end_exclusive_us(value: str | None) -> int | None:
    if not value:
        return None
    parsed = datetime.strptime(value, "%Y-%m").replace(tzinfo=UTC)
    year = parsed.year + (parsed.month // 12)
    month = parsed.month % 12 + 1
    return int(datetime(year, month, 1, tzinfo=UTC).timestamp() * 1_000_000)


def json_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return [json_value(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and isnan(value):
        return None
    if isinstance(value, datetime):
        return value.isoformat()
    return value
