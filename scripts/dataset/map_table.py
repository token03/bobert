import concurrent.futures
import multiprocessing as mp
import os
import resource
from collections.abc import Callable, Collection
from functools import partial
from pathlib import Path

import polars as pl
from parsecore_native import Beatmap

from core.artifacts import replace_atomically
from core.dataset import feature_path, read_meta, read_section
from core.modes import MODES
from scripts.common.maps import map_path, read_map
from scripts.common.paths import BEATMAPS_DIR, FEATURES_DIR
from scripts.common.progress import ProgressLog

WORKER_MEMORY_LIMIT = 3 * 1024**3
BATCH_SIZE = 64
WORKERS = min(8, os.cpu_count() or 1)
KEY_SCHEMA = {"beatmap_id": pl.Int64, "mode_int": pl.Int64}

type CalculateRow = Callable[[bytes, Beatmap], dict]


def calculate_batch(
    calculate_row: CalculateRow, schema: pl.Schema, beatmaps: list[tuple[int, int]]
) -> pl.DataFrame:
    rows = []
    for beatmap_id, mode_int in beatmaps:
        try:
            data = read_map(map_path(beatmap_id, BEATMAPS_DIR))
            beatmap = Beatmap(data)
            if beatmap.mode != mode_int or beatmap.object_count < 2:
                continue
            row = calculate_row(data, beatmap)
        except Exception:
            continue
        rows.append({"beatmap_id": beatmap_id, "mode_int": mode_int, **row})
    return pl.DataFrame(rows, schema=schema)


def featured_maps() -> list[tuple[int, int]]:
    maps = []
    for mode in MODES.values():
        path = feature_path(FEATURES_DIR, mode.name)
        if path.exists():
            ids = read_section(path, read_meta(path), "beatmap_id").tolist()
            maps.extend((beatmap_id, mode.mode_int) for beatmap_id in ids)
    return maps


def limit_worker_memory() -> None:
    resource.setrlimit(resource.RLIMIT_DATA, (WORKER_MEMORY_LIMIT, WORKER_MEMORY_LIMIT))


def update_map_table(
    path: Path,
    columns: dict[str, pl.DataType],
    calculate_row: CalculateRow,
    refresh: Collection[int] = (),
    recalculate: bool = False,
    workers: int = WORKERS,
) -> None:
    schema = pl.Schema({**KEY_SCHEMA, **columns})
    stored = pl.read_parquet(path) if path.exists() else schema.to_frame()
    tasks = featured_maps()
    if recalculate:
        tasks = list(
            dict.fromkeys([*stored.select("beatmap_id", "mode_int").rows(), *tasks])
        )
        kept = schema.to_frame()
    else:
        kept = stored.filter(~pl.col("beatmap_id").is_in(list(refresh)))
        kept_ids = set(kept["beatmap_id"])
        tasks = [task for task in tasks if task[0] not in kept_ids]
    if not tasks:
        return
    batches = [
        tasks[start : start + BATCH_SIZE] for start in range(0, len(tasks), BATCH_SIZE)
    ]
    calculated = []
    executor = concurrent.futures.ProcessPoolExecutor(
        workers, mp_context=mp.get_context("spawn"), initializer=limit_worker_memory
    )
    try:
        with ProgressLog(f"Calculating {path.stem}", len(tasks)) as progress:
            results = executor.map(
                partial(calculate_batch, calculate_row, schema), batches
            )
            for batch, rows in zip(batches, results, strict=True):
                calculated.append(rows)
                progress.update(len(batch))
    finally:
        executor.shutdown(cancel_futures=True)
    added = pl.concat(calculated)
    replace_atomically(path, pl.concat([kept, added]).write_parquet)
    print(
        f"Calculated {path.stem} for {len(added):,} maps, "
        f"{len(tasks) - len(added):,} failed",
        flush=True,
    )
