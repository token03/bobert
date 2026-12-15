import argparse
import concurrent.futures
import multiprocessing as mp
import os
import resource
import time
from pathlib import Path

import numpy as np
from parsecore.Performance.rulesets.osu.fast import FastDifficulty

from core.dataset import (
    FeatureStore,
    ObjectStrainWriter,
    encode_vector,
    feature_path,
)
from core.modes import MODES
from scripts.common.maps import map_path, read_map
from scripts.common.paths import BEATMAPS_DIR, DATA_DIR, FEATURES_DIR
from scripts.common.progress import ProgressLog

MAX_PARSE_OBJECTS = {"std": 16_384, "taiko": 16_384, "catch": 16_384, "mania": 65_536}
MAX_SEQ_LEN = 4096
BATCH_SIZE = 128
WORKER_MEMORY_LIMIT = 3 * 1024**3


def _limit_worker_memory() -> None:
    resource.setrlimit(resource.RLIMIT_DATA, (WORKER_MEMORY_LIMIT, WORKER_MEMORY_LIMIT))


def _calculator(mode: str) -> FastDifficulty:
    calc = FastDifficulty(max_objects=MAX_PARSE_OBJECTS[mode]).mods(0)
    if mode == "std":
        return (
            calc.ar(10.0, fixed=True)
            .cs(4.0, fixed=True)
            .hp(10.0, fixed=True)
            .od(10.0, fixed=True)
        )
    if mode == "taiko":
        return calc.od(5.0, fixed=True)
    if mode == "catch":
        return calc.cs(4.0, fixed=True)
    return calc


def _extract(mode: str, o) -> np.ndarray:
    if mode == "std":
        on_stage = (o.x >= 0) & (o.x <= 512) & (o.y >= 0) & (o.y <= 384)
        slider = np.maximum(o.aim - o.aim_no_slider, 0.0)
        return np.stack(
            (
                np.log1p(np.maximum(o.aim, 0.0)),
                np.log1p(slider),
                np.log1p(np.maximum(o.snap, 0.0)),
                np.log1p(np.maximum(o.agility, 0.0)),
                np.log1p(np.maximum(o.flow, 0.0)),
                np.log1p(np.maximum(o.tap, 0.0)),
                np.log1p(np.maximum(o.speed, 0.0)),
                np.log(np.maximum(o.rhythm, 1.0)),
                np.log1p(np.maximum(o.reading, 0.0)),
            ),
            axis=-1,
        )[on_stage][:MAX_SEQ_LEN]
    if mode == "taiko":
        return np.stack(
            (
                np.log1p(np.maximum(o.rhythm, 0.0)),
                np.log1p(np.maximum(o.reading, 0.0)),
                np.log1p(np.maximum(o.color, 0.0)),
                np.log1p(np.maximum(o.stamina, 0.0)),
                np.log1p(np.maximum(o.mono_stamina, 0.0)),
            ),
            axis=-1,
        )[:MAX_SEQ_LEN]
    if mode == "catch":
        on_stage = (o.x >= 0) & (o.x <= 512)
        return np.stack(
            (
                np.log1p(np.maximum(o.movement * 100.0, 0.0)),
                np.log1p(np.maximum(o.distance * 100.0, 0.0)),
                np.log1p(np.maximum(o.anti_flow * 100.0, 0.0)),
                np.log1p(np.maximum(o.dash * 100.0, 0.0)),
            ),
            axis=-1,
        )[on_stage][:MAX_SEQ_LEN]
    return np.stack(
        (
            np.log1p(np.maximum(o.individual, 0.0)),
            np.log1p(np.maximum(o.overall, 0.0)),
            np.log1p(np.maximum(o.ln_overlap, 0.0)),
            np.log1p(np.maximum(o.jack, 0.0)),
            np.log1p(np.maximum(o.stream, 0.0)),
            np.log1p(np.maximum(o.chord, 0.0)),
            np.log1p(np.maximum(o.ln_density, 0.0)),
            np.log1p(np.maximum(o.hand_imbalance, 0.0)),
        ),
        axis=-1,
    )[:MAX_SEQ_LEN]


def _calculate_batch(
    mode: str,
    batch: list[tuple[int, int]],
) -> tuple[list[tuple[int, int, bytes]], int, int]:
    calc = _calculator(mode)
    entries: list[tuple[int, int, bytes]] = []
    failed = 0
    mismatched = 0
    for beatmap_id, expected_len in batch:
        try:
            data = read_map(map_path(beatmap_id, BEATMAPS_DIR))
            o = calc.calculate_object_strains_bytes(data)
            arr = _extract(mode, o)
            if len(arr) != expected_len:
                mismatched += 1
                continue
            arr16 = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(
                np.float16
            )
            entries.append((beatmap_id, len(arr16), encode_vector(arr16)))
        except Exception:
            failed += 1
    return entries, failed, mismatched


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build memmapped zstd per-object difficulty .bin aligned to {mode}_features.bin"
    )
    parser.add_argument("--mode", choices=tuple(MODES), default="std")
    parser.add_argument(
        "--out",
        type=Path,
        help="Output .bin path (defaults to data/{mode}_object_strains.bin)",
    )
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    out_path = args.out or (DATA_DIR / f"{args.mode}_object_strains.bin")

    store = FeatureStore(feature_path(FEATURES_DIR, args.mode), args.mode)
    tasks = [
        (int(store.beatmap_ids[pos]), min(int(store.lengths[pos]), MAX_SEQ_LEN))
        for pos in range(len(store))
    ]
    batches = [
        tasks[start : start + BATCH_SIZE] for start in range(0, len(tasks), BATCH_SIZE)
    ]
    writer = ObjectStrainWriter(out_path, mode=args.mode)
    failed = 0
    mismatched = 0
    started = time.perf_counter()
    try:
        with (
            concurrent.futures.ProcessPoolExecutor(
                args.workers,
                mp_context=mp.get_context("spawn"),
                initializer=_limit_worker_memory,
            ) as executor,
            ProgressLog(f"Building {args.mode} object strains", len(tasks)) as progress,
        ):
            futures = {
                executor.submit(_calculate_batch, args.mode, batch): len(batch)
                for batch in batches
            }
            for future in concurrent.futures.as_completed(futures):
                entries, batch_failed, batch_mismatched = future.result()
                for bid, length, block in entries:
                    writer.append(bid, length, block)
                failed += batch_failed
                mismatched += batch_mismatched
                progress.update(futures[future])
    except BaseException:
        writer.abort()
        raise

    meta = writer.close()
    elapsed = time.perf_counter() - started
    size_gb = out_path.stat().st_size / 1e9
    print(
        f"Built {out_path} in {elapsed:.1f}s ({len(tasks)/elapsed:.0f} maps/s): "
        f"{meta['maps']:,} maps, {meta['tokens']:,} tokens, {size_gb:.2f} GB "
        f"({out_path.stat().st_size / max(meta['tokens'], 1):.2f} B/tok), "
        f"failed={failed:,}, mismatched={mismatched:,}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
