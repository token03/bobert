import argparse
from collections.abc import Collection

import polars as pl
from parsecore_native import Beatmap

from scripts.common.paths import STRAINS_PATH
from scripts.dataset.map_table import WORKERS, update_map_table

MAX_OBJECTS = 4096
TRAINING_STATS = {
    0: {"ar": 10.0, "cs": 4.0, "od": 10.0},
    1: {"od": 5.0},
    2: {"cs": 4.0},
    3: {},
}
STRUCTURAL_FACTOR_COLUMNS = (
    "aim",
    "speed",
    "slider",
    "snap",
    "flow",
    "agility",
    "tap",
    "rhythm",
)
STRAINS_COLUMNS = {
    "seq_len": pl.Int64,
    "stars": pl.Float64,
    "actual_stars": pl.Float64,
    **{column: pl.Float64 for column in STRUCTURAL_FACTOR_COLUMNS},
    "objects_pruned": pl.Boolean,
}


def mania_events(data: bytes, max_objects: int) -> tuple[int, int, bool]:
    heads = []
    releases = set()
    section = data[data.index(b"[HitObjects]") + len(b"[HitObjects]") :]
    for line in section.splitlines():
        if not line.strip() or line.lstrip().startswith(b"//"):
            continue
        try:
            _, _, raw_time, kind, _, extras, *_ = [*line.split(b",", 6), b""]
            time = int(float(raw_time))
            end_time = int(float(extras.split(b":", 1)[0])) if int(kind) & 128 else time
        except ValueError:
            continue
        heads.append(time)
        if end_time > time:
            releases.add(end_time)

    events = sorted(releases.union(heads))
    if len(events) <= max_objects:
        return len(events), len(heads), False
    cutoff = events[max_objects - 1]
    raw_cutoff = next(
        (index for index, time in enumerate(heads) if time > cutoff), len(heads)
    )
    return max_objects, raw_cutoff, True


def structural_row(data: bytes) -> dict:
    beatmap = Beatmap(data, MAX_OBJECTS)
    factors = beatmap.factors(**TRAINING_STATS[0])
    return {
        "seq_len": beatmap.object_count,
        **factors,
        "slider": min(factors["slider"], 1.0),
        "objects_pruned": beatmap.objects_pruned,
    }


def native_row(data: bytes, beatmap: Beatmap) -> dict:
    seq_len = beatmap.object_count
    objects_pruned = False
    if beatmap.mode == 3:
        seq_len, raw_cutoff, objects_pruned = mania_events(data, MAX_OBJECTS)
        if objects_pruned:
            beatmap = Beatmap(data, raw_cutoff)
    [training] = beatmap.difficulties([0], **TRAINING_STATS[beatmap.mode])
    return {
        "seq_len": seq_len,
        "stars": training.stars,
        **dict.fromkeys(STRUCTURAL_FACTOR_COLUMNS),
        "objects_pruned": objects_pruned,
    }


def calculate_row(data: bytes, beatmap: Beatmap) -> dict:
    [difficulty] = beatmap.difficulties([0])
    return {
        "actual_stars": difficulty.stars,
        **(native_row(data, beatmap) if beatmap.mode else structural_row(data)),
    }


def build_strains(
    refresh: Collection[int] = (), recalculate: bool = False, workers: int = WORKERS
) -> None:
    update_map_table(
        STRAINS_PATH, STRAINS_COLUMNS, calculate_row, refresh, recalculate, workers
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calculate star ratings and structural strain factors for every map with features"
    )
    parser.add_argument(
        "--recalculate", action="store_true", help="Recalculate stored rows too"
    )
    parser.add_argument("--workers", type=int, default=WORKERS)
    args = parser.parse_args()
    build_strains(recalculate=args.recalculate, workers=args.workers)


if __name__ == "__main__":
    main()
