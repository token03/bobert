import argparse
from collections.abc import Collection
from pathlib import Path

import polars as pl
from parsecore_native import Beatmap

from core.artifacts import RunArtifacts, run_modes
from core.difficulties import (
    COLUMNS,
    UNKNOWN,
    quantize,
    write_difficulties,
)
from core.modes import MODES
from core.mods import MOD_COMBOS
from scripts.common.paths import DIFFICULTIES_PATH, RUNS_DIR
from scripts.dataset.map_table import WORKERS, update_map_table


def calculate_row(data: bytes, beatmap: Beatmap) -> dict[str, int]:
    row = {}
    difficulties = beatmap.difficulties(list(MOD_COMBOS.values()))
    for mods, difficulty in zip(MOD_COMBOS, difficulties, strict=True):
        row[f"stars_{mods}"] = quantize("stars", difficulty.stars)
        row[f"pp_{mods}"] = quantize("pp", difficulty.max_pp)
    return row


def export_mode(artifacts: RunArtifacts) -> None:
    calculated = pl.scan_parquet(DIFFICULTIES_PATH).filter(
        pl.col("mode_int") == MODES[artifacts.mode].mode_int
    )
    aligned = (
        pl.scan_parquet(artifacts.embeddings)
        .select("beatmap_id")
        .join(calculated, on="beatmap_id", how="left", maintain_order="left")
        .select("beatmap_id", pl.col(COLUMNS).fill_null(UNKNOWN))
        .collect()
    )
    write_difficulties(
        artifacts.difficulties,
        aligned["beatmap_id"].to_numpy(),
        {name: aligned[name].to_numpy() for name in COLUMNS},
    )


def build_difficulties(
    run: Path,
    refresh: Collection[int] = (),
    recalculate: bool = False,
    workers: int = WORKERS,
) -> None:
    update_map_table(
        DIFFICULTIES_PATH,
        dict.fromkeys(COLUMNS, pl.UInt16),
        calculate_row,
        refresh,
        recalculate,
        workers,
    )
    for artifacts in run_modes(run).values():
        export_mode(artifacts)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calculate stars and SS pp under every mod combination "
        "and build each mode's difficulty file"
    )
    parser.add_argument("version", nargs="?", default="current")
    parser.add_argument(
        "--recalculate", action="store_true", help="Recalculate stored maps too"
    )
    parser.add_argument("--workers", type=int, default=WORKERS)
    args = parser.parse_args()
    build_difficulties(
        RUNS_DIR / args.version, recalculate=args.recalculate, workers=args.workers
    )


if __name__ == "__main__":
    main()
