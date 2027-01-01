import argparse
from collections.abc import Collection
from datetime import date
from pathlib import Path

import torch

from core.artifacts import RunArtifacts, run_modes
from core.dataset import FeatureStore, feature_path
from core.index import embed
from core.modes import MODES
from scripts.common.paths import FEATURES_DIR, RUNS_DIR
from scripts.dataset.difficulties import build_difficulties
from scripts.dataset.features import build_features
from scripts.dataset.strains import build_strains
from scripts.search_catalog import build_search
from scripts.sources.beatconnect import sync
from scripts.sources.catalog import deleted_maps, refresh_metadata
from scripts.sources.files import download, import_archive, latest_archive, stale_maps


def step(name: str) -> None:
    print(f"== {name}", flush=True)


def version_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("version", nargs="?", default="current")
    return parser


def rebuild_run(
    run: Path, modes: dict[str, RunArtifacts], refresh: Collection[int]
) -> None:
    step("Building features")
    build_features(list(MODES), refresh=refresh)
    step("Calculating strains")
    build_strains(refresh)
    excluded = deleted_maps()
    for mode, artifacts in modes.items():
        step(f"Embedding {mode}")
        store = FeatureStore(feature_path(FEATURES_DIR, mode), mode)
        saved = embed(
            artifacts,
            store,
            torch.device("cuda"),
            refresh=refresh,
            excluded=excluded,
        )
        print(f"Embedded {saved:,} maps", flush=True)
    step("Calculating difficulties")
    build_difficulties(run, refresh)
    step("Building search")
    build_search(run)


def main() -> None:
    parser = version_parser(
        "Add the ranked and loved maps from an osu! archive that are not stored yet, "
        "fetch metadata for archive maps not yet ranked or loved in the catalog, "
        "mark difficulties deleted from ranked and loved sets, "
        "extend features and strains, embed them and rebuild the search files"
    )
    parser.add_argument(
        "--archive",
        help="Path or URL of an osu! archive (default: newest on data.ppy.sh)",
    )
    args = parser.parse_args()
    run = RUNS_DIR / args.version
    modes = run_modes(run)
    archive = args.archive or latest_archive()
    step(f"Importing {archive}")
    refresh_metadata(import_archive(archive))
    rebuild_run(run, modes, refresh=set())


def sync_maps() -> None:
    parser = version_parser(
        "Sync metadata from Beatconnect, download new and changed .osu files from mirrors, "
        "extend features and strains, embed the changed maps and rebuild the search "
        "files"
    )
    parser.add_argument(
        "--since",
        type=date.fromisoformat,
        help="Sync changes after this date (default: last sync)",
    )
    args = parser.parse_args()
    run = RUNS_DIR / args.version
    modes = run_modes(run)
    step("Syncing metadata")
    changed = sync(args.since)
    refresh_metadata()
    step("Downloading maps")
    rebuild_run(run, modes, download(stale_maps(changed)))


if __name__ == "__main__":
    main()
