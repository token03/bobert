import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor

import polars as pl

from core.artifacts import replace_atomically
from core.mirrors import BeatmapUnavailableError, MirrorPool, MirrorsBusyError
from scripts.common.maps import find_maps, map_id, map_path, read_map, write_map
from scripts.common.paths import BEATMAPS_DIR, BEATMAPS_PATH, DATA_DIR
from scripts.common.progress import ProgressLog

FAILED_DOWNLOADS_PATH = DATA_DIR / ".failed_downloads.json"
WORKERS = 8
PATIENCE = 3600.0


def checksum(content: bytes) -> str:
    return hashlib.md5(content).hexdigest()


def stale_maps(changed: set[int]) -> dict[int, tuple[int, str | None]]:
    catalog = pl.read_parquet(
        BEATMAPS_PATH, columns=["id", "beatmapset_id", "checksum", "deleted_at"]
    )
    stored = {map_id(path) for path in find_maps(BEATMAPS_DIR)}
    failed = set(map(int, read_failures()))
    stale = {}
    for beatmap_id, beatmapset_id, expected, deleted_at in catalog.iter_rows():
        if deleted_at is not None or (
            beatmap_id in failed and beatmap_id not in changed
        ):
            continue
        if beatmap_id not in stored or (
            beatmap_id in changed
            and checksum(read_map(map_path(beatmap_id, BEATMAPS_DIR))) != expected
        ):
            stale[beatmap_id] = (beatmapset_id, expected)
    return stale


def read_failures() -> dict[str, str]:
    return (
        json.loads(FAILED_DOWNLOADS_PATH.read_text())
        if FAILED_DOWNLOADS_PATH.exists()
        else {}
    )


def write_failures(failures: dict[str, str]) -> None:
    replace_atomically(
        FAILED_DOWNLOADS_PATH,
        lambda path: path.write_text(
            json.dumps(dict(sorted(failures.items())), indent=0)
        ),
    )


def download(jobs: dict[int, tuple[int, str | None]]) -> set[int]:
    pool = MirrorPool(
        os.environ.get("MIRROR_CONTACT", ""), os.environ.get("BEATCONNECT_API_TOKEN")
    )
    failures = read_failures()
    written = set()
    names = ", ".join(mirror.name for tier in pool.file_mirrors for mirror in tier)
    print(f"Downloading {len(jobs):,} maps from {names}", flush=True)

    def fetch(job: tuple[int, tuple[int, str | None]]) -> tuple[int, str | None]:
        beatmap_id, (beatmapset_id, expected) = job
        try:
            content = pool.download(beatmap_id, beatmapset_id, expected, PATIENCE)
        except (BeatmapUnavailableError, MirrorsBusyError) as error:
            return beatmap_id, str(error)
        write_map(map_path(beatmap_id, BEATMAPS_DIR), content)
        return beatmap_id, None

    workers = ThreadPoolExecutor(WORKERS)
    try:
        with ProgressLog("Downloading", len(jobs)) as progress:
            for beatmap_id, reason in workers.map(fetch, jobs.items()):
                if reason is None:
                    written.add(beatmap_id)
                    failures.pop(str(beatmap_id), None)
                else:
                    failures[str(beatmap_id)] = reason
                progress.update()
    finally:
        workers.shutdown(cancel_futures=True)
        pool.close()
        write_failures(failures)
        print(
            f"Downloaded {len(written):,} maps; {len(jobs) - len(written):,} failed",
            flush=True,
        )
    return written
