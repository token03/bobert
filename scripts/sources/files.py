import hashlib
import json
import os
import re
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import PurePosixPath

import httpx
import polars as pl

from core.artifacts import replace_atomically
from core.mirrors import MirrorPool, MirrorsUnavailableError
from core.osu import is_osu_file
from scripts.common.maps import find_maps, map_id, map_path, read_map, write_map
from scripts.common.paths import BEATMAPS_DIR, BEATMAPS_PATH, DATA_DIR
from scripts.common.progress import ProgressLog

FAILED_DOWNLOADS_PATH = DATA_DIR / ".failed_downloads.json"
ARCHIVE_INDEX = "https://data.ppy.sh/"
ARCHIVE_PATTERN = re.compile(r"\d{4}_\d{2}_\d{2}_osu_files\.tar\.bz2")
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
    print(
        f"Downloading {len(jobs):,} maps from {', '.join(m.name for m in pool.mirrors)}",
        flush=True,
    )

    def fetch(job: tuple[int, tuple[int, str | None]]) -> tuple[int, str | None]:
        beatmap_id, (beatmapset_id, expected) = job
        try:
            content = pool.download(beatmap_id, beatmapset_id, expected, PATIENCE)
        except MirrorsUnavailableError as error:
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


def embedded_id(content: bytes) -> int | None:
    for line in content.split(b"[HitObjects]", 1)[0].splitlines():
        key, _, value = line.decode("utf-8", errors="ignore").partition(":")
        if key.strip().lower() == "beatmapid" and value.strip().isdigit():
            return int(value) or None
    return None


def latest_archive() -> str:
    response = httpx.get(ARCHIVE_INDEX, timeout=30)
    response.raise_for_status()
    names = ARCHIVE_PATTERN.findall(response.text)
    if not names:
        raise RuntimeError(f"no osu_files archive listed at {ARCHIVE_INDEX}")
    return ARCHIVE_INDEX + max(names)


@contextmanager
def open_archive(source: str):
    if source.startswith(("http://", "https://")):
        with (
            urllib.request.urlopen(source) as response,
            tarfile.open(fileobj=response, mode="r|*") as archive,
        ):
            yield archive
    else:
        with tarfile.open(source, "r|*") as archive:
            yield archive


def resolve_id(stem: str, content: bytes, by_checksum: dict[str, int]) -> int | None:
    inside = embedded_id(content)
    claimed: int | None
    if stem.isdigit():
        claimed = int(stem)
    elif len(stem) == 32 and checksum(content) == stem.lower():
        claimed = by_checksum.get(stem.lower())
    else:
        return None
    if inside and claimed and inside != claimed:
        return None
    return inside or claimed


def import_archive(source: str) -> set[int]:
    catalog = pl.read_parquet(BEATMAPS_PATH, columns=["id", "checksum"]).drop_nulls()
    by_checksum = dict(zip(catalog["checksum"].str.to_lowercase(), catalog["id"]))
    seen: set[int] = set()
    added = 0
    with open_archive(source) as archive, ProgressLog("Importing archive") as progress:
        for member in archive:
            path = PurePosixPath(member.name)
            if not member.isfile() or path.suffix.lower() != ".osu":
                continue
            progress.update()
            content = archive.extractfile(member).read()  # type: ignore[union-attr]
            if not is_osu_file(content):
                continue
            beatmap_id = resolve_id(path.stem, content, by_checksum)
            if beatmap_id is None or beatmap_id in seen:
                continue
            seen.add(beatmap_id)
            destination = map_path(beatmap_id, BEATMAPS_DIR)
            if not destination.exists():
                write_map(destination, content)
                added += 1
    print(f"Imported {added:,} new of {len(seen):,} maps from {source}", flush=True)
    return seen
