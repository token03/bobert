import itertools
import json
import os
from datetime import UTC, date, datetime, timedelta

import httpx
import polars as pl

from core.artifacts import replace_atomically
from scripts.common.api import Throttle
from scripts.common.paths import BEATMAPS_PATH, DATA_DIR
from scripts.common.progress import ProgressLog
from scripts.sources.catalog import SET_COLUMNS

SEARCH_URL = "https://beatconnect.io/api/search/"
SYNC_STATE_PATH = DATA_DIR / ".beatmap_sync.json"
OVERLAP = timedelta(days=1)
RANKING_LAG = timedelta(days=90)
SETTLED_LISTINGS = ("ranked", "loved")
MODES = {
    "std": ("osu", 0),
    "taiko": ("taiko", 1),
    "ctb": ("fruits", 2),
    "mania": ("mania", 3),
}
STATUS_CODES = {
    "unranked": "-2",
    "graveyard": "-2",
    "wip": "-1",
    "pending": "0",
    "ranked": "1",
    "approved": "2",
    "qualified": "3",
    "loved": "4",
}
throttle = Throttle(1.0)


def timestamp(value: str | None) -> datetime | None:
    return None if value is None else datetime.fromisoformat(value)


def text(value: datetime | None) -> str | None:
    return None if value is None else str(value)


def beatmap_records(beatmapset: dict) -> dict[int, dict]:
    status = STATUS_CODES[beatmapset["status"]]
    shared = {
        "beatmapset_id": beatmapset["id"],
        "status": status,
        "ranked": status,
        "last_updated": text(timestamp(beatmapset["last_updated"])),
        "ranked_date": text(timestamp(beatmapset["ranked_date"])),
        "submitted_date": text(timestamp(beatmapset["submitted_date"])),
        "deleted_at": None,
        **{column: beatmapset[column] for column in SET_COLUMNS},
    }
    records = {}
    for beatmap in beatmapset["beatmaps"]:
        mode, mode_int = MODES[beatmap["mode"]]
        records[beatmap["id"]] = {
            "id": beatmap["id"],
            "version": beatmap["version"],
            "mode": mode,
            "mode_int": mode_int,
            "difficulty_rating": beatmap["difficulty"] or beatmap["difficulty_legacy"],
            "cs": beatmap["cs"],
            "ar": beatmap["ar"],
            "accuracy": beatmap["od"],
            "drain": beatmap["hp"],
            "bpm": beatmap["bpm"],
            "total_length": beatmap["total_length"],
            "hit_length": beatmap["hit_length"],
            "count_circles": beatmap["count_circles"],
            "count_sliders": beatmap["count_sliders"],
            "count_spinners": beatmap["count_spinners"],
            "max_combo": beatmap["max_combo"],
            "url": f"https://osu.ppy.sh/beatmaps/{beatmap['id']}",
            "checksum": beatmap["md5"],
            "convert": False,
            **shared,
        }
    return records


def search_page(client: httpx.Client, status: str, page: int) -> list[dict]:
    response = client.get(SEARCH_URL, params={"s": status, "p": page})
    response.raise_for_status()
    return response.json()["beatmaps"]


def updated_since(client: httpx.Client, status: str, after: datetime) -> list[dict]:
    found = []
    with ProgressLog(f"Listing {status} sets updated since {after.date()}") as progress:
        for page in itertools.count():
            beatmapsets = throttle(search_page, client, status, page)
            fresh = [s for s in beatmapsets if timestamp(s["last_updated"]) >= after]
            found += fresh
            progress.update(len(beatmapsets))
            if not beatmapsets or len(fresh) < len(beatmapsets):
                return found


def fetch_beatmapsets(after: datetime) -> dict[int, dict]:
    beatmapsets = {}
    with httpx.Client(
        timeout=30, headers={"Token": os.environ["BEATCONNECT_API_TOKEN"]}
    ) as client:
        for status, cutoff in (
            ("all", after),
            *((listing, after - RANKING_LAG) for listing in SETTLED_LISTINGS),
        ):
            for beatmapset in updated_since(client, status, cutoff):
                beatmapsets[beatmapset["id"]] = beatmapset
    return beatmapsets


def merge(
    catalog: pl.DataFrame, beatmapsets: dict[int, dict], deleted_at: str
) -> tuple[pl.DataFrame, set[int], int]:
    records = [
        record
        for beatmapset in beatmapsets.values()
        for record in beatmap_records(beatmapset).values()
    ]
    if not records:
        return catalog, set(), 0
    fetched = pl.DataFrame(
        records,
        schema={column: catalog.schema[column] for column in records[0]},
        strict=False,
    )
    fetched_ids = fetched["id"].implode()
    kept = [column for column in catalog.columns if column not in fetched.columns]
    known = catalog.filter(pl.col("id").is_in(fetched_ids))
    changed = fetched.join(
        known.select("id", pl.col("checksum").alias("known_checksum")),
        on="id",
        how="left",
    ).filter(
        pl.col("known_checksum").is_null()
        | (pl.col("checksum") != pl.col("known_checksum"))
    )
    removed = (
        pl.col("beatmapset_id").is_in(list(beatmapsets))
        & ~pl.col("id").is_in(fetched_ids)
        & pl.col("deleted_at").is_null()
    )
    unchanged = catalog.filter(~pl.col("id").is_in(fetched_ids))
    updated = pl.concat(
        [
            unchanged.with_columns(
                pl.when(removed)
                .then(pl.lit(deleted_at))
                .otherwise(pl.col("deleted_at"))
                .alias("deleted_at")
            ),
            fetched.join(known.select("id", *kept), on="id", how="left").select(
                catalog.columns
            ),
        ]
    )
    return updated, set(changed["id"]), unchanged.filter(removed).height


def sync(since: date | None = None) -> set[int]:
    if since is None:
        if not SYNC_STATE_PATH.exists():
            raise SystemExit("the first sync needs --since YYYY-MM-DD")
        since = date.fromisoformat(
            json.loads(SYNC_STATE_PATH.read_text())["updated_through"]
        )
    started = datetime.now(UTC)
    beatmapsets = fetch_beatmapsets(
        datetime(since.year, since.month, since.day, tzinfo=UTC)
    )
    catalog, changed, removed = merge(
        pl.read_parquet(BEATMAPS_PATH), beatmapsets, str(started)
    )
    replace_atomically(BEATMAPS_PATH, catalog.write_parquet)
    replace_atomically(
        SYNC_STATE_PATH,
        lambda path: path.write_text(
            json.dumps({"updated_through": (started - OVERLAP).date().isoformat()})
        ),
    )
    print(
        f"Synced {len(beatmapsets):,} sets: {len(changed):,} maps new or changed, "
        f"{removed:,} removed",
        flush=True,
    )
    return changed
