from datetime import datetime

import httpx
import pandas as pd

from core.artifacts import replace_atomically
from scripts.common.api import Throttle, osu_client
from scripts.common.paths import BEATMAPS_PATH
from scripts.common.progress import ProgressLog

SETTLED_STATUSES = {"1", "2", "4"}
LOOKUP_BATCH = 50
BEATMAP_COLUMNS = (
    "id",
    "beatmapset_id",
    "user_id",
    "version",
    "mode",
    "mode_int",
    "difficulty_rating",
    "cs",
    "ar",
    "accuracy",
    "drain",
    "bpm",
    "total_length",
    "hit_length",
    "count_circles",
    "count_sliders",
    "count_spinners",
    "max_combo",
    "playcount",
    "passcount",
    "url",
    "checksum",
    "is_scoreable",
    "convert",
)
SET_COLUMNS = (
    "artist",
    "artist_unicode",
    "title",
    "title_unicode",
    "creator",
    "source",
    "tags",
    "nsfw",
    "video",
    "storyboard",
    "favourite_count",
    "play_count",
)
throttle = Throttle(1.0)


def timestamp(value: str | None) -> str | None:
    return None if value is None else str(datetime.fromisoformat(value))


def beatmap_record(beatmap: dict) -> dict:
    beatmapset = beatmap["beatmapset"]
    status = str(beatmap["ranked"])
    return {
        **{column: beatmap[column] for column in BEATMAP_COLUMNS},
        "status": status,
        "ranked": status,
        "last_updated": timestamp(beatmap["last_updated"]),
        "deleted_at": timestamp(beatmap["deleted_at"]),
        "owners": " ".join(str(owner["id"]) for owner in beatmap.get("owners") or []),
        **{column: beatmapset.get(column) for column in SET_COLUMNS},
        "ranked_date": timestamp(beatmapset.get("ranked_date")),
        "submitted_date": timestamp(beatmapset.get("submitted_date")),
    }


def get_beatmaps(client: httpx.Client, params: list[tuple[str, int]]) -> httpx.Response:
    return client.get("/beatmaps", params=params).raise_for_status()


def lookup(label: str, ids: list[int]) -> dict[int, dict]:
    records = {}
    with osu_client(throttle) as client, ProgressLog(label, len(ids)) as progress:
        for start in range(0, len(ids), LOOKUP_BATCH):
            params = [
                ("ids[]", beatmap_id)
                for beatmap_id in ids[start : start + LOOKUP_BATCH]
            ]
            response = throttle(get_beatmaps, client, params)
            for beatmap in response.json()["beatmaps"]:
                records[beatmap["id"]] = beatmap_record(beatmap)
            progress.update(len(params))
    return records


def upsert(catalog: pd.DataFrame, records: list[dict]) -> pd.DataFrame:
    if not records:
        return catalog
    new = pd.DataFrame(records)
    return pd.concat([catalog[~catalog["id"].isin(new["id"])], new], ignore_index=True)


def write_catalog(catalog: pd.DataFrame) -> None:
    replace_atomically(
        BEATMAPS_PATH, lambda path: catalog.to_parquet(path, index=False)
    )


def refresh_metadata(ids: set[int]) -> None:
    catalog = pd.read_parquet(BEATMAPS_PATH)
    settled = set(catalog.loc[catalog["status"].isin(SETTLED_STATUSES), "id"])
    unsettled = sorted(ids - settled)
    if not unsettled:
        return
    records = lookup("Archive metadata", unsettled)
    write_catalog(upsert(catalog, list(records.values())))
    print(f"Refreshed metadata for {len(records):,} of {len(unsettled):,} maps")
