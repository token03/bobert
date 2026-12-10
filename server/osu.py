from __future__ import annotations

import asyncio
import json
import logging
import os
import sqlite3
import time
from enum import Enum
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import httpx

from core.osu import is_osu_file

log = logging.getLogger("uvicorn.error")

OSU_API_VERSION = "20241024"
TOKEN_REFRESH_SKEW_SECONDS = 300
REQUEST_INTERVAL_SECONDS = 1.0
MAX_PLAYS = 100
PLAYS_TTL_SECONDS = 24 * 60 * 60
MAX_BACKOFF_SECONDS = 600.0


class BeatmapUnavailableError(ValueError):
    pass


class OsuUnavailableError(RuntimeError):
    def __init__(self, retry_after: float):
        super().__init__(f"osu! is unavailable, retry in {retry_after:.0f}s")
        self.retry_after = retry_after


class OsuClient:
    def __init__(self, client: httpx.AsyncClient, plays_cache: Path):
        self.client = client
        self.client_id = int(os.environ["OSU_CLIENT_ID"])
        self.client_secret = os.environ["OSU_CLIENT_SECRET"]
        self.redirect_uri = os.environ["OSU_REDIRECT_URI"]
        if not self.client_secret or not self.redirect_uri:
            raise RuntimeError("OSU_CLIENT_SECRET and OSU_REDIRECT_URI are required")
        self._token: str | None = None
        self._expires_at = 0.0
        self._token_lock = asyncio.Lock()
        self._pace_lock = asyncio.Lock()
        self._next_request = 0.0
        self._blocked_until = 0.0
        self._backoff = 0.0
        self._metadata: dict[int, dict[str, Any]] = {}
        self._metadata_tasks: dict[int, asyncio.Task[dict[str, Any]]] = {}
        self._plays = sqlite3.connect(plays_cache, isolation_level=None)
        self._plays.executescript(
            """
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = NORMAL;
            CREATE TABLE IF NOT EXISTS top_plays (
                user_id INTEGER NOT NULL,
                ruleset TEXT NOT NULL,
                fetched_at INTEGER NOT NULL,
                plays TEXT NOT NULL,
                PRIMARY KEY (user_id, ruleset)
            ) WITHOUT ROWID;
            """
        )

    async def _pace(self) -> None:
        async with self._pace_lock:
            await asyncio.sleep(self._next_request - time.monotonic())
            self._next_request = time.monotonic() + REQUEST_INTERVAL_SECONDS

    def _ensure_available(self) -> None:
        remaining = self._blocked_until - time.monotonic()
        if remaining > 0:
            raise OsuUnavailableError(remaining)

    def _back_off(self, retry_after: str | None) -> None:
        now = time.monotonic()
        if now < self._blocked_until:
            return
        self._backoff = min(max(self._backoff * 2, 1.0), MAX_BACKOFF_SECONDS)
        delay = (
            float(retry_after)
            if retry_after and retry_after.isdigit()
            else self._backoff
        )
        self._blocked_until = now + delay
        log.warning("osu! backoff for %.0fs", delay)

    async def _send(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        self._ensure_available()
        await self._pace()
        self._ensure_available()
        try:
            response = await self.client.request(method, url, **kwargs)
        except httpx.TransportError:
            self._back_off(None)
            raise OsuUnavailableError(self._blocked_until - time.monotonic())
        if response.status_code == 429 or response.status_code >= 500:
            self._back_off(response.headers.get("retry-after"))
            raise OsuUnavailableError(self._blocked_until - time.monotonic())
        self._backoff = 0.0
        return response

    def authorize_url(self, state: str) -> str:
        query = urlencode(
            {
                "client_id": self.client_id,
                "redirect_uri": self.redirect_uri,
                "response_type": "code",
                "scope": "identify",
                "state": state,
            }
        )
        return f"https://osu.ppy.sh/oauth/authorize?{query}"

    async def identify(self, code: str) -> dict[str, Any]:
        response = await self._send(
            "POST",
            "https://osu.ppy.sh/oauth/token",
            json={
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "code": code,
                "grant_type": "authorization_code",
                "redirect_uri": self.redirect_uri,
            },
        )
        response.raise_for_status()
        response = await self._send(
            "GET",
            "https://osu.ppy.sh/api/v2/me",
            headers={
                "Authorization": f"Bearer {response.json()['access_token']}",
                "x-api-version": OSU_API_VERSION,
            },
        )
        response.raise_for_status()
        return parse_player(response.json())

    async def start(self) -> None:
        await self._access_token()

    def close(self) -> None:
        self._plays.close()

    async def _access_token(self, force: bool = False) -> str:
        if (
            not force
            and self._token
            and self._expires_at > time.time() + TOKEN_REFRESH_SKEW_SECONDS
        ):
            return self._token
        async with self._token_lock:
            if (
                not force
                and self._token
                and self._expires_at > time.time() + TOKEN_REFRESH_SKEW_SECONDS
            ):
                return self._token
            response = await self._send(
                "POST",
                "https://osu.ppy.sh/oauth/token",
                json={
                    "client_id": self.client_id,
                    "client_secret": self.client_secret,
                    "grant_type": "client_credentials",
                    "scope": "public",
                },
            )
            response.raise_for_status()
            data = response.json()
            self._token = str(data["access_token"])
            self._expires_at = time.time() + int(data.get("expires_in", 0))
            return self._token

    async def metadata(self, beatmap_id: int) -> dict[str, Any]:
        cached = self._metadata.get(beatmap_id)
        if cached is not None:
            return cached
        task = self._metadata_tasks.get(beatmap_id)
        if task is None:
            task = asyncio.create_task(self._fetch_metadata(beatmap_id))
            self._metadata_tasks[beatmap_id] = task
        try:
            metadata = await asyncio.shield(task)
            self._metadata[beatmap_id] = metadata
            if len(self._metadata) > 256:
                self._metadata.pop(next(iter(self._metadata)))
            return metadata
        finally:
            if task.done() and self._metadata_tasks.get(beatmap_id) is task:
                self._metadata_tasks.pop(beatmap_id, None)

    async def _fetch_metadata(self, beatmap_id: int) -> dict[str, Any]:
        data = await self._get("beatmaps", [("ids[]", int(beatmap_id))])
        beatmaps = data.get("beatmaps", []) if isinstance(data, dict) else []
        if not beatmaps:
            raise BeatmapUnavailableError(f"beatmap {beatmap_id} is unavailable")
        metadata = parse_beatmap_metadata(beatmaps[0])
        if metadata.get("deleted_at"):
            raise BeatmapUnavailableError(f"beatmap {beatmap_id} is unavailable")
        return metadata

    async def top_plays(
        self, user_id: int, ruleset: str, limit: int
    ) -> list[dict[str, Any]]:
        fresh_after = int(time.time()) - PLAYS_TTL_SECONDS
        row = self._plays.execute(
            "SELECT plays FROM top_plays WHERE user_id = ? AND ruleset = ? AND fetched_at > ?",
            (user_id, ruleset, fresh_after),
        ).fetchone()
        if row is not None:
            return json.loads(row[0])[:limit]
        scores = await self._get(
            f"users/{int(user_id)}/scores/best", {"mode": ruleset, "limit": MAX_PLAYS}
        )
        plays = [parse_play(score) for score in scores]
        self._plays.execute(
            "DELETE FROM top_plays WHERE fetched_at <= ?", (fresh_after,)
        )
        self._plays.execute(
            "INSERT OR REPLACE INTO top_plays VALUES (?, ?, ?, ?)",
            (
                user_id,
                ruleset,
                int(time.time()),
                json.dumps(plays, separators=(",", ":")),
            ),
        )
        return plays[:limit]

    async def favourites(
        self, user_id: int, ruleset: str, limit: int
    ) -> list[dict[str, Any]]:
        beatmapsets = await self._get(
            f"users/{int(user_id)}/beatmapsets/favourite", {"limit": limit}
        )
        results = []
        for beatmapset in beatmapsets:
            beatmaps = [
                {
                    "beatmap_id": beatmap["id"],
                    "stars": beatmap.get("difficulty_rating"),
                }
                for beatmap in beatmapset.get("beatmaps") or []
                if beatmap.get("mode") == ruleset
            ]
            if beatmaps:
                results.append(
                    {"beatmapset_id": beatmapset["id"], "beatmaps": beatmaps}
                )
        return results

    async def player(self, username: str) -> dict[str, Any]:
        user = await self._get(f"users/@{username}", {})
        return {**parse_player(user), "playmode": user["playmode"]}

    async def _get(self, path: str, params: Any) -> Any:
        response = await self._request(path, params)
        if response.status_code == 401:
            response = await self._request(path, params, force=True)
        response.raise_for_status()
        return response.json()

    async def _request(
        self, path: str, params: Any, force: bool = False
    ) -> httpx.Response:
        token = await self._access_token(force)
        return await self._send(
            "GET",
            f"https://osu.ppy.sh/api/v2/{path}",
            params=params,
            headers={
                "Authorization": f"Bearer {token}",
                "x-api-version": OSU_API_VERSION,
            },
        )

    async def download(self, beatmap_id: int) -> bytes:
        response = await self._send(
            "GET",
            f"https://osu.ppy.sh/osu/{int(beatmap_id)}",
            headers={
                "User-Agent": "bobert-api/0.1 (+https://osu.ppy.sh)",
                "Accept": "text/plain,*/*;q=0.8",
            },
        )
        if response.status_code != 200 or not is_osu_file(response.content):
            raise BeatmapUnavailableError(f"beatmap {beatmap_id} is unavailable")
        return response.content


def parse_beatmap_metadata(beatmap: dict[str, Any]) -> dict[str, Any]:
    metadata = {
        key: json_data(value) for key, value in beatmap.items() if key != "beatmapset"
    }
    beatmapset = beatmap.get("beatmapset") or {}
    for key in (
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
        "ranked_date",
        "submitted_date",
    ):
        metadata[key] = json_data(beatmapset.get(key))
    if isinstance(metadata.get("ranked"), int):
        metadata["status"] = str(metadata["ranked"])
    owners = metadata.get("owners")
    if owners:
        metadata["owners"] = " ".join(str(owner["id"]) for owner in owners)
    return metadata


def parse_player(user: dict[str, Any]) -> dict[str, Any]:
    return {
        "user_id": user["id"],
        "username": user["username"],
        "avatar_url": user.get("avatar_url"),
    }


def parse_play(score: dict[str, Any]) -> dict[str, Any]:
    return {
        "beatmap_id": score["beatmap_id"],
        "pp": score.get("pp"),
        "accuracy": score["accuracy"],
        "rank": score["rank"],
        "stars": (score.get("beatmap") or {}).get("difficulty_rating"),
        "mods": [
            mod["acronym"] for mod in score.get("mods", []) if mod["acronym"] != "CL"
        ],
        "ended_at": score["ended_at"],
    }


def json_data(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: json_data(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_data(item) for item in value]
    if isinstance(value, Enum):
        return value.value
    return value
