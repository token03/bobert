from __future__ import annotations

import asyncio
import json
import logging
import os
import sqlite3
import time
from typing import Any
from urllib.parse import quote, urlencode

import httpx

from core.mirrors import BeatmapUnavailableError, parse_retry_after
from server.runtime import MODE_BY_LABEL

log = logging.getLogger("uvicorn.error")

TOKEN_URL = "https://osu.ppy.sh/oauth/token"
OSU_API_VERSION = "20241024"
TOKEN_REFRESH_SKEW_SECONDS = 300
REQUEST_INTERVAL_SECONDS = 1.0
MAX_PLAYS = 100
PLAYS_TTL_SECONDS = 24 * 60 * 60
MAX_BACKOFF_SECONDS = 600.0
MAP_FIELDS = (
    "id",
    "beatmapset_id",
    "user_id",
    "version",
    "mode",
    "difficulty_rating",
    "ar",
    "cs",
    "accuracy",
    "drain",
    "bpm",
    "total_length",
    "checksum",
    "deleted_at",
)
SET_FIELDS = (
    "artist",
    "title",
    "creator",
    "favourite_count",
    "play_count",
    "ranked_date",
    "submitted_date",
)


class OsuUnavailableError(RuntimeError):
    def __init__(self, retry_after: float):
        super().__init__(f"osu! is unavailable, retry in {retry_after:.0f}s")
        self.retry_after = retry_after


class OsuClient:
    def __init__(self, client: httpx.AsyncClient, cache: sqlite3.Connection):
        self.client = client
        self.client_id = int(os.environ["OSU_CLIENT_ID"])
        self.client_secret = os.environ["OSU_CLIENT_SECRET"]
        self.redirect_uri = os.environ["OSU_REDIRECT_URI"]
        if not self.client_secret or not self.redirect_uri:
            raise RuntimeError("OSU_CLIENT_SECRET and OSU_REDIRECT_URI are required")
        self._token = ""
        self._refresh_at = 0.0
        self._token_lock = asyncio.Lock()
        self._pace_lock = asyncio.Lock()
        self._next_request = 0.0
        self._blocked_until = 0.0
        self._backoff = 0.0
        self._cache = cache
        cache.execute(
            """
            CREATE TABLE IF NOT EXISTS top_plays (
                user_id INTEGER NOT NULL,
                ruleset TEXT NOT NULL,
                fetched_at INTEGER NOT NULL,
                plays TEXT NOT NULL,
                PRIMARY KEY (user_id, ruleset)
            )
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

    def _back_off(self, retry_after: str | None = None) -> OsuUnavailableError:
        now = time.monotonic()
        if now >= self._blocked_until:
            self._backoff = min(max(self._backoff * 2, 1.0), MAX_BACKOFF_SECONDS)
            delay = parse_retry_after(retry_after) or self._backoff
            self._blocked_until = now + delay
            log.warning("osu! backoff for %.0fs", delay)
        return OsuUnavailableError(self._blocked_until - now)

    async def _send(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        self._ensure_available()
        await self._pace()
        self._ensure_available()
        try:
            response = await self.client.request(method, url, **kwargs)
        except httpx.TransportError as error:
            raise self._back_off() from error
        if response.status_code == 429 or response.status_code >= 500:
            raise self._back_off(response.headers.get("retry-after"))
        self._backoff = 0.0
        return response

    async def _request_token(self, **grant: str) -> dict[str, Any]:
        response = await self._send(
            "POST",
            TOKEN_URL,
            json={
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                **grant,
            },
        )
        response.raise_for_status()
        return response.json()

    async def _request(self, path: str, token: str, params: Any = None) -> Any:
        return await self._send(
            "GET",
            f"https://osu.ppy.sh/api/v2/{path}",
            params=params,
            headers={
                "Authorization": f"Bearer {token}",
                "x-api-version": OSU_API_VERSION,
            },
        )

    async def _app_token(self, refresh: bool = False) -> str:
        async with self._token_lock:
            if refresh or self._refresh_at <= time.time():
                data = await self._request_token(
                    grant_type="client_credentials", scope="public"
                )
                self._token = data["access_token"]
                self._refresh_at = (
                    time.time() + data["expires_in"] - TOKEN_REFRESH_SKEW_SECONDS
                )
            return self._token

    async def _get(self, path: str, params: Any = None) -> Any:
        response = await self._request(path, await self._app_token(), params)
        if response.status_code == 401:
            token = await self._app_token(refresh=True)
            response = await self._request(path, token, params)
        response.raise_for_status()
        return response.json()

    async def start(self) -> None:
        await self._app_token()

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
        grant = await self._request_token(
            code=code, grant_type="authorization_code", redirect_uri=self.redirect_uri
        )
        response = await self._request("me", grant["access_token"])
        response.raise_for_status()
        return parse_player(response.json())

    async def player(self, username: str) -> dict[str, Any]:
        return parse_player(await self._get(f"users/@{quote(username, safe='')}"))

    async def metadata(self, beatmap_id: int) -> dict[str, Any]:
        data = await self._get("beatmaps", {"ids[]": beatmap_id})
        if not data["beatmaps"]:
            raise BeatmapUnavailableError(beatmap_id)
        return parse_beatmap(data["beatmaps"][0])

    async def top_plays(self, user_id: int, ruleset: str) -> list[dict[str, Any]]:
        now = int(time.time())
        fresh_after = now - PLAYS_TTL_SECONDS
        row = self._cache.execute(
            "SELECT plays FROM top_plays WHERE user_id = ? AND ruleset = ? AND fetched_at > ?",
            (user_id, ruleset, fresh_after),
        ).fetchone()
        if row is not None:
            return json.loads(row[0])
        scores = await self._get(
            f"users/{user_id}/scores/best", {"mode": ruleset, "limit": MAX_PLAYS}
        )
        plays = [parse_play(score) for score in scores]
        self._cache.execute(
            "DELETE FROM top_plays WHERE fetched_at <= ?", (fresh_after,)
        )
        self._cache.execute(
            "INSERT OR REPLACE INTO top_plays VALUES (?, ?, ?, ?)",
            (user_id, ruleset, now, json.dumps(plays)),
        )
        return plays

    async def favourites(self, user_id: int, ruleset: str) -> list[dict[str, Any]]:
        beatmapsets = await self._get(
            f"users/{user_id}/beatmapsets/favourite", {"limit": MAX_PLAYS}
        )
        favourites = []
        for beatmapset in beatmapsets:
            beatmaps = [
                {"beatmap_id": beatmap["id"], "stars": beatmap["difficulty_rating"]}
                for beatmap in beatmapset.get("beatmaps") or []
                if beatmap["mode"] == ruleset
            ]
            if beatmaps:
                favourites.append(
                    {"beatmapset_id": beatmapset["id"], "beatmaps": beatmaps}
                )
        return favourites


def parse_beatmap(beatmap: dict[str, Any]) -> dict[str, Any]:
    beatmapset = beatmap.get("beatmapset") or {}
    return {
        **{field: beatmap.get(field) for field in MAP_FIELDS},
        **{field: beatmapset.get(field) for field in SET_FIELDS},
        "status": str(beatmap["ranked"]),
    }


def parse_player(user: dict[str, Any]) -> dict[str, Any]:
    return {
        "user_id": user["id"],
        "username": user["username"],
        "mode": MODE_BY_LABEL[user["playmode"]],
    }


def parse_play(score: dict[str, Any]) -> dict[str, Any]:
    return {
        "beatmap_id": score["beatmap_id"],
        "stars": (score.get("beatmap") or {}).get("difficulty_rating"),
        "mods": [
            mod["acronym"] for mod in score.get("mods", []) if mod["acronym"] != "CL"
        ],
    }
