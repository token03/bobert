from __future__ import annotations

import asyncio
import hmac
import json
import logging
import math
import os
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal, Self

THREAD_COUNT = min(
    2, os.cpu_count() or 1, max(1, int(os.getenv("TORCH_NUM_THREADS", "2")))
)
for _variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "POLARS_MAX_THREADS",
    "TORCH_NUM_THREADS",
):
    os.environ[_variable] = str(THREAD_COUNT)

import httpx
import numpy as np
import torch
import uvicorn

torch.set_num_threads(THREAD_COUNT)

from fastapi import Depends, FastAPI, HTTPException, Path, Query, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exception_handlers import http_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator
from starlette.concurrency import run_in_threadpool

from core.mirrors import MirrorPool, MirrorsUnavailableError
from core.modes import MODES, ModeName
from server import auth
from server.mods import ModCombo, mod_combo
from server.osu import (
    MAX_PLAYS,
    BeatmapUnavailableError,
    OsuClient,
    OsuUnavailableError,
)
from server.plays import group_plays
from server.runtime import (
    CACHE_DB,
    Runtime,
    RuntimeRegistry,
    metadata_complete,
    metadata_mode,
    public_summary,
)

MAX_RECOMMEND_TOP_K = 1000
MAX_RECOMMEND_DEPTH = 5000
MAX_RECOMMEND_SOURCES = 100
MAX_UNINDEXED_SOURCES = 5
MIRROR_PATIENCE_SECONDS = 10.0
DEV_USERNAME = os.getenv("DEV_USERNAME")
MODE_BY_LABEL = {mode.label: name for name, mode in MODES.items()}


log = logging.getLogger("uvicorn.error")


class RecommendFilters(BaseModel):
    min_sr: float | None = Field(default=None, ge=0)
    max_sr: float | None = Field(default=None, ge=0)
    min_ar: float | None = Field(default=None, ge=0)
    max_ar: float | None = Field(default=None, ge=0)
    min_cs: float | None = Field(default=None, ge=0)
    max_cs: float | None = Field(default=None, ge=0)
    min_accuracy: float | None = Field(default=None, ge=0)
    max_accuracy: float | None = Field(default=None, ge=0)
    min_drain: float | None = Field(default=None, ge=0)
    max_drain: float | None = Field(default=None, ge=0)
    min_bpm: float | None = Field(default=None, ge=0)
    max_bpm: float | None = Field(default=None, ge=0)
    min_length: float | None = Field(default=None, ge=0)
    max_length: float | None = Field(default=None, ge=0)
    status: list[Annotated[str, Field(max_length=32)]] = Field(
        default_factory=list, max_length=16
    )
    min_date: str | None = Field(default=None, pattern=r"^\d{4}-(0[1-9]|1[0-2])$")
    max_date: str | None = Field(default=None, pattern=r"^\d{4}-(0[1-9]|1[0-2])$")
    mods: ModCombo | None = None
    min_pp: float | None = Field(default=None, ge=0)
    max_pp: float | None = Field(default=None, ge=0)
    exclude_same_set: bool = True

    @model_validator(mode="after")
    def check_pp_mods(self) -> Self:
        if self.mods is None and (self.min_pp is not None or self.max_pp is not None):
            raise ValueError("min_pp and max_pp require mods")
        return self


class RecommendRequest(BaseModel):
    mode: ModeName | None = None
    beatmap_ids: list[Annotated[int, Field(gt=0)]] = Field(
        min_length=1, max_length=MAX_RECOMMEND_SOURCES
    )
    top_k: int = Field(default=20, ge=1, le=MAX_RECOMMEND_TOP_K)
    offset: int = Field(default=0, ge=0)
    filters: RecommendFilters = Field(default_factory=RecommendFilters)
    distinct: bool = False

    @model_validator(mode="after")
    def check_depth(self) -> Self:
        if self.offset + self.top_k > MAX_RECOMMEND_DEPTH:
            raise ValueError(f"offset + top_k must be at most {MAX_RECOMMEND_DEPTH}")
        return self


class BeatmapSummary(BaseModel):
    mode: ModeName
    beatmap_id: int
    beatmapset_id: int | None
    artist: str | None
    title: str | None
    creator: str | None
    user_id: int | None
    version: str | None
    status: str | int | None
    stars: float | None
    ar: float | None
    cs: float | None
    accuracy: float | None
    drain: float | None
    bpm: float | None
    total_length: float | None
    play_count: int | None
    favourite_count: int | None
    last_updated: str | None
    ranked_date: str | None
    submitted_date: str | None
    release_date: str | None
    url: str


class ModDifficulty(BaseModel):
    stars: float | None
    pp: float | None


class RecommendedBeatmap(BeatmapSummary):
    difficulties: dict[str, ModDifficulty]


class ScoredBeatmap(RecommendedBeatmap):
    score: float


class DefaultRecommendResponse(BaseModel):
    count: int
    results: list[RecommendedBeatmap]


class Histogram(BaseModel):
    min: int
    width: int
    counts: list[int]


class RecommendSource(BaseModel):
    beatmap_id: int
    cache: Literal["hit", "miss"]
    metadata: RecommendedBeatmap


class RecommendResponse(BaseModel):
    sources: list[RecommendSource]
    count: int
    results: list[ScoredBeatmap]


class PlayerProfile(BaseModel):
    user_id: int
    username: str
    avatar_url: str | None
    mode: ModeName


class Session(BaseModel):
    user_id: int
    username: str


class Play(BaseModel):
    beatmap_id: int
    pp: float | None
    accuracy: float
    rank: str
    stars: float | None = None
    mods: list[str]
    ended_at: str


class PlaysResponse(BaseModel):
    plays: list[Play]


class FavouriteBeatmap(BaseModel):
    beatmap_id: int
    stars: float | None = None


class FavouriteBeatmapset(BaseModel):
    beatmapset_id: int
    beatmaps: list[FavouriteBeatmap]


class FavouritesResponse(BaseModel):
    beatmapsets: list[FavouriteBeatmapset]


class GroupPlay(BaseModel):
    beatmap_id: int = Field(gt=0)
    mods: list[Annotated[str, Field(max_length=4)]] = Field(max_length=16)


class GroupRequest(BaseModel):
    mode: ModeName
    plays: list[GroupPlay] = Field(min_length=1, max_length=MAX_PLAYS)


class PlayGroup(BaseModel):
    label: str
    mods: str
    beatmap_ids: list[int]


class GroupResponse(BaseModel):
    groups: list[PlayGroup]
    ss_pp: list[float]
    sources: list[BeatmapSummary]
    missing: list[int]


class RequestLoggingMiddleware:
    def __init__(self, app: Any):
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {key.lower(): value for key, value in scope.get("headers", [])}
        request_id = headers.get(b"x-request-id", str(uuid.uuid4()).encode()).decode(
            errors="replace"
        )
        client_ip = request_client_ip(scope, headers)
        cookie = headers.get(b"cookie")
        session = auth.cookie_session(
            cookie.decode(errors="replace") if cookie else None
        )
        user = f"{session['user_id']}:{session['username']}" if session else "-"
        log_fields: dict[str, Any] = {}
        scope.setdefault("state", {})["log_fields"] = log_fields
        start = time.perf_counter()
        status = 500
        logged = False

        async def send_logged(message: dict[str, Any]) -> None:
            nonlocal status, logged
            if message["type"] == "http.response.start":
                status = message["status"]
                elapsed = (time.perf_counter() - start) * 1000
                response_headers = list(message.get("headers", []))
                response_headers.append((b"x-request-id", request_id.encode()))
                response_headers.append(
                    (b"x-process-time-ms", f"{elapsed:.2f}".encode())
                )
                if session:
                    response_headers.append((b"x-bobert-user", user.encode()))
                message["headers"] = response_headers
            await send(message)
            if (
                message["type"] == "http.response.body"
                and not message.get("more_body", False)
                and not logged
            ):
                logged = True
                elapsed = (time.perf_counter() - start) * 1000
                if not (scope["path"] == "/health" and status < 400):
                    extra = "".join(f" {k}={v}" for k, v in log_fields.items())
                    log.info(
                        "request_id=%s client_ip=%s user=%s method=%s path=%s status=%d elapsed_ms=%.2f%s",
                        request_id,
                        client_ip,
                        user,
                        scope["method"],
                        scope["path"],
                        status,
                        elapsed,
                        extra,
                    )

        try:
            await self.app(scope, receive, send_logged)
        except Exception:
            elapsed = (time.perf_counter() - start) * 1000
            log.exception(
                "uncaught request exception request_id=%s client_ip=%s user=%s method=%s path=%s status=500 elapsed_ms=%.2f",
                request_id,
                client_ip,
                user,
                scope["method"],
                scope["path"],
                elapsed,
            )
            raise


_runtime: RuntimeRegistry | None = None
_osu: OsuClient | None = None
_mirrors: MirrorPool | None = None
_http_client: httpx.AsyncClient | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global _http_client, _mirrors, _osu, _runtime
    _mirrors = MirrorPool(
        os.environ["MIRROR_CONTACT"], os.environ.get("BEATCONNECT_API_TOKEN")
    )
    _http_client = httpx.AsyncClient(
        timeout=20.0,
        limits=httpx.Limits(max_keepalive_connections=50, max_connections=100),
    )
    try:
        _runtime = await run_in_threadpool(RuntimeRegistry)
        _osu = OsuClient(_http_client, CACHE_DB.with_name("plays.sqlite"))
        await _osu.start()
        yield
    finally:
        await _http_client.aclose()
        _http_client = None
        _mirrors.close()
        _mirrors = None
        if _osu is not None:
            _osu.close()
        _osu = None
        _runtime = None


app = FastAPI(
    title="bobert-api",
    version="0.1.0",
    lifespan=lifespan,
    openapi_url="/api/openapi.json",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    swagger_ui_oauth2_redirect_url="/api/docs/oauth2-redirect",
)
app.add_middleware(GZipMiddleware, compresslevel=5)
app.add_middleware(RequestLoggingMiddleware)


@app.exception_handler(OsuUnavailableError)
@app.exception_handler(MirrorsUnavailableError)
def upstream_unavailable(
    _: Request, exc: OsuUnavailableError | MirrorsUnavailableError
) -> JSONResponse:
    return JSONResponse(
        {"detail": str(exc)},
        status_code=503,
        headers={"Retry-After": str(math.ceil(exc.retry_after))},
    )


@app.exception_handler(RequestValidationError)
def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
    errors = exc.errors()
    location = ".".join(str(part) for part in errors[0]["loc"])
    request.state.log_fields["error"] = json.dumps(f"{location}:{errors[0]['type']}")
    return JSONResponse(
        {
            "detail": "bobert was updated. Please refresh the page.",
            "errors": jsonable_encoder(errors),
        },
        status_code=422,
    )


@app.exception_handler(HTTPException)
async def http_error(request: Request, exc: HTTPException) -> Response:
    request.state.log_fields["error"] = json.dumps(exc.detail)
    return await http_exception_handler(request, exc)


@app.get("/api/modes")
def available_modes() -> dict[str, Any]:
    return {"modes": list(_runtime.runtimes) if _runtime else []}


@app.get("/health")
def health() -> dict[str, bool]:
    return {"ok": True}


@app.get("/api/auth/login")
async def login(
    next: Annotated[str, Query(pattern=r"^/([^/\\].*)?$")] = "/",
) -> RedirectResponse:
    if DEV_USERNAME:
        return start_session(await get_osu().player(DEV_USERNAME), next)
    state = secrets.token_urlsafe(16)
    response = RedirectResponse(get_osu().authorize_url(state), status_code=302)
    response.set_cookie(
        auth.STATE_COOKIE,
        auth.sign({"state": state, "next": next}, auth.STATE_SECONDS),
        max_age=auth.STATE_SECONDS,
        path="/api/auth",
        secure=True,
        httponly=True,
        samesite="lax",
    )
    return response


@app.get("/api/auth/callback")
async def login_callback(request: Request, code: str, state: str) -> RedirectResponse:
    pending = auth.verify(request.cookies.get(auth.STATE_COOKIE))
    if pending is None or not hmac.compare_digest(pending["state"], state):
        raise HTTPException(status_code=400, detail="login expired; try again")
    response = start_session(await get_osu().identify(code), pending["next"])
    response.delete_cookie(auth.STATE_COOKIE, path="/api/auth")
    return response


def start_session(user: dict[str, Any], destination: str) -> RedirectResponse:
    session = {"user_id": user["user_id"], "username": user["username"]}
    log.info("login user=%s:%s", session["user_id"], session["username"])
    response = RedirectResponse(destination, status_code=302)
    response.set_cookie(
        auth.SESSION_COOKIE,
        auth.sign(session, auth.SESSION_SECONDS),
        max_age=auth.SESSION_SECONDS,
        secure=True,
        httponly=True,
        samesite="lax",
    )
    response.set_cookie(
        auth.SESSION_HINT_COOKIE,
        "1",
        max_age=auth.SESSION_SECONDS,
        secure=True,
        httponly=False,
        samesite="lax",
    )
    return response


@app.post("/api/auth/logout", status_code=204)
def logout(response: Response) -> None:
    response.delete_cookie(auth.SESSION_COOKIE)
    response.delete_cookie(auth.SESSION_HINT_COOKIE)


def require_session(request: Request, response: Response) -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    session = auth.verify(request.cookies.get(auth.SESSION_COOKIE))
    if session is None:
        raise HTTPException(status_code=401, detail="not logged in")
    return session


@app.get("/api/me", response_model=Session)
def me(session: Annotated[dict[str, Any], Depends(require_session)]) -> dict[str, Any]:
    return session


@app.get("/api/me/groups", response_model=GroupResponse)
async def my_groups(
    session: Annotated[dict[str, Any], Depends(require_session)],
    mode: ModeName = "std",
) -> dict[str, Any]:
    plays = await get_osu().top_plays(session["user_id"], MODES[mode].label, MAX_PLAYS)
    return await run_in_threadpool(
        play_groups, mode, [(play["beatmap_id"], play["mods"]) for play in plays]
    )


@app.get("/api/search/{mode}")
def search_catalog(request: Request, mode: ModeName) -> Response:
    path = get_runtime(mode).artifacts.search
    response = StaticFiles().file_response(path, path.stat(), request.scope)
    response.headers["Cache-Control"] = "no-cache"
    if response.status_code == 200:
        response.headers["Content-Type"] = "application/octet-stream"
        response.headers["Content-Encoding"] = "br"
    return response


@app.get("/api/histograms/{mode}", response_model=dict[str, Histogram])
def catalog_histograms(
    response: Response, mode: ModeName, mods: ModCombo = "nm"
) -> dict[str, Any]:
    response.headers["Cache-Control"] = (
        "public, max-age=604800, stale-while-revalidate=31536000"
    )
    return get_runtime(mode).mode_histograms(mods)


@app.get("/api/recommend", response_model=DefaultRecommendResponse)
def default_recommend(
    response: Response,
    seed: int | None = None,
    mode: ModeName = "std",
    mods: ModCombo | None = None,
) -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    results = get_runtime(mode).default_summaries(seed, mods)
    return {"count": len(results), "results": results}


@app.post("/api/recommend", response_model=RecommendResponse)
async def recommend(request: Request, payload: RecommendRequest) -> dict[str, Any]:
    beatmap_ids = list(dict.fromkeys(payload.beatmap_ids))
    shown_ids = ",".join(str(bid) for bid in beatmap_ids[:5])
    if len(beatmap_ids) > 5:
        shown_ids = f"{shown_ids},+{len(beatmap_ids) - 5}"
    log_fields = request.state.log_fields
    log_fields["beatmap_ids"] = shown_ids
    log_fields["offset"] = payload.offset
    filters = payload.filters.model_dump_json(exclude_defaults=True)
    if filters != "{}":
        log_fields["filters"] = filters
    inferred_metadata = {}
    mode = payload.mode
    if mode is None:
        mode = await run_in_threadpool(_runtime.source_mode, beatmap_ids[0])
        if mode is None:
            try:
                metadata = await get_osu().metadata(beatmap_ids[0])
                if not metadata_complete(metadata):
                    raise BeatmapUnavailableError(
                        f"beatmap {beatmap_ids[0]} is unavailable"
                    )
                mode = metadata_mode(metadata)
                inferred_metadata[beatmap_ids[0]] = metadata
            except BeatmapUnavailableError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
    log_fields["mode"] = mode
    runtime = get_runtime(mode)
    try:
        _runtime.validate_sources(mode, beatmap_ids)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    unindexed = await run_in_threadpool(runtime.unindexed, beatmap_ids)
    if len(unindexed) > MAX_UNINDEXED_SOURCES:
        raise HTTPException(
            status_code=422,
            detail=f"at most {MAX_UNINDEXED_SOURCES} unindexed beatmaps per request",
        )

    async def load_source(
        beatmap_id: int,
    ) -> tuple[int, np.ndarray, dict[str, Any], Literal["hit", "miss"]]:
        memory = runtime.memory_embedding(beatmap_id)
        cache_status: Literal["hit", "miss"] = "hit"
        if memory is None:
            memory = await run_in_threadpool(runtime.cached_embedding, beatmap_id)
        if memory is None:
            if await run_in_threadpool(runtime.cache.is_unavailable, beatmap_id):
                raise HTTPException(
                    status_code=404, detail=f"beatmap {beatmap_id} is unavailable"
                )
            try:
                metadata = inferred_metadata.get(
                    beatmap_id
                ) or await get_osu().metadata(beatmap_id)
                if not metadata_complete(metadata):
                    raise BeatmapUnavailableError(
                        f"beatmap {beatmap_id} is unavailable"
                    )
                runtime.validate_source(beatmap_id, metadata)
                content = await run_in_threadpool(
                    get_mirrors().download,
                    beatmap_id,
                    metadata["beatmapset_id"],
                    metadata["checksum"],
                    MIRROR_PATIENCE_SECONDS,
                )
                embedding = await run_in_threadpool(
                    runtime.infer_and_store,
                    beatmap_id,
                    content,
                    metadata,
                )
            except MirrorsUnavailableError:
                get_osu().forget_metadata(beatmap_id)
                raise
            except BeatmapUnavailableError as exc:
                await run_in_threadpool(
                    runtime.cache.mark_unavailable, beatmap_id, str(exc)
                )
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            memory = embedding, metadata
            cache_status = "miss"
        embedding, metadata = memory
        try:
            runtime.validate_source(beatmap_id, metadata)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return beatmap_id, embedding, metadata, cache_status

    sources = await asyncio.gather(
        *(load_source(beatmap_id) for beatmap_id in beatmap_ids)
    )
    results = await run_in_threadpool(
        runtime.search,
        beatmap_ids,
        [source[1] for source in sources],
        [source[2] for source in sources],
        payload.top_k,
        payload.filters,
        payload.distinct,
        payload.offset,
    )
    log_fields["results"] = len(results)
    log_fields["misses"] = sum(source[3] == "miss" for source in sources)
    source_summaries = runtime.recommended_summaries(
        [(beatmap_id, metadata) for beatmap_id, _, metadata, _ in sources],
        payload.filters.mods,
    )
    return {
        "sources": [
            {"beatmap_id": beatmap_id, "cache": cache_status, "metadata": summary}
            for (beatmap_id, _, _, cache_status), summary in zip(
                sources, source_summaries
            )
        ],
        "count": len(results),
        "results": results,
    }


@app.get("/api/players/{username}", response_model=PlayerProfile)
async def player_profile(
    username: Annotated[str, Path(pattern=r"^[\w \[\]-]{2,15}$")],
) -> dict[str, Any]:
    try:
        user = await get_osu().player(username)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404:
            raise HTTPException(
                status_code=404, detail=f"user {username} not found"
            ) from exc
        raise
    return {**user, "mode": MODE_BY_LABEL[user["playmode"]]}


@app.get("/api/users/{user_id}/top", response_model=PlaysResponse)
async def top_plays(
    user_id: Annotated[int, Path(gt=0)],
    mode: ModeName = "std",
    limit: Annotated[int, Query(ge=1, le=MAX_PLAYS)] = MAX_PLAYS,
) -> dict[str, Any]:
    try:
        plays = await get_osu().top_plays(user_id, MODES[mode].label, limit)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404:
            raise HTTPException(
                status_code=404, detail=f"user {user_id} not found"
            ) from exc
        raise
    return {"plays": plays}


@app.get("/api/users/{user_id}/favourites", response_model=FavouritesResponse)
async def user_favourites(
    user_id: Annotated[int, Path(gt=0)],
    mode: ModeName = "std",
    limit: Annotated[int, Query(ge=1, le=MAX_PLAYS)] = MAX_PLAYS,
) -> dict[str, Any]:
    try:
        beatmapsets = await get_osu().favourites(user_id, MODES[mode].label, limit)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404:
            raise HTTPException(
                status_code=404, detail=f"user {user_id} not found"
            ) from exc
        raise
    return {"beatmapsets": beatmapsets}


@app.post("/api/beatmaps/groups", response_model=GroupResponse)
def group_beatmaps(payload: GroupRequest) -> dict[str, Any]:
    return play_groups(
        payload.mode, [(play.beatmap_id, play.mods) for play in payload.plays]
    )


def play_groups(mode: str, plays: list[tuple[int, list[str]]]) -> dict[str, Any]:
    runtime = get_runtime(mode)
    found: dict[int, tuple[np.ndarray, dict[str, Any]]] = {}
    missing: list[int] = []
    for beatmap_id in dict.fromkeys(beatmap_id for beatmap_id, _ in plays):
        memory = runtime.memory_embedding(beatmap_id) or runtime.cached_embedding(
            beatmap_id
        )
        if memory is None:
            missing.append(beatmap_id)
        else:
            found[beatmap_id] = memory
    groups = group_plays(
        [(beatmap_id, mods) for beatmap_id, mods in plays if beatmap_id in found],
        {beatmap_id: embedding for beatmap_id, (embedding, _) in found.items()},
        runtime.labels,
    )
    ss_pp = [
        runtime.difficulty("pp", beatmap_id, mod_combo(mods))
        for beatmap_id, mods in plays
    ]
    return {
        "groups": [
            {"label": label, "mods": mods, "beatmap_ids": ids}
            for label, mods, ids in groups
        ],
        "sources": [
            public_summary(beatmap_id, metadata)
            for beatmap_id, (_, metadata) in found.items()
        ],
        "missing": missing,
        "ss_pp": [pp for pp in ss_pp if pp is not None],
    }


def get_runtime(mode: str = "std") -> Runtime:
    if _runtime is None:
        raise RuntimeError("runtime is not initialized")
    try:
        return _runtime.get(mode)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def get_osu() -> OsuClient:
    if _osu is None:
        raise RuntimeError("osu client is not initialized")
    return _osu


def get_mirrors() -> MirrorPool:
    if _mirrors is None:
        raise RuntimeError("mirrors are not initialized")
    return _mirrors


def request_client_ip(scope: dict[str, Any], raw_headers: Any) -> str:
    headers = (
        raw_headers
        if isinstance(raw_headers, dict)
        else {key.lower(): value for key, value in raw_headers}
    )
    for name in (b"cf-connecting-ip", b"x-forwarded-for"):
        value = headers.get(name)
        if value:
            return value.decode(errors="replace").split(",", 1)[0].strip()
    client = scope.get("client")
    return client[0] if client else "unknown"


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, proxy_headers=True, access_log=False)
