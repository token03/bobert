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
from typing import Annotated, Any

import httpx
import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exception_handlers import http_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import MutableHeaders

from core.mirrors import BeatmapUnavailableError, MirrorPool, MirrorsBusyError
from core.modes import MODES, ModeName
from server import auth
from server.bot import Bot
from server.mods import ModCombo
from server.osu import OsuClient, OsuUnavailableError
from server.recommender import InvalidRequestError, Recommender, RecommendRequest
from server.runtime import open_cache

DEV_USERNAME = os.getenv("DEV_USERNAME")
SHOWN_IDS = 5

log = logging.getLogger("uvicorn.error")


class BeatmapSummary(BaseModel):
    mode: ModeName
    beatmap_id: int
    beatmapset_id: int | None
    artist: str | None
    title: str | None
    creator: str | None
    user_id: int | None
    version: str | None
    status: str | None
    stars: float | None
    ar: float | None
    cs: float | None
    accuracy: float | None
    drain: float | None
    bpm: float | None
    total_length: float | None
    play_count: int | None
    ranked_date: str | None
    url: str


class ModDifficulty(BaseModel):
    stars: float | None
    pp: float | None


class RecommendedBeatmap(BeatmapSummary):
    difficulties: dict[str, ModDifficulty]


class ScoredBeatmap(RecommendedBeatmap):
    score: float


class DefaultRecommendResponse(BaseModel):
    results: list[RecommendedBeatmap]


class RecommendSource(BaseModel):
    beatmap_id: int
    metadata: RecommendedBeatmap


class RecommendResponse(BaseModel):
    sources: list[RecommendSource]
    results: list[ScoredBeatmap]


class Histogram(BaseModel):
    min: int
    width: int
    counts: list[int]


class Session(BaseModel):
    user_id: int
    username: str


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
        request = Request(scope)
        session = auth.verify(request.cookies.get(auth.SESSION_COOKIE))
        user = f"{session['user_id']}:{session['username']}" if session else "-"
        request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
        request.state.session = session
        request.state.log_fields = {}
        started = time.perf_counter()
        status = 500

        async def send_with_headers(message: dict[str, Any]) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                headers = MutableHeaders(scope=message)
                headers["x-request-id"] = request_id
                if session:
                    headers["x-bobert-user"] = user
            await send(message)

        try:
            await self.app(scope, receive, send_with_headers)
        finally:
            if request.url.path != "/health" or status >= 400:
                fields = {
                    "request_id": request_id,
                    "client_ip": client_ip(request),
                    "user": user,
                    "method": request.method,
                    "path": request.url.path,
                    "status": status,
                    "elapsed_ms": f"{(time.perf_counter() - started) * 1000:.2f}",
                    **request.state.log_fields,
                }
                log.info(" ".join(f"{key}={value}" for key, value in fields.items()))


def client_ip(request: Request) -> str:
    forwarded = request.headers.get("cf-connecting-ip") or request.headers.get(
        "x-forwarded-for"
    )
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


@asynccontextmanager
async def lifespan(app: FastAPI):
    cache = open_cache()
    mirrors = MirrorPool(
        os.environ["MIRROR_CONTACT"],
        os.environ.get("BEATCONNECT_API_TOKEN"),
        osu_backup=True,
    )
    bot = None
    async with httpx.AsyncClient(timeout=20.0) as client:
        osu = OsuClient(client, cache)
        await osu.start()
        recommender = await run_in_threadpool(Recommender, osu, mirrors, cache)
        app.state.osu = osu
        app.state.recommender = recommender
        if username := os.getenv("OSU_IRC_USERNAME"):
            password = os.environ["OSU_IRC_PASSWORD"]
            bot = asyncio.create_task(Bot(username, password, osu, recommender).run())
        yield
        if bot is not None:
            bot.cancel()
    mirrors.close()
    cache.close()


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
@app.exception_handler(MirrorsBusyError)
def upstream_unavailable(
    _: Request, exc: OsuUnavailableError | MirrorsBusyError
) -> JSONResponse:
    return JSONResponse(
        {"detail": str(exc)},
        status_code=503,
        headers={"Retry-After": str(math.ceil(exc.retry_after))},
    )


@app.exception_handler(BeatmapUnavailableError)
def beatmap_unavailable(_: Request, exc: BeatmapUnavailableError) -> JSONResponse:
    return JSONResponse(
        {"detail": str(exc), "beatmap_id": exc.beatmap_id}, status_code=404
    )


@app.exception_handler(RequestValidationError)
def outdated_request(request: Request, exc: RequestValidationError) -> JSONResponse:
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


@app.exception_handler(InvalidRequestError)
def invalid_request(request: Request, exc: InvalidRequestError) -> JSONResponse:
    request.state.log_fields["error"] = json.dumps(str(exc))
    return JSONResponse({"detail": str(exc)}, status_code=422)


@app.exception_handler(HTTPException)
async def http_error(request: Request, exc: HTTPException) -> Response:
    request.state.log_fields["error"] = json.dumps(exc.detail)
    return await http_exception_handler(request, exc)


async def get_osu(request: Request) -> OsuClient:
    return request.app.state.osu


async def get_recommender(request: Request) -> Recommender:
    return request.app.state.recommender


async def require_session(request: Request, response: Response) -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    if request.state.session is None:
        raise HTTPException(status_code=401, detail="not logged in")
    return request.state.session


Osu = Annotated[OsuClient, Depends(get_osu)]
Recommendations = Annotated[Recommender, Depends(get_recommender)]
LoggedIn = Annotated[dict[str, Any], Depends(require_session)]


@app.get("/health")
def health() -> dict[str, bool]:
    return {"ok": True}


@app.get("/api/auth/login")
async def login(
    osu: Osu, next: Annotated[str, Query(pattern=r"^/([^/\\].*)?$")] = "/"
) -> RedirectResponse:
    if DEV_USERNAME:
        return start_session(await osu.player(DEV_USERNAME), next)
    state = secrets.token_urlsafe(16)
    response = RedirectResponse(osu.authorize_url(state), status_code=302)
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
async def login_callback(
    request: Request, osu: Osu, code: str, state: str
) -> RedirectResponse:
    pending = auth.verify(request.cookies.get(auth.STATE_COOKIE))
    if pending is None or not hmac.compare_digest(pending["state"], state):
        raise HTTPException(status_code=400, detail="login expired; try again")
    response = start_session(await osu.identify(code), pending["next"])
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
        samesite="lax",
    )
    return response


@app.post("/api/auth/logout", status_code=204)
def logout(response: Response) -> None:
    response.delete_cookie(auth.SESSION_COOKIE)
    response.delete_cookie(auth.SESSION_HINT_COOKIE)


@app.get("/api/me", response_model=Session)
def me(session: LoggedIn) -> dict[str, Any]:
    return session


@app.get("/api/me/groups", response_model=GroupResponse)
async def my_groups(
    session: LoggedIn, osu: Osu, recommender: Recommendations, mode: ModeName = "std"
) -> dict[str, Any]:
    plays = await osu.top_plays(session["user_id"], MODES[mode].label)
    return await recommender.groups(
        mode, [(play["beatmap_id"], play["mods"]) for play in plays]
    )


@app.get("/api/search/{mode}")
def search_catalog(
    request: Request, recommender: Recommendations, mode: ModeName
) -> Response:
    path = recommender.runtime(mode).artifacts.search
    response = StaticFiles().file_response(path, path.stat(), request.scope)
    response.headers["Cache-Control"] = "no-cache"
    if response.status_code == 200:
        response.headers["Content-Type"] = "application/octet-stream"
        response.headers["Content-Encoding"] = "br"
    return response


@app.get("/api/histograms/{mode}", response_model=dict[str, Histogram])
def catalog_histograms(
    response: Response,
    recommender: Recommendations,
    mode: ModeName,
    mods: ModCombo = "nm",
) -> dict[str, Any]:
    response.headers["Cache-Control"] = (
        "public, max-age=604800, stale-while-revalidate=31536000"
    )
    return recommender.runtime(mode).histograms(mods)


@app.get("/api/recommend", response_model=DefaultRecommendResponse)
def default_recommend(
    response: Response,
    recommender: Recommendations,
    seed: int | None = None,
    mode: ModeName = "std",
    mods: ModCombo | None = None,
) -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    return {"results": recommender.runtime(mode).default_maps(seed, mods)}


@app.post("/api/recommend", response_model=RecommendResponse)
async def recommend(
    request: Request, recommender: Recommendations, payload: RecommendRequest
) -> dict[str, Any]:
    log_fields = request.state.log_fields
    shown = [str(beatmap_id) for beatmap_id in payload.beatmap_ids[:SHOWN_IDS]]
    if (hidden := len(payload.beatmap_ids) - SHOWN_IDS) > 0:
        shown.append(f"+{hidden}")
    log_fields["beatmap_ids"] = ",".join(shown)
    log_fields["offset"] = payload.offset
    filters = payload.filters.model_dump_json(exclude_defaults=True)
    if filters != "{}":
        log_fields["filters"] = filters
    response = await recommender.recommend(payload)
    log_fields["mode"] = response["mode"]
    log_fields["results"] = len(response["results"])
    log_fields["misses"] = response["misses"]
    return response


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, proxy_headers=True, access_log=False)
