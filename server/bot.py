from __future__ import annotations

import asyncio
import logging
import math
import os
import random
import re
import statistics
import time
from collections import deque
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

import httpx
from dotenv import load_dotenv

from server.mods import MOD_ORDER, mods_name, normalize_mods

IRC_HOST = "irc.ppy.sh"
IRC_PORT = 6667
WEB_URL = "https://bobert-web.pages.dev"
PAGE_SIZE = 5
POOL_SIZE = 80
MAX_TOP_K = 1000
SAMPLE_DECAY = 15.0
MESSAGE_BYTES = 450
SEND_LIMIT = 8
SEND_PERIOD = 6.0
QUEUE_SIZE = 32
READ_TIMEOUT = 300.0
MIN_BACKOFF = 5.0
MAX_BACKOFF = 300.0
HELP = (
    "/np: similar maps | !r [mods] [filters]: from top plays (default ranked) | "
    "!fav [filters]: from favourites | filters: sr=6-7, bpm>=180, ar=9-10, cs=4, "
    "od, hp, len<3:00, year>=2022, ranked/loved/unranked/all. "
    f"[{WEB_URL}/ bobert]"
)
DIFFICULTY_MODS = frozenset(MOD_ORDER) - {"HD"}
BEATMAP_LINK = re.compile(
    r"osu\.ppy\.sh/(?:b|beatmaps)/(\d+)|osu\.ppy\.sh/beatmapsets/\d+#\w+/(\d+)"
)
STATUS_VALUES = frozenset(
    {
        "ranked",
        "approved",
        "qualified",
        "loved",
        "unranked",
        "graveyard",
        "wip",
        "pending",
        "all",
    }
)
FIELD_ALIASES = {
    "sr": "sr",
    "star": "sr",
    "stars": "sr",
    "bpm": "bpm",
    "ar": "ar",
    "cs": "cs",
    "od": "accuracy",
    "acc": "accuracy",
    "accuracy": "accuracy",
    "hp": "drain",
    "drain": "drain",
    "len": "length",
    "length": "length",
    "time": "length",
    "dur": "length",
    "duration": "length",
    "year": "date",
    "date": "date",
}
FIELD_PATTERN = "|".join(sorted(FIELD_ALIASES, key=len, reverse=True))
UNIT_FIELDS = {"*": "sr", "star": "sr", "stars": "sr", "bpm": "bpm"}
PRESETS = {"short": "len<=120", "long": "len>=240"}
INCOMPATIBLE_MODS = (frozenset({"EZ", "HR"}), frozenset({"DT", "HT"}))
SHORTHAND = re.compile(r"^(>=|<=|>|<)?(\d[\d.~-]*?)(\+?)(\*|stars?|bpm)(\+?)$")
FILTER_EXPR = re.compile(r"^([a-z]+)(>=|<=|>|<|=|:|(?=[\d.~]))(.+)$")
NUMBER = re.compile(r"\d*\.?\d+")
CLOCK = re.compile(r"(?:(?:(\d+):)?(\d+):)?(\d+)")
UNITS = re.compile(r"(?=.)(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?")
YEAR_MONTH = re.compile(r"(\d{4})(?:-(0[1-9]|1[0-2]))?")
NUMBER_RANGE = re.compile(r"\.\.|~|(?<=.)-")
DATE_RANGE = re.compile(r"\.\.|~|-(?=\d{4}|$)")
RECOMMEND_COMMANDS = frozenset({"!r", "!recommend"})
FAVOURITE_COMMANDS = frozenset({"!fav", "!favourite", "!favorite", "!favourites", "!favorites"})
SIMILAR_COMMANDS = frozenset({"!sim", "!similar"})

log = logging.getLogger("bobert.bot")


class AuthenticationError(RuntimeError):
    pass


class ParseError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class ParsedQuery:
    mods: frozenset[str]
    filters: dict[str, Any]


class SendWindow:
    def __init__(self, limit: int, period: float):
        self.limit = limit
        self.period = period
        self.sent: deque[float] = deque()

    async def acquire(self) -> None:
        while len(self.sent) >= self.limit:
            wait = self.sent[0] + self.period - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
            self.sent.popleft()
        self.sent.append(time.monotonic())


def beatmap_id(text: str) -> int | None:
    match = BEATMAP_LINK.search(text)
    if match is None:
        return None
    return int(match.group(1) or match.group(2))


def parse_mods(text: str) -> frozenset[str] | None:
    text = text.upper().replace("+", "")
    if text in ("", "NM", "NOMOD"):
        return frozenset()
    mods = normalize_mods(text[start : start + 2] for start in range(0, len(text), 2))
    if len(text) % 2 or not mods <= set(MOD_ORDER):
        return None
    return mods


def _number(raw: str) -> tuple[float, float]:
    if not NUMBER.fullmatch(raw) or not math.isfinite(value := float(raw)):
        raise ValueError(raw)
    return value, value


def _seconds(raw: str) -> tuple[int, int]:
    match = CLOCK.fullmatch(raw) or UNITS.fullmatch(raw)
    if not match:
        raise ValueError(raw)
    hours, minutes, seconds = (int(part or 0) for part in match.groups())
    total = hours * 3600 + minutes * 60 + seconds
    return total, total


def _months(raw: str) -> tuple[int, int]:
    match = YEAR_MONTH.fullmatch(raw)
    if not match:
        raise ValueError(raw)
    start = int(match[1]) * 12 + int(match[2] or 1) - 1
    return start, start if match[2] else start + 11


def _month_name(value: int) -> str:
    year, month = divmod(int(value), 12)
    if not 1 <= year <= 9999:
        raise ParseError("Year out of range.")
    return f"{year:04d}-{month + 1:02d}"


FIELDS = {
    "sr": (_number, 0.25, 0, NUMBER_RANGE),
    "bpm": (_number, 5.0, 0, NUMBER_RANGE),
    "ar": (_number, 0.05, 0, NUMBER_RANGE),
    "cs": (_number, 0.05, 0, NUMBER_RANGE),
    "accuracy": (_number, 0.05, 0, NUMBER_RANGE),
    "drain": (_number, 0.05, 0, NUMBER_RANGE),
    "length": (_seconds, 15, 0, NUMBER_RANGE),
    "date": (_months, 0, 1, DATE_RANGE),
}


def _bounds(field: str, op: str, raw: str) -> tuple[float | None, float | None]:
    parse, tolerance, step, separator = FIELDS[field]
    if op in (">", ">="):
        lo, hi = parse(raw)
        return (hi + step if op == ">" else lo), None
    if op in ("<", "<="):
        lo, hi = parse(raw)
        return None, (lo - step if op == "<" else hi)
    if raw.endswith("+"):
        return parse(raw[:-1])[0], None
    first, *rest = separator.split(raw, maxsplit=1)
    if rest:
        if not first and not rest[0]:
            raise ValueError(raw)
        lo = parse(first)[0] if first else None
        return lo, (parse(rest[0])[1] if rest[0] else None)
    lo, hi = parse(raw)
    return max(0, round(lo - tolerance, 4)), round(hi + tolerance, 4)


def _tokenize_query(text: str) -> list[str]:
    text = re.sub(r"[,;]+", " ", text)
    text = re.sub(r"\bstatus\b\s*[=:]?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(?:under|below)\s+", "<", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(?:over|above)\s+", ">", text, flags=re.IGNORECASE)
    text = re.sub(
        rf"\b({FIELD_PATTERN})\s*(>=|<=|>|<|=|:)?\s*(?=[\d.~<>])",
        r"\1\2",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"(^|\s)(>=|<=|>|<)\s+", r"\1\2", text)
    text = re.sub(
        r"(?<=\d)\s+(?=(?:\*|stars?|bpm)\+?(?:\s|$))", "", text, flags=re.IGNORECASE
    )
    text = re.sub(r"(?<=[0-9sm*])\s*(-|\.\.|~)\s*(?=[0-9])", r"\1", text)
    return text.split()


def parse_query(
    text: str, *, allow_mods: bool = True, default_status: str | None = None
) -> ParsedQuery:
    mods: set[str] = set()
    filters: dict[str, Any] = {}
    statuses: set[str] = set()
    for raw in _tokenize_query(text):
        tok = PRESETS.get(raw.lower(), raw.lower())
        if tok in STATUS_VALUES:
            statuses.add(tok)
            continue
        if match := SHORTHAND.match(tok):
            op, value, plus, unit, trailing = match.groups()
            tok = f"{UNIT_FIELDS[unit]}{op or '='}{value}{plus}{trailing}"
        if (match := FILTER_EXPR.match(tok)) and (field := FIELD_ALIASES.get(match[1])):
            try:
                lo, hi = _bounds(field, match[2], match[3])
            except ValueError:
                raise ParseError(f"Invalid {field} value in '{raw[:32]}'.") from None
            if lo is not None:
                filters[f"min_{field}"] = max(lo, filters.get(f"min_{field}", lo))
            if hi is not None:
                filters[f"max_{field}"] = min(hi, filters.get(f"max_{field}", hi))
            continue
        if allow_mods and (parsed_mods := parse_mods(raw)) is not None:
            mods |= parsed_mods
            continue
        raise ParseError(
            f"Unknown filter '{raw[:32]}'. Try: sr=6-7 bpm>=180 ar=9-10 cs=4 len<3:00 ranked"
        )
    if len(statuses) > 1:
        raise ParseError(f"Pick one status: {', '.join(sorted(statuses))}.")
    if any(pair <= mods for pair in INCOMPATIBLE_MODS):
        raise ParseError(f"Can't combine {mods_name(mods)}.")
    for field in FIELDS:
        lo, hi = filters.get(f"min_{field}"), filters.get(f"max_{field}")
        if lo is not None and hi is not None and lo > hi:
            raise ParseError(f"Empty {field} range.")
    for key in ("min_date", "max_date"):
        if key in filters:
            filters[key] = _month_name(filters[key])
    status = statuses.pop() if statuses else default_status
    if status not in (None, "all"):
        filters["status"] = status
    return ParsedQuery(frozenset(mods), filters)


def weighted_sample[T](items: list[T], k: int, decay: float = SAMPLE_DECAY) -> list[T]:
    if len(items) <= k:
        return list(items)
    scored = [
        (random.random() ** math.exp(rank / decay), item)
        for rank, item in enumerate(items)
    ]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored[:k]]


def plays_with(mods: frozenset[str], play_mods: list[str]) -> bool:
    played = normalize_mods(play_mods)
    if mods:
        return mods <= played
    return not played & DIFFICULTY_MODS


def fit_line(
    results: list[dict[str, Any]], prefix: str = "", suffix: str = ""
) -> str:
    for end_suffix in (suffix, "") if suffix else ("",):
        for count in range(len(results), 0, -1):
            subset = results[:count]
            for width in range(80, 7, -4):
                line = (
                    prefix
                    + " | ".join(link(result, width) for result in subset)
                    + end_suffix
                )
                if len(line.encode()) <= MESSAGE_BYTES:
                    return line
    raise ValueError("recommendations do not fit in one message")


def link(result: dict[str, Any], width: int) -> str:
    name = f"{result['title']} [{result['version']}]"
    if len(name) > width:
        name = name[: width - 1] + "…"
    return (
        f"[https://osu.ppy.sh/b/{result['beatmap_id']} {name}] {result['stars']:.2f}*"
    )


class Bot:
    def __init__(self, username: str, password: str, api: httpx.AsyncClient):
        self.username = username
        self.nick = username.replace(" ", "_")
        self.password = password
        self.api = api
        self.outbox: asyncio.Queue[tuple[str, str]] = asyncio.Queue(QUEUE_SIZE)
        self.window = SendWindow(SEND_LIMIT, SEND_PERIOD)
        self.busy: set[str] = set()
        self.tasks: set[asyncio.Task[None]] = set()
        self.backoff = MIN_BACKOFF

    async def run(self) -> None:
        while True:
            try:
                await self.connect()
            except (OSError, TimeoutError) as exc:
                log.warning("disconnected: %r", exc)
            log.info("reconnecting in %.0fs", self.backoff)
            await asyncio.sleep(self.backoff)
            self.backoff = min(self.backoff * 2, MAX_BACKOFF)

    async def connect(self) -> None:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(IRC_HOST, IRC_PORT), 30
        )
        sender = asyncio.create_task(self.send_loop(writer))
        try:
            self.write(writer, f"PASS {self.password}")
            self.write(writer, f"NICK {self.nick}")
            self.write(writer, f"USER {self.nick} 0 * :{self.nick}")
            await writer.drain()
            while line := await asyncio.wait_for(reader.readline(), READ_TIMEOUT):
                await self.handle(writer, line.decode(errors="replace").rstrip("\r\n"))
        finally:
            sender.cancel()
            writer.close()

    def write(self, writer: asyncio.StreamWriter, line: str) -> None:
        writer.write(line.replace("\r", " ").replace("\n", " ").encode() + b"\r\n")

    async def send_loop(self, writer: asyncio.StreamWriter) -> None:
        while True:
            target, text = await self.outbox.get()
            await self.window.acquire()
            self.write(writer, f"PRIVMSG {target} :{text}")
            await writer.drain()
            log.info("-> %s: %s", target, text)

    async def handle(self, writer: asyncio.StreamWriter, line: str) -> None:
        prefix, _, rest = (
            line.partition(" ") if line.startswith(":") else ("", "", line)
        )
        command, _, params = rest.partition(" ")
        if command == "PING":
            self.write(writer, f"PONG {params}")
            await writer.drain()
        elif command == "001":
            log.info("logged in as %s", self.nick)
            self.backoff = MIN_BACKOFF
        elif command == "464" or "required to authenticate" in params:
            raise AuthenticationError(
                "Bancho rejected the IRC password, get it from "
                "https://osu.ppy.sh/home/account/edit#legacy-api"
            )
        elif command == "PRIVMSG":
            target, _, text = params.partition(" :")
            sender = prefix[1:].partition("!")[0]
            if target.lower() == self.nick.lower() and sender.lower() not in (
                self.nick.lower(),
                "banchobot",
            ):
                self.dispatch(sender, text)

    def dispatch(self, sender: str, text: str) -> None:
        if sender in self.busy:
            return
        self.busy.add(sender)
        task = asyncio.create_task(self.respond(sender, text))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def respond(self, sender: str, text: str) -> None:
        try:
            reply = await self.reply(sender, text)
            if reply is not None:
                self.queue(sender, reply)
        except Exception:
            log.exception("failed to answer %s: %s", sender, text)
            self.queue(sender, "Something went wrong, try again later.")
        finally:
            self.busy.discard(sender)

    def queue(self, sender: str, text: str) -> None:
        try:
            self.outbox.put_nowait((sender, text))
        except asyncio.QueueFull:
            log.warning("outbox full, dropped reply to %s", sender)

    async def reply(self, sender: str, text: str) -> str | None:
        words = text.split(maxsplit=1)
        command = words[0].lower() if words else ""
        rest = words[1] if len(words) > 1 else ""
        found = beatmap_id(text) if command == "\x01action" else None
        if found is None and not command.startswith("!"):
            return None
        log.info("<- %s: %s", sender, text)
        if found is not None:
            return await self.similar(found)
        try:
            if command in RECOMMEND_COMMANDS:
                query = parse_query(rest, allow_mods=True, default_status="ranked")
                return await self.recommend(sender, query)
            if command in FAVOURITE_COMMANDS:
                query = parse_query(rest, allow_mods=False, default_status=None)
                return await self.favourites(sender, query)
            if command in SIMILAR_COMMANDS:
                parts = rest.split(maxsplit=1)
                target = parts[0] if parts else ""
                bid = int(target) if target.isdigit() else beatmap_id(target)
                if bid is None:
                    return "Usage: !sim <beatmap_id or url> [filters]"
                query = parse_query(
                    parts[1] if len(parts) > 1 else "",
                    allow_mods=False,
                    default_status=None,
                )
                return await self.similar(bid, query.filters)
        except ParseError as exc:
            return str(exc)
        return HELP

    async def similar(
        self, target_id: int, filters: dict[str, Any] | None = None
    ) -> str:
        payload: dict[str, Any] = {
            "beatmap_ids": [target_id],
            "top_k": PAGE_SIZE,
            "distinct": True,
        }
        if filters:
            payload["filters"] = filters
        response = await self.api.post("/api/recommend", json=payload)
        if response.status_code in (404, 422):
            return f"Can't recommend from that map: {response.json()['detail']}"
        response.raise_for_status()
        results = response.json()["results"]
        if not results:
            return "No similar maps found matching those filters."
        suffix = f" | [{WEB_URL}/recommendations?beatmap={target_id} more]"
        return fit_line(results, suffix=suffix)

    async def recommend(self, sender: str, query: ParsedQuery) -> str:
        player = await self.player(sender)
        if player is None:
            return "Couldn't find your osu! profile."
        top = await self.top_plays(player)
        plays = [play for play in top if plays_with(query.mods, play["mods"])]
        if not plays:
            return f"No top plays with {mods_name(query.mods) or 'no mods'}."
        return await self._recommend_from_plays(
            player["mode"],
            [
                {"beatmap_id": play["beatmap_id"], "mods": play["mods"]}
                for play in plays
            ],
            excluded_maps={play["beatmap_id"] for play in top},
            filters=query.filters,
            prefix=f"+{mods_name(query.mods)}: " if query.mods else "",
            empty_index="Those top plays aren't in the recommendation index yet.",
            empty_results="No new maps found matching those filters.",
        )

    async def favourites(self, sender: str, query: ParsedQuery) -> str:
        player = await self.player(sender)
        if player is None:
            return "Couldn't find your osu! profile."
        top, fav_sets = await asyncio.gather(
            self.top_plays(player), self.user_favourites(player)
        )
        if not fav_sets:
            return "No favourite maps found for your mode."
        top_stars = [play["stars"] for play in top if play.get("stars") is not None]
        target_sr = statistics.median(top_stars) if top_stars else None
        fav_ids = [pick_favourite_diff(bset["beatmaps"], target_sr) for bset in fav_sets]
        return await self._recommend_from_plays(
            player["mode"],
            [{"beatmap_id": bid, "mods": []} for bid in fav_ids],
            excluded_sets={bset["beatmapset_id"] for bset in fav_sets},
            excluded_maps={play["beatmap_id"] for play in top} | set(fav_ids),
            filters=query.filters,
            prefix="fav: ",
            empty_index="Those favourite maps aren't in the recommendation index yet.",
            empty_results="No new maps found matching those filters.",
        )

    async def _recommend_from_plays(
        self,
        mode: str,
        plays: list[dict[str, Any]],
        *,
        excluded_sets: set[int] | None = None,
        excluded_maps: set[int],
        filters: dict[str, Any],
        prefix: str,
        empty_index: str,
        empty_results: str,
    ) -> str:
        response = await self.api.post(
            "/api/beatmaps/groups",
            json={"mode": mode, "plays": plays},
        )
        response.raise_for_status()
        grouping = response.json()
        groups = grouping["groups"]
        if not groups:
            return empty_index
        group = random.choices(
            groups, weights=[len(group["beatmap_ids"]) for group in groups]
        )[0]
        skip_sets = {source["beatmapset_id"] for source in grouping["sources"]}
        if excluded_sets:
            skip_sets |= excluded_sets
        payload: dict[str, Any] = {
            "mode": mode,
            "beatmap_ids": group["beatmap_ids"],
            "top_k": min(MAX_TOP_K, POOL_SIZE + len(skip_sets)),
            "distinct": True,
        }
        if filters:
            payload["filters"] = filters
        response = await self.api.post("/api/recommend", json=payload)
        response.raise_for_status()
        pool = [
            result
            for result in response.json()["results"]
            if result["beatmapset_id"] not in skip_sets
            and result["beatmap_id"] not in excluded_maps
        ][:POOL_SIZE]
        if not pool:
            return empty_results
        picks = weighted_sample(pool, PAGE_SIZE)
        return fit_line(sorted(picks, key=lambda result: -result["score"]), prefix)

    async def player(self, sender: str) -> dict[str, Any] | None:
        response = await self.api.get(f"/api/players/{quote(sender)}")
        if response.status_code == 404:
            return None
        response.raise_for_status()
        return response.json()

    async def top_plays(self, player: dict[str, Any]) -> list[dict[str, Any]]:
        response = await self.api.get(
            f"/api/users/{player['user_id']}/top", params={"mode": player["mode"]}
        )
        response.raise_for_status()
        return response.json()["plays"]

    async def user_favourites(self, player: dict[str, Any]) -> list[dict[str, Any]]:
        response = await self.api.get(
            f"/api/users/{player['user_id']}/favourites",
            params={"mode": player["mode"]},
        )
        response.raise_for_status()
        return response.json()["beatmapsets"]


def pick_favourite_diff(beatmaps: list[dict[str, Any]], target_sr: float | None) -> int:
    if target_sr is None:
        return int(max(beatmaps, key=lambda b: float(b.get("stars") or 0.0))["beatmap_id"])
    return int(
        min(
            beatmaps,
            key=lambda b: abs(
                (float(b["stars"]) if b.get("stars") is not None else target_sr)
                - target_sr
            ),
        )["beatmap_id"]
    )


async def main_async() -> None:
    load_dotenv()
    username = os.environ["OSU_IRC_USERNAME"]
    password = os.environ["OSU_IRC_PASSWORD"]
    base_url = os.getenv("BOBERT_API_URL", "http://127.0.0.1:8008")
    async with httpx.AsyncClient(base_url=base_url, timeout=120.0) as api:
        await Bot(username, password, api).run()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
