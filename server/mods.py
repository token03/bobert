from collections import Counter
from collections.abc import Iterable
from typing import Literal

import numpy as np

from core.difficulties import MOD_BITS, MOD_COMBOS

ModCombo = Literal[tuple(MOD_COMBOS)]
COMMON_COMBOS = tuple(
    name
    for name, bits in MOD_COMBOS.items()
    if not bits & (MOD_BITS["ez"] | MOD_BITS["ht"] | MOD_BITS["fl"])
)
MOD_ORDER = tuple(mod.upper() for mod in MOD_BITS)
ALIASES = {"NC": "DT", "DC": "HT"}
SPEED_MODS = frozenset({"DT", "HT"})

type Window = tuple[float, float, float]
PREEMPT: Window = (1800, 1200, 450)
RATE_ADJUSTED_WINDOWS: dict[tuple[str, str], Window] = {
    ("std", "ar"): PREEMPT,
    ("catch", "ar"): PREEMPT,
    ("std", "accuracy"): (80, 50, 20),
    ("taiko", "accuracy"): (50, 35, 20),
}
MANIA_PERFECT_WINDOW: Window = (22.4, 19.4, 13.9)


def normalize_mods(mods: Iterable[str]) -> frozenset[str]:
    return frozenset(ALIASES.get(mod, mod) for mod in mods)


def mods_name(mods: Iterable[str]) -> str:
    mods = set(mods)
    return "".join(mod for mod in MOD_ORDER if mod in mods)


def mod_combo(mods: Iterable[str]) -> str:
    return mods_name(normalize_mods(mods)).lower() or "nm"


def shared_mods(plays: list[frozenset[str]]) -> frozenset[str]:
    counts = Counter(mod for mods in plays for mod in mods)
    return frozenset(mod for mod, count in counts.items() if 2 * count >= len(plays))


def _shrink_window(difficulty: np.ndarray, factor: float, window: Window) -> np.ndarray:
    easiest, middle, hardest = window
    slope = np.where(difficulty > 5, middle - hardest, easiest - middle)
    duration = (middle - (difficulty - 5) / 5 * slope) / factor
    slope = np.where(duration < middle, middle - hardest, easiest - middle)
    return np.round(5 + 5 * (middle - duration) / slope, 2)


def modded_stat(stat: str, values: np.ndarray, mode: str, mods: str) -> np.ndarray:
    if mods == "nm":
        return values
    rate = 1.5 if "dt" in mods else 0.75 if "ht" in mods else 1.0
    if stat == "bpm":
        return values * rate
    if stat == "total_length":
        return values / rate
    if stat == "cs" and mode == "mania":
        return values
    if stat == "accuracy" and mode == "mania":
        factor = 1 / 1.4 if "ez" in mods else 1.4 if "hr" in mods else 1.0
        return _shrink_window(values, factor, MANIA_PERFECT_WINDOW)
    harder = 1.3 if stat == "cs" else 1.4
    ratio = 0.5 if "ez" in mods else harder if "hr" in mods else 1.0
    adjusted = np.minimum(values * ratio, 10)
    if window := RATE_ADJUSTED_WINDOWS.get((mode, stat)):
        adjusted = _shrink_window(adjusted, rate, window)
    return np.round(adjusted, 2)
