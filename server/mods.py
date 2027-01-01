from collections import Counter
from collections.abc import Iterable
from typing import Literal

from core.mods import MOD_BITS, MOD_COMBOS

ModCombo = Literal[tuple(MOD_COMBOS)]
COMMON_COMBOS = tuple(
    name
    for name, bits in MOD_COMBOS.items()
    if not bits & (MOD_BITS["ez"] | MOD_BITS["ht"] | MOD_BITS["fl"])
)
MOD_ORDER = tuple(mod.upper() for mod in MOD_BITS)
ALIASES = {"NC": "DT", "DC": "HT"}
SPEED_MODS = frozenset({"DT", "HT"})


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
