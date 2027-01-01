import hashlib
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

from core.artifacts import replace_atomically

MOD_BITS = {"ez": 2, "hd": 8, "ht": 256, "dt": 64, "hr": 16, "fl": 1024}
CONFLICTS = ({"ez", "hr"}, {"ht", "dt"})
STEPS_PER_UNIT = {"stars": 100, "pp": 1}
IDS_KEY = "beatmap_ids"
UNKNOWN = np.iinfo(np.uint16).max


def _combine_mods() -> dict[str, int]:
    combos: list[tuple[str, ...]] = [()]
    for mod in MOD_BITS:
        combos += [(*combo, mod) for combo in combos]
    return {
        "".join(combo) or "nm": sum(MOD_BITS[mod] for mod in combo)
        for combo in combos
        if not any(conflict <= set(combo) for conflict in CONFLICTS)
    }


MOD_COMBOS = _combine_mods()
COLUMNS = tuple(f"{stat}_{mods}" for stat in STEPS_PER_UNIT for mods in MOD_COMBOS)


def quantize(stat: str, value: float) -> int:
    return min(round(value * STEPS_PER_UNIT[stat]), UNKNOWN - 1)


def _fingerprint(ids: np.ndarray) -> str:
    return hashlib.sha256(ids.astype(np.int64).tobytes()).hexdigest()


def write_difficulties(
    path: Path, ids: np.ndarray, columns: Mapping[str, np.ndarray]
) -> None:
    stored: dict[str, np.ndarray] = {}
    sources = {IDS_KEY: _fingerprint(ids)}
    by_content: dict[bytes, str] = {}
    for name, values in columns.items():
        sources[name] = by_content.setdefault(values.tobytes(), name)
        stored.setdefault(sources[name], values)
    replace_atomically(path, lambda temporary: save_file(stored, temporary, sources))


class Difficulties:
    def __init__(self, path: Path, ids: np.ndarray):
        self._file = safe_open(path, framework="np")
        self._sources = self._file.metadata()
        if self._sources[IDS_KEY] != _fingerprint(ids):
            raise ValueError(f"{path} does not match the embeddings; rebuild it")

    def column(self, stat: str, mods: str) -> np.ndarray:
        stored = self._file.get_tensor(self._sources[f"{stat}_{mods}"])
        values = stored / np.float32(STEPS_PER_UNIT[stat])
        values[stored == UNKNOWN] = np.nan
        return values

    def value(self, stat: str, mods: str, row: int) -> float | None:
        [stored] = self._file.get_slice(self._sources[f"{stat}_{mods}"])[row : row + 1]
        return None if stored == UNKNOWN else int(stored) / STEPS_PER_UNIT[stat]
