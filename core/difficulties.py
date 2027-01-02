import hashlib
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
from parsecore_native import Beatmap
from safetensors import safe_open
from safetensors.numpy import save_file

from core.artifacts import replace_atomically
from core.mods import MOD_COMBOS

STEPS_PER_UNIT = {"stars": 100, "pp": 1}
IDS_KEY = "beatmap_ids"
UNKNOWN = np.iinfo(np.uint16).max
COLUMNS = tuple(f"{stat}_{mods}" for stat in STEPS_PER_UNIT for mods in MOD_COMBOS)


def quantize(stat: str, value: float) -> int:
    return min(round(value * STEPS_PER_UNIT[stat]), UNKNOWN - 1)


def calculate_difficulties(beatmap: Beatmap) -> np.ndarray:
    difficulties = beatmap.difficulties(list(MOD_COMBOS.values()))
    stars = [quantize("stars", difficulty.stars) for difficulty in difficulties]
    pp = [quantize("pp", difficulty.max_pp) for difficulty in difficulties]
    return np.array(stars + pp, dtype=np.uint16)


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
    def __init__(self, read: Callable[[str], np.ndarray]):
        self._read = read

    @classmethod
    def from_file(cls, path: Path, ids: np.ndarray) -> "Difficulties":
        file = safe_open(path, framework="np")
        sources = file.metadata()
        if sources[IDS_KEY] != _fingerprint(ids):
            raise ValueError(f"{path} does not match the embeddings; rebuild it")
        return cls(lambda name: file.get_slice(sources[name]))

    @classmethod
    def from_rows(cls, rows: np.ndarray) -> "Difficulties":
        return cls(dict(zip(COLUMNS, rows.T, strict=True)).__getitem__)

    def column(self, stat: str, mods: str) -> np.ndarray:
        stored = self._read(f"{stat}_{mods}")[:]
        values = stored / np.float32(STEPS_PER_UNIT[stat])
        values[stored == UNKNOWN] = np.nan
        return values

    def values(self, stat: str, mods: str, rows: list[int]) -> list[float | None]:
        stored = self._read(f"{stat}_{mods}")[:][rows]
        return [
            None if value == UNKNOWN else value / STEPS_PER_UNIT[stat]
            for value in stored.tolist()
        ]

    def value(self, stat: str, mods: str, row: int) -> float | None:
        [stored] = self._read(f"{stat}_{mods}")[row : row + 1]
        return None if stored == UNKNOWN else int(stored) / STEPS_PER_UNIT[stat]
