import numpy as np

from core.artifacts import Labels, unit_rows
from server.mods import SPEED_MODS, mod_combo, normalize_mods, shared_mods

MAX_GROUPS = 6
PLAYS_PER_GROUP = 12
MIN_GROUP_SIZE = 3
ITERATIONS = 30


def cluster(vectors: np.ndarray) -> list[list[int]]:
    count = min(MAX_GROUPS, max(1, len(vectors) // PLAYS_PER_GROUP))
    centroids = vectors[[int(np.argmax(vectors @ vectors.mean(axis=0)))]]
    while len(centroids) < count:
        farthest = int(np.argmin((vectors @ centroids.T).max(axis=1)))
        centroids = np.vstack([centroids, vectors[farthest]])
    previous = None
    for _ in range(ITERATIONS):
        assigned = np.argmax(vectors @ centroids.T, axis=1)
        sizes = np.bincount(assigned, minlength=len(centroids))
        if len(centroids) > 1 and sizes.min() < MIN_GROUP_SIZE:
            centroids = np.delete(centroids, int(sizes.argmin()), axis=0)
            continue
        if np.array_equal(assigned, previous):
            break
        previous = assigned
        centroids = unit_rows(
            np.stack(
                [vectors[assigned == k].mean(axis=0) for k in range(len(centroids))]
            )
        )
    assigned = np.argmax(vectors @ centroids.T, axis=1)
    return [np.flatnonzero(assigned == k).tolist() for k in range(len(centroids))]


def group_plays(
    plays: list[tuple[int, list[str]]],
    embeddings: dict[int, np.ndarray],
    labels: Labels | None,
) -> list[tuple[str, str, list[int]]]:
    by_speed: dict[frozenset[str], dict[int, frozenset[str]]] = {}
    for beatmap_id, mods in plays:
        mods = normalize_mods(mods)
        by_speed.setdefault(mods & SPEED_MODS, {}).setdefault(beatmap_id, mods)
    groups: dict[tuple[str, str], list[int]] = {}
    for played in by_speed.values():
        ids = list(played)
        vectors = np.stack([embeddings[beatmap_id] for beatmap_id in ids])
        for members in cluster(vectors):
            if not members:
                continue
            shared = shared_mods([played[ids[m]] for m in members])
            mods = mod_combo(shared)
            label = mods
            if labels is not None:
                label = f"{mods} {labels.name(vectors[members])}"
            groups.setdefault((label, mods), []).extend(ids[m] for m in members)
    return sorted(
        ((label, mods, ids) for (label, mods), ids in groups.items()),
        key=lambda group: len(group[2]),
        reverse=True,
    )
