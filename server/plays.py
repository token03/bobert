from typing import Any

import numpy as np

from core.artifacts import Labels, unit_rows
from server.mods import SPEED_MODS, mods_name, normalize_mods, shared_mods

MAX_GROUPS = 6
MIN_GROUP_SIZE = 3
MIN_SILHOUETTE = 0.08

PRIMARY_TAGS = frozenset(
    {
        "jumps",
        "streams",
        "bursts",
        "alt",
        "tech",
        "speed",
        "reading",
        "chordjack",
        "jumpstream",
        "handstream",
        "speedjack",
        "ln",
        "chordstream",
    }
)


def _silhouette(sim: np.ndarray, groups: list[list[int]]) -> float:
    if len(groups) < 2:
        return -1.0
    dist = np.clip(1.0 - sim, 0.0, 2.0)
    scores: list[float] = []
    for g_idx, members in enumerate(groups):
        m = np.asarray(members)
        for i in members:
            a = float(dist[i, m[m != i]].mean()) if len(m) > 1 else 0.0
            b = min(
                float(dist[i, np.asarray(other)].mean())
                for o_idx, other in enumerate(groups)
                if o_idx != g_idx
            )
            denom = max(a, b)
            scores.append((b - a) / denom if denom > 1e-12 else 0.0)
    return float(np.mean(scores))


def _absorb_small(
    vectors: np.ndarray, groups: list[list[int]]
) -> list[list[int]]:
    large = [list(g) for g in groups if len(g) >= MIN_GROUP_SIZE]
    small = [g for g in groups if len(g) < MIN_GROUP_SIZE]
    if not large:
        return [[i for g in groups for i in g]]
    if not small:
        return large
    centroids = unit_rows(np.stack([vectors[g].mean(axis=0) for g in large]))
    for members in small:
        for i in members:
            best = int(np.argmax(centroids @ vectors[i]))
            large[best].append(i)
    return large


def cluster(vectors: np.ndarray) -> list[list[int]]:
    n = len(vectors)
    if n < 2 * MIN_GROUP_SIZE:
        return [list(range(n))]

    max_k = min(MAX_GROUPS, n // MIN_GROUP_SIZE)
    sim = vectors @ vectors.T

    # Deterministic spherical Ward agglomerative linkage
    clusters: list[list[int]] = [[i] for i in range(n)]
    centroids: np.ndarray = vectors.astype(np.float64).copy()
    sizes: np.ndarray = np.ones(n, dtype=np.float64)

    candidates: list[list[list[int]]] = []
    while len(clusters) > 1:
        if 2 <= len(clusters) <= max_k:
            merged = _absorb_small(vectors, clusters)
            if len(merged) >= 2:
                candidates.append(merged)
        k = len(clusters)
        sq = np.sum((centroids[:, None, :] - centroids[None, :, :]) ** 2, axis=-1)
        ward = (sizes[:, None] * sizes[None, :]) / (sizes[:, None] + sizes[None, :]) * sq
        np.fill_diagonal(ward, np.inf)
        flat = int(np.argmin(ward))
        i, j = divmod(flat, k)
        if i > j:
            i, j = j, i
        total = sizes[i] + sizes[j]
        centroids[i] = (sizes[i] * centroids[i] + sizes[j] * centroids[j]) / total
        sizes[i] = total
        clusters[i].extend(clusters[j])
        del clusters[j]
        centroids = np.delete(centroids, j, axis=0)
        sizes = np.delete(sizes, j)

    best_groups = [list(range(n))]
    best_score = MIN_SILHOUETTE
    for groups in candidates:
        score = _silhouette(sim, groups)
        if score > best_score:
            best_score = score
            best_groups = groups
    return best_groups


def _effective_stats(
    member_ids: list[int],
    mods: frozenset[str],
    metadata: dict[int, dict[str, Any]],
) -> tuple[float | None, float | None, float | None, float | None]:
    speed = 1.5 if "DT" in mods else (0.75 if "HT" in mods else 1.0)
    cs_scale = 1.3 if "HR" in mods else (0.5 if "EZ" in mods else 1.0)
    bpms, css, lengths, years = [], [], [], []
    for beatmap_id in member_ids:
        meta = metadata.get(beatmap_id)
        if not meta:
            continue
        if (bpm := meta.get("bpm")) is not None:
            bpms.append(float(bpm) * speed)
        if (cs := meta.get("cs")) is not None:
            css.append(min(10.0, float(cs) * cs_scale))
        if (length := meta.get("total_length")) is not None:
            lengths.append(float(length) / speed)
        date = meta.get("ranked_date") or meta.get("submitted_date")
        if isinstance(date, str) and len(date) >= 4 and date[:4].isdigit():
            years.append(int(date[:4]))
    med = lambda vals: float(np.median(vals)) if vals else None
    return med(bpms), med(css), med(lengths), med(years)


def _mod_adjusted_scores(
    scores: np.ndarray,
    names: list[str],
    eff_bpm: float | None,
    eff_cs: float | None,
) -> np.ndarray:
    adjusted = scores.copy()
    name_to_idx = {name: i for i, name in enumerate(names)}
    if eff_bpm is not None and "speed" in name_to_idx and eff_bpm >= 245.0:
        stream_s = float(adjusted[name_to_idx["streams"]]) if "streams" in name_to_idx else 0.0
        jump_s = float(adjusted[name_to_idx["jumps"]]) if "jumps" in name_to_idx else 0.0
        if stream_s >= 0.55 and stream_s >= jump_s:
            adjusted[name_to_idx["speed"]] += min(0.45, (eff_bpm - 240.0) / 100.0)
    if eff_cs is not None and "precision" in name_to_idx and eff_cs >= 5.2:
        adjusted[name_to_idx["precision"]] += min(0.45, (eff_cs - 5.0) * 0.35)
    return adjusted


def _primary_tag(scores: np.ndarray, names: list[str]) -> tuple[int, str]:
    primaries = [i for i, name in enumerate(names) if name in PRIMARY_TAGS]
    if primaries:
        best_p = max(primaries, key=lambda i: float(scores[i]))
        if float(scores[best_p]) > 0.2:
            return best_p, names[best_p]
    best = int(np.argmax(scores))
    return best, names[best]


def _disambiguate(
    entries: list[dict[str, Any]], names: list[str]
) -> list[str]:
    mean_scores = np.mean([e["scores"] for e in entries], axis=0)
    mean_bpm = np.mean([e["bpm"] for e in entries if e["bpm"] is not None]) if any(e["bpm"] is not None for e in entries) else None
    mean_len = np.mean([e["length"] for e in entries if e["length"] is not None]) if any(e["length"] is not None for e in entries) else None
    mean_yr = np.mean([e["year"] for e in entries if e["year"] is not None]) if any(e["year"] is not None for e in entries) else None

    used: set[str] = set()
    qualifiers: list[str] = []
    for entry in entries:
        diff = entry["scores"] - mean_scores
        primary_idx = entry["primary_idx"]
        ranked = sorted(
            (i for i in range(len(names)) if i != primary_idx),
            key=lambda i: float(diff[i]),
            reverse=True,
        )
        picked = ""
        for idx in ranked:
            candidate = names[idx]
            if candidate in used:
                continue
            if float(diff[idx]) >= 0.08 and float(entry["scores"][idx]) > 0.25:
                picked = candidate
                break
        if not picked:
            meta_opts: list[tuple[float, str]] = []
            if entry["bpm"] is not None and mean_bpm is not None:
                delta = entry["bpm"] - float(mean_bpm)
                if abs(delta) >= 15.0:
                    meta_opts.append((abs(delta) / 20.0, "high bpm" if delta > 0 else "low bpm"))
            if entry["length"] is not None and mean_len is not None:
                delta = entry["length"] - float(mean_len)
                if abs(delta) >= 35.0:
                    meta_opts.append((abs(delta) / 45.0, "long" if delta > 0 else "short"))
            if entry["year"] is not None and mean_yr is not None:
                delta = entry["year"] - float(mean_yr)
                if abs(delta) >= 2.5:
                    meta_opts.append((abs(delta) / 3.0, "modern" if delta > 0 else "old"))
            for _, label in sorted(meta_opts, reverse=True):
                if label not in used:
                    picked = label
                    break
        if picked:
            used.add(picked)
        qualifiers.append(picked)
    return qualifiers


def group_plays(
    plays: list[tuple[int, list[str]]],
    embeddings: dict[int, np.ndarray],
    labels: Labels | None,
    metadata: dict[int, dict[str, Any]] | None = None,
) -> list[tuple[str, list[int]]]:
    metadata = metadata or {}
    by_speed: dict[frozenset[str], dict[int, frozenset[str]]] = {}
    for beatmap_id, mods in plays:
        normalized = normalize_mods(mods)
        by_speed.setdefault(normalized & SPEED_MODS, {}).setdefault(
            beatmap_id, normalized
        )

    entries: list[dict[str, Any]] = []
    for played in by_speed.values():
        ids = list(played)
        vectors = np.stack([embeddings[beatmap_id] for beatmap_id in ids])
        for members in cluster(vectors):
            if not members:
                continue
            member_ids = [ids[m] for m in members]
            group_mods = shared_mods([played[beatmap_id] for beatmap_id in member_ids])
            prefix = mods_name(group_mods).lower() or "nm"
            eff_bpm, eff_cs, eff_len, eff_yr = _effective_stats(
                member_ids, group_mods, metadata
            )
            entry: dict[str, Any] = {
                "ids": member_ids,
                "prefix": prefix,
                "base": prefix,
                "scores": None,
                "primary_idx": -1,
                "bpm": eff_bpm,
                "cs": eff_cs,
                "length": eff_len,
                "year": eff_yr,
            }
            if labels is not None:
                raw_scores = labels.scores(vectors[members])
                scores = _mod_adjusted_scores(raw_scores, labels.names, eff_bpm, eff_cs)
                primary_idx, tag = _primary_tag(scores, labels.names)
                entry["scores"] = scores
                entry["primary_idx"] = primary_idx
                entry["base"] = f"{prefix} {tag}"
            entries.append(entry)

    # Disambiguate colliding cluster labels instead of silently merging them
    by_base: dict[str, list[int]] = {}
    for idx, entry in enumerate(entries):
        by_base.setdefault(entry["base"], []).append(idx)

    final_labels = [entry["base"] for entry in entries]
    for base, idxs in by_base.items():
        if len(idxs) <= 1:
            continue
        if labels is not None:
            qualifiers = _disambiguate([entries[i] for i in idxs], labels.names)
            for idx, qualifier in zip(idxs, qualifiers, strict=True):
                if qualifier:
                    final_labels[idx] = f"{base} ({qualifier})"
        seen: dict[str, int] = {}
        for idx in idxs:
            label = final_labels[idx]
            count = seen.get(label, 0) + 1
            seen[label] = count
            if count > 1:
                final_labels[idx] = f"{label} #{count}"

    result = [(label, entry["ids"]) for label, entry in zip(final_labels, entries, strict=True)]
    return sorted(result, key=lambda group: len(group[1]), reverse=True)
