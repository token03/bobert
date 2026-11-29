from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import cache
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from core.artifacts import RunArtifacts, checksum, run_artifacts
from core.index import Index, read_index
from core.modes import MODES
from scripts.common.collections import mode_collections
from scripts.common.paths import (
    BEATMAPS_PATH,
    COLLECTIONS_DIR,
    DATA_DIR,
    RUNS_DIR,
    STRAINS_PATH,
    resolve_path,
)
from training.data import is_holdout_set

COLLECTION_EDGES_EVAL_PATH = COLLECTIONS_DIR / "edges.parquet"

PROBE_SEED = 0
PROBE_FOLDS = 4
PROBE_RIDGE_ALPHA = 1e-3
RIDGE_GRID = (0.1, 1.0, 10.0)
PROBE_MIN_LABEL_MAPS = 50
COLLECTION_MIN_SETS = 5
COLLECTION_MAX_SETS = 300
COLLECTION_QUERY_BATCH = 128
COLLECTION_NDCG_K = 20
RETRIEVAL_RECALL_KS = (10, 20, 50)
RETRIEVAL_HARD_NEGATIVE_K = 100


@dataclass
class TargetData:
    name: str
    mode: str
    artifacts: RunArtifacts
    index: Index
    beatmap_ids: np.ndarray
    embeddings: np.ndarray
    id_to_index: dict[int, int]
    penalties: np.ndarray

    def index_vectors(self, ids: list[int]) -> tuple[np.ndarray, np.ndarray]:
        rows = self.index.rows(np.asarray(ids))
        return self.index.vectors(rows), self.index.penalties[rows]


@dataclass
class EvalResult:
    name: str
    metrics: dict[str, dict[str, float]]
    detail: dict[str, object] | None = None


EVAL_RESULTS: list[EvalResult] = []


@dataclass
class CollectionData:
    keys: list[tuple[int, int]]
    sizes: np.ndarray
    set_index: np.ndarray
    query_maps: np.ndarray
    row_query: np.ndarray
    row_collection: np.ndarray
    row_weight: np.ndarray
    row_positives: np.ndarray
    pair_row: np.ndarray
    pair_set: np.ndarray


def load_eval_groups(path: Path) -> dict[str, list[int]]:
    df = pl.read_csv(path)
    if "group_id" not in df.columns or "beatmap_id" not in df.columns:
        raise ValueError(f"Expected group_id and beatmap_id columns in {path}")
    groups = {}
    for row in df.select("group_id", "beatmap_id").iter_rows(named=True):
        groups.setdefault(str(row["group_id"]), []).append(int(row["beatmap_id"]))
    return {group: ids for group, ids in groups.items() if len(set(ids)) >= 2}


@cache
def native_stars(mode: str) -> pl.DataFrame:
    return (
        pl.read_parquet(STRAINS_PATH, columns=["beatmap_id", "mode_int", "stars"])
        .filter(
            (pl.col("mode_int") == MODES[mode].mode_int) & pl.col("stars").is_finite()
        )
        .select("beatmap_id", "stars")
    )


def star_range_ids(mode: str, min_sr: float, max_sr: float) -> np.ndarray:
    stars = native_stars(mode).filter(pl.col("stars").is_between(min_sr, max_sr))
    return stars["beatmap_id"].to_numpy().astype(np.int64)


def load_targets(
    targets: list[str],
    *,
    star_range: tuple[float, float] | None = None,
    mode: str = "std",
) -> list[TargetData]:
    allowed = None if star_range is None else star_range_ids(mode, *star_range)
    loaded = []
    for target in targets:
        path = resolve_path(target)
        artifacts = run_artifacts(path if path.is_dir() else RUNS_DIR / target, mode)
        index = read_index(artifacts)
        keep = slice(None) if allowed is None else np.isin(index.ids, allowed)
        beatmap_ids = index.ids[keep]
        loaded.append(
            TargetData(
                f"{artifacts.run.name}/{mode}",
                mode,
                artifacts,
                index,
                beatmap_ids,
                index.vectors()[keep],
                {int(beatmap_id): row for row, beatmap_id in enumerate(beatmap_ids)},
                index.penalties[keep],
            )
        )
    return loaded


def load_beatmaps(columns: list[str]) -> pl.DataFrame:
    return pl.read_parquet(BEATMAPS_PATH, columns=["id", *columns]).rename(
        {"id": "beatmap_id"}
    )


def common_ids(targets: list[TargetData], ids: set[int] | None = None) -> list[int]:
    if not targets:
        return []
    shared = targets[0].beatmap_ids
    for target in targets[1:]:
        shared = np.intersect1d(shared, target.beatmap_ids)
    if ids is not None:
        shared = np.intersect1d(shared, np.fromiter(ids, dtype=np.int64))
    return np.unique(shared).tolist()


def target_matrix(target: TargetData, ids: list[int]) -> np.ndarray:
    return target.embeddings[
        [target.id_to_index[int(beatmap_id)] for beatmap_id in ids]
    ]


def target_penalties(target: TargetData, ids: list[int]) -> np.ndarray | None:
    if target.penalties is None:
        return None
    return target.penalties[[target.id_to_index[int(beatmap_id)] for beatmap_id in ids]]


def mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else float("nan")


def weighted_mean(values: list[float], weights: list[float]) -> float:
    return float(np.average(values, weights=weights)) if values else float("nan")


def bottom20_mean(values: list[float]) -> float:
    if not values:
        return float("nan")
    count = max(1, int(np.ceil(len(values) * 0.2)))
    return float(np.mean(np.partition(values, count - 1)[:count]))


def eval_device() -> torch.device:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        return torch.device("cuda")
    return torch.device("cpu")


def evaluate_grouped_retrieval(
    target: TargetData,
    groups: dict[str, list[int]],
    candidate_ids: list[int],
    *,
    device: torch.device | None = None,
) -> dict[str, float]:
    eval_ids = sorted({beatmap_id for ids in groups.values() for beatmap_id in ids})
    candidate_set = set(candidate_ids)
    covered = set(eval_ids) & candidate_set
    candidate_indices = {
        beatmap_id: idx for idx, beatmap_id in enumerate(candidate_ids)
    }
    device = device or eval_device()
    candidates = torch.tensor(
        target_matrix(target, candidate_ids), dtype=torch.float32, device=device
    )
    penalties = target_penalties(target, candidate_ids)
    penalties_t = (
        torch.tensor(penalties, dtype=torch.float32, device=device)
        if penalties is not None
        else None
    )

    positives_by_query: dict[int, set[int]] = {}
    set_ids = beatmapset_groups(candidate_ids)
    for ids in groups.values():
        present = [
            beatmap_id for beatmap_id in dict.fromkeys(ids) if beatmap_id in covered
        ]
        for query_id in present:
            query_set = set_ids[candidate_indices[query_id]]
            positives_by_query.setdefault(query_id, set()).update(
                target_id
                for target_id in present
                if target_id != query_id
                and set_ids[candidate_indices[target_id]] != query_set
            )
    positives_by_query = {
        query_id: ids for query_id, ids in positives_by_query.items() if ids
    }

    query_ids = list(positives_by_query)
    query_indices = torch.tensor(
        [candidate_indices[beatmap_id] for beatmap_id in query_ids], device=device
    )
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        sims = candidates[query_indices] @ candidates.T
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
    if penalties_t is not None:
        sims = sims - penalties_t
    sims[torch.arange(len(query_ids), device=device), query_indices] = -torch.inf
    query_sets = set_ids[query_indices.cpu().numpy()]
    columns_by_set = {
        s: torch.from_numpy(np.flatnonzero(set_ids == s)).to(device)
        for s in np.unique(query_sets)
    }
    for row, s in enumerate(query_sets):
        sims[row, columns_by_set[s]] = -torch.inf

    positive_counts = [len(positives_by_query[beatmap_id]) for beatmap_id in query_ids]
    top_count = min(
        len(candidate_ids) - 1,
        max(positive_counts, default=0) + RETRIEVAL_HARD_NEGATIVE_K,
    )
    top = sims.topk(top_count, dim=1)
    top_indices = top.indices.cpu().numpy()
    top_values = top.values.cpu().numpy()

    r_precisions = []
    recalls = {cutoff: [] for cutoff in RETRIEVAL_RECALL_KS}
    average_precisions = []
    ndcgs = {cutoff: [] for cutoff in RETRIEVAL_RECALL_KS}
    query_weights = []
    local_margins = []
    for row, query_id in enumerate(query_ids):
        positive_ids = positives_by_query[query_id]
        positive_count = len(positive_ids)
        positive_indices = np.fromiter(
            (candidate_indices[target_id] for target_id in positive_ids),
            dtype=np.int64,
            count=positive_count,
        )
        keep = []
        seen = set()
        for position, (column, score) in enumerate(
            zip(top_indices[row], top_values[row])
        ):
            if not np.isfinite(score):
                break
            s = int(set_ids[int(column)])
            if s in seen:
                continue
            seen.add(s)
            keep.append(position)
        keep = np.asarray(keep, dtype=np.int64)
        ranked = top_indices[row][keep].astype(np.int64)
        ranked_scores = top_values[row][keep]
        is_positive = np.isin(ranked, positive_indices)
        query_weights.append(1 / np.sqrt(positive_count + 1))
        r_precisions.append(float(is_positive[:positive_count].mean()))
        for cutoff in RETRIEVAL_RECALL_KS:
            recalls[cutoff].append(float(is_positive[:cutoff].sum() / positive_count))
        positive_columns = torch.tensor(positive_indices, device=device)
        positive_scores = sims[row, positive_columns]
        columns = torch.arange(len(candidate_ids), device=device)
        exact_ranks = 1 + (
            (sims[row, :, None] > positive_scores[None, :])
            | (
                (sims[row, :, None] == positive_scores[None, :])
                & (columns[:, None] < positive_columns[None, :])
            )
        ).sum(0)
        average_precision = float(
            (
                torch.arange(1, positive_count + 1, device=device)
                / exact_ranks.sort().values
            ).mean()
        )
        average_precisions.append(average_precision)
        for cutoff in RETRIEVAL_RECALL_KS:
            relevant = is_positive[:cutoff].astype(np.float64)
            discounts = 1.0 / np.log2(np.arange(2, len(relevant) + 2))
            ideal = (1.0 / np.log2(np.arange(2, min(positive_count, cutoff) + 2))).sum()
            ndcgs[cutoff].append(float((relevant * discounts).sum() / ideal))

        hard_negative_values = ranked_scores[~is_positive][:RETRIEVAL_HARD_NEGATIVE_K]
        if len(hard_negative_values):
            positive_values = (
                sims[row, torch.tensor(positive_indices, device=device)].cpu().numpy()
            )
            local_margins.append(
                float(
                    np.percentile(positive_values, 10)
                    - np.percentile(hard_negative_values, 90)
                )
            )

    return {
        "evaluation_id_coverage": len(covered) / len(eval_ids),
        "evaluation_queries": float(len(positives_by_query)),
        "macro_r_precision": weighted_mean(r_precisions, query_weights),
        **{
            f"macro_recall@{cutoff}": weighted_mean(values, query_weights)
            for cutoff, values in recalls.items()
        },
        "macro_ap": weighted_mean(average_precisions, query_weights),
        "ap_rank_depth": float(len(candidate_ids)),
        **{
            f"macro_ndcg@{cutoff}": weighted_mean(values, query_weights)
            for cutoff, values in ndcgs.items()
        },
        "median_local_margin": float(np.median(local_margins))
        if local_margins
        else float("nan"),
        "bottom20_local_margin": bottom20_mean(local_margins),
    }, {
        "population_sha256": fingerprint(
            {"candidates": candidate_ids, "groups": groups}
        ),
    }


def format_metric(value: float) -> str:
    if np.isnan(value):
        return "n/a"
    if abs(value) >= 100:
        return f"{value:,.1f}"
    return f"{value:.4f}"


def print_metrics(
    title: str, metrics_by_target: dict[str, dict[str, float]], keys: list[str]
) -> None:
    names = list(metrics_by_target)
    width = max(map(len, keys)) + 2
    columns = [max(len(name), 10) + 2 for name in names]
    print(f"\n{title}")
    print(
        "".ljust(width)
        + "".join(name.rjust(size) for name, size in zip(names, columns))
    )
    for key in keys:
        values = [metrics_by_target[name].get(key, float("nan")) for name in names]
        cells = (
            format_metric(value).rjust(size) for value, size in zip(values, columns)
        )
        print(key.ljust(width) + "".join(cells), flush=True)


def filter_min_count(
    ids: list[int], labels: list[object], min_count: int
) -> tuple[list[int], list[object]]:
    counts: dict[object, int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    keep = {label for label, count in counts.items() if count >= min_count}
    filtered = [
        (beatmap_id, label) for beatmap_id, label in zip(ids, labels) if label in keep
    ]
    return [beatmap_id for beatmap_id, _label in filtered], [
        label for _beatmap_id, label in filtered
    ]


def probe_device() -> torch.device:
    if not torch.cuda.is_available():
        raise SystemExit("Torch linear probes require CUDA")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    return torch.device("cuda")


@cache
def beatmapset_by_id() -> dict[int, int]:
    beatmaps = load_beatmaps(["beatmapset_id"])
    return dict(beatmaps.drop_nulls("beatmapset_id").iter_rows())


def beatmapset_groups(ids: list[int]) -> np.ndarray:
    set_by_id = beatmapset_by_id()
    return np.asarray(
        [int(set_by_id.get(beatmap_id, -beatmap_id)) for beatmap_id in ids],
        dtype=np.int64,
    )


def stratified_group_folds(
    labels: np.ndarray, groups: np.ndarray, n_splits: int, seed: int
) -> np.ndarray:
    pair = np.stack([groups, labels], axis=1)
    unique, pair_counts = np.unique(pair, axis=0, return_counts=True)
    pair_counts = pair_counts.astype(np.int64)

    group_values, group_index = np.unique(groups, return_inverse=True)
    label_values, _ = np.unique(labels, return_inverse=True)
    pair_groups = np.searchsorted(group_values, unique[:, 0])
    pair_labels = np.searchsorted(label_values, unique[:, 1])

    order = np.lexsort((-pair_counts, pair_labels))
    pair_labels, pair_groups, pair_counts = (
        pair_labels[order],
        pair_groups[order],
        pair_counts[order],
    )

    label_totals = np.bincount(pair_labels, weights=pair_counts)
    label_order = np.lexsort((np.arange(len(label_values)), -label_totals))
    starts = np.searchsorted(pair_labels, label_order, side="left")
    stops = np.searchsorted(pair_labels, label_order, side="right")

    rng = np.random.default_rng(seed)
    fold_of_group = np.full(len(group_values), -1, dtype=np.int64)
    fold_label_counts = np.zeros((n_splits, len(label_values)), dtype=np.int64)
    fold_samples = np.zeros(n_splits, dtype=np.int64)
    group_sizes = np.bincount(group_index, minlength=len(group_values)).astype(np.int64)

    for label in label_order.tolist():
        group_list = pair_groups[starts[label] : stops[label]]
        counts = pair_counts[starts[label] : stops[label]]
        perm = rng.permutation(len(group_list))
        group_list = group_list[perm]
        counts = counts[perm]
        inner = np.lexsort((-counts, np.arange(len(counts))))
        group_list = group_list[inner]
        counts = counts[inner]
        for group, count in zip(group_list.tolist(), counts.tolist()):
            fold = int(fold_of_group[group])
            if fold < 0:
                projected = fold_label_counts[:, label] + count
                candidates = np.flatnonzero(projected == projected.min())
                if len(candidates) > 1:
                    fewest = fold_samples[candidates]
                    candidates = candidates[fewest == fewest.min()]
                fold = int(candidates[0])
                fold_of_group[group] = fold
                fold_samples[fold] += group_sizes[group]
            fold_label_counts[fold, label] += count

    return fold_of_group[group_index]


def fold_indices(
    groups: np.ndarray,
    device: torch.device,
    labels: list[int] | None = None,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    if len(np.unique(groups)) < PROBE_FOLDS:
        raise ValueError(f"Linear probes require at least {PROBE_FOLDS} beatmapsets")
    rows = np.arange(len(groups))
    if labels is None:
        splitter = GroupKFold(PROBE_FOLDS, shuffle=True, random_state=PROBE_SEED)
        splits = splitter.split(rows, groups=groups)
    else:
        fold_of_row = stratified_group_folds(
            np.asarray(labels), groups, PROBE_FOLDS, PROBE_SEED
        )
        splits = [
            (rows[fold_of_row != fold], rows[fold_of_row == fold])
            for fold in range(PROBE_FOLDS)
        ]
    return [
        (torch.tensor(train, device=device), torch.tensor(test, device=device))
        for train, test in splits
    ]


def ridge_multiclass_metrics(
    x: torch.Tensor,
    y: torch.Tensor,
    folds: list[tuple[torch.Tensor, torch.Tensor]],
    n_classes: int,
) -> dict[str, float]:
    tp = torch.zeros(n_classes, device=x.device)
    pred_counts = torch.zeros_like(tp)
    true_counts = torch.zeros_like(tp)
    for train_idx, test_idx in folds:
        train_labels = y[train_idx]
        class_counts = torch.bincount(train_labels, minlength=n_classes).float()
        sample_weights = class_counts[train_labels].reciprocal()
        weight_sum = sample_weights.sum()
        x_train = x[train_idx]
        x_mean = (x_train * sample_weights[:, None]).sum(dim=0) / weight_sum
        x_train = x_train - x_mean
        weighted_x = x_train * sample_weights[:, None]
        gram = x_train.T @ weighted_x / weight_sum
        gram.diagonal().add_(PROBE_RIDGE_ALPHA)
        cross = torch.zeros((x.shape[1], n_classes), device=x.device)
        cross.index_add_(1, train_labels, weighted_x.T)
        chol = torch.linalg.cholesky(gram)
        weights = torch.cholesky_solve(cross / weight_sum, chol)
        bias = torch.full((n_classes,), 1 / n_classes, device=x.device)
        scores = (x[test_idx] - x_mean) @ weights + bias
        target = y[test_idx]
        pred = scores.argmax(dim=1)
        tp += torch.bincount(target[pred == target], minlength=n_classes)
        pred_counts += torch.bincount(pred, minlength=n_classes)
        true_counts += torch.bincount(target, minlength=n_classes)
    return {
        "macro_f1": macro_f1_from_counts(tp, pred_counts - tp, true_counts - tp),
        "macro_recall": float((tp / true_counts.clamp_min(1)).mean().item()),
    }


def encode_labels(labels: list[object]) -> tuple[list[int], list[object]]:
    classes = sorted(set(labels))
    label_to_idx = {label: idx for idx, label in enumerate(classes)}
    return [label_to_idx[label] for label in labels], classes


def macro_f1_from_counts(tp: torch.Tensor, fp: torch.Tensor, fn: torch.Tensor) -> float:
    denom = 2 * tp + fp + fn
    f1 = torch.where(denom > 0, 2 * tp / denom.clamp_min(1), torch.zeros_like(denom))
    return float(f1.mean().item())


def multiclass_probe(
    targets: list[TargetData],
    ids: list[int],
    labels: list[object],
    *,
    title: str,
) -> EvalResult | None:
    if len(set(labels)) < 2:
        print(f"Skipping {title}: fewer than two labels.")
        return None

    encoded, classes = encode_labels(labels)
    device = probe_device()
    folds = fold_indices(beatmapset_groups(ids), device, encoded)
    y = torch.tensor(encoded, dtype=torch.long, device=device)
    metrics = {}
    label_groups = np.unique(
        np.column_stack((np.asarray(encoded), beatmapset_groups(ids))), axis=0
    )
    sets_per_label = np.bincount(label_groups[:, 0], minlength=len(classes))
    population = {
        "maps": float(len(ids)),
        "classes": float(len(classes)),
        "beatmapsets": float(len(np.unique(beatmapset_groups(ids)))),
        "chance_recall": 1 / len(classes),
        "classes_with_fewer_than_four_sets": float(
            (sets_per_label < PROBE_FOLDS).sum()
        ),
    }
    for target in targets:
        x = torch.tensor(target_matrix(target, ids), dtype=torch.float32, device=device)
        metrics[target.name] = {
            **ridge_multiclass_metrics(x, y, folds, len(classes)),
            **population,
        }
        del x
    detail = {
        "population_sha256": fingerprint(list(zip(ids, encoded))),
        "warning": "Class identities depend on the available population; compare only matching population fingerprints.",
    }
    return EvalResult(title, metrics, {target.name: detail for target in targets})


def run_grouped_retrieval(targets: list[TargetData], args: argparse.Namespace) -> None:
    if targets[0].mode != "std":
        return
    groups = load_eval_groups(resolve_path(args.eval))
    if not groups:
        print("Skipping grouped retrieval: no eval groups with at least two beatmaps.")
        return
    candidate_ids = common_ids(targets)
    per_target = {
        target.name: evaluate_grouped_retrieval(target, groups, candidate_ids)
        for target in targets
    }
    result = EvalResult(
        "Grouped Retrieval",
        {name: metrics for name, (metrics, _) in per_target.items()},
        {name: detail for name, (_, detail) in per_target.items()},
    )
    print_eval_result(result)


def load_collection_data(candidate_ids: list[int]) -> CollectionData | None:
    set_values, set_index = np.unique(
        beatmapset_groups(candidate_ids), return_inverse=True
    )
    candidates = pl.DataFrame(
        {
            "beatmap_id": np.asarray(candidate_ids, dtype=np.int64),
            "row": np.arange(len(candidate_ids), dtype=np.int64),
            "set": set_index.astype(np.int64),
        }
    )
    edges = (
        pl.read_parquet(
            COLLECTION_EDGES_EVAL_PATH,
            columns=["collection_id", "source", "beatmap_id"],
        )
        .join(candidates, on="beatmap_id")
        .unique(["collection_id", "source", "beatmap_id"])
    )
    kept = (
        edges.group_by("collection_id", "source")
        .agg(pl.col("set").unique().sort())
        .filter(
            pl.col("set")
            .list.len()
            .is_between(COLLECTION_MIN_SETS, COLLECTION_MAX_SETS)
        )
        .sort("collection_id", "source")
        .unique("set", keep="first", maintain_order=True)
    )
    edges = edges.join(
        kept.select("collection_id", "source"),
        on=["collection_id", "source"],
        how="semi",
    ).with_columns(
        (1.0 / pl.len().over("collection_id", "source", "set")).alias("weight")
    )
    holdout = np.flatnonzero(is_holdout_set(set_values))
    keys = (
        edges.filter(pl.col("set").is_in(holdout))
        .select("collection_id", "source")
        .unique()
        .sort("collection_id", "source")
        .with_row_index("collection")
    )
    if keys.is_empty():
        return None
    edges = edges.join(keys, on=["collection_id", "source"])
    members = edges.select("collection", "set").unique().sort("collection", "set")
    sizes = np.bincount(members["collection"].to_numpy(), minlength=keys.height)
    offsets = np.concatenate(([0], np.cumsum(sizes)))
    member_sets = members["set"].to_numpy()

    queries = edges.filter(pl.col("set").is_in(holdout)).sort("row", "collection")
    query_maps, row_query = np.unique(queries["row"].to_numpy(), return_inverse=True)
    row_collection = queries["collection"].to_numpy().astype(np.int64)
    row_set = queries["set"].to_numpy()
    lengths = sizes[row_collection]
    pair_row = np.repeat(np.arange(len(row_collection)), lengths)
    within = np.arange(len(pair_row)) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    pair_set = member_sets[offsets[row_collection][pair_row] + within]
    keep = pair_set != row_set[pair_row]
    return CollectionData(
        keys=list(keys.select("collection_id", "source").iter_rows()),
        sizes=sizes,
        set_index=set_index.astype(np.int64),
        query_maps=query_maps,
        row_query=row_query.astype(np.int64),
        row_collection=row_collection,
        row_weight=queries["weight"].to_numpy(),
        row_positives=lengths - 1,
        pair_row=pair_row[keep],
        pair_set=pair_set[keep],
    )


def evaluate_collection_retrieval(
    target: TargetData, data: CollectionData, candidate_ids: list[int]
) -> tuple[dict[str, float], dict[str, object]]:
    device = eval_device()
    candidates = torch.tensor(
        target_matrix(target, candidate_ids), dtype=torch.float32, device=device
    )
    penalties = target_penalties(target, candidate_ids)
    penalty = (
        torch.tensor(penalties, dtype=torch.float32, device=device)
        if penalties is not None
        else None
    )
    set_index = torch.tensor(data.set_index, device=device)
    set_count = int(data.set_index.max()) + 1
    row_query = torch.tensor(data.row_query, device=device)
    pair_row = torch.tensor(data.pair_row, device=device)
    pair_set = torch.tensor(data.pair_set, device=device)
    positives = torch.tensor(data.row_positives, dtype=torch.float32, device=device)
    discounts = 1.0 / torch.log2(
        torch.arange(2, COLLECTION_NDCG_K + 2, device=device, dtype=torch.float32)
    )
    ideal = discounts.cumsum(0)[positives.long().clamp(max=COLLECTION_NDCG_K) - 1]
    sums = torch.zeros((len(data.row_query), 3), device=device)
    rank_values = torch.arange(1, set_count + 1, device=device, dtype=torch.float32)

    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for start in range(0, len(data.query_maps), COLLECTION_QUERY_BATCH):
            stop = min(start + COLLECTION_QUERY_BATCH, len(data.query_maps))
            maps = torch.tensor(data.query_maps[start:stop], device=device)
            scores = candidates[maps] @ candidates.T
            if penalty is not None:
                scores = scores - penalty
            set_scores = torch.full(
                (len(maps), set_count), -torch.inf, device=device
            ).scatter_reduce_(1, set_index.expand(len(maps), -1), scores, "amax")
            ranks = torch.empty_like(set_scores).scatter_(
                1,
                set_scores.argsort(dim=1, descending=True),
                rank_values.expand(len(maps), -1),
            )
            row_lo, row_hi = np.searchsorted(data.row_query, (start, stop))
            pair_lo, pair_hi = np.searchsorted(data.pair_row, (row_lo, row_hi))
            rows = pair_row[pair_lo:pair_hi]
            rank = ranks[row_query[rows] - start, pair_set[pair_lo:pair_hi]]
            query_set = set_index[maps][row_query[rows] - start]
            rank = rank - (ranks[row_query[rows] - start, query_set] < rank).float()
            order = torch.argsort(rows * (set_count + 1) + rank.long())
            rows, rank = rows[order], rank[order]
            position = (
                torch.arange(len(rows), device=device)
                - torch.searchsorted(rows, rows)
                + 1
            )
            sums.index_add_(
                0,
                rows,
                torch.stack(
                    (
                        position / rank,
                        torch.where(
                            rank <= COLLECTION_NDCG_K,
                            1.0 / torch.log2(rank + 1),
                            0.0,
                        ),
                        (rank <= positives[rows]).float(),
                    ),
                    dim=1,
                ),
            )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32

    metrics = (
        torch.stack(
            (sums[:, 0] / positives, sums[:, 1] / ideal, sums[:, 2] / positives), dim=1
        )
        .cpu()
        .numpy()
    )
    metrics = np.column_stack(
        (
            metrics,
            random_average_precision(data.row_positives, set_count - 1),
            data.row_positives / (set_count - 1),
        )
    )
    collection_count = len(data.keys)
    weight_totals = np.bincount(
        data.row_collection, weights=data.row_weight, minlength=collection_count
    )
    per_collection = np.stack(
        [
            np.bincount(
                data.row_collection,
                weights=metrics[:, column] * data.row_weight,
                minlength=collection_count,
            )
            / weight_totals
            for column in range(metrics.shape[1])
        ],
        axis=1,
    )
    return {
        "collections": float(collection_count),
        "queries": float(len(data.row_query)),
        "macro_ap": float(per_collection[:, 0].mean()),
        f"macro_ndcg@{COLLECTION_NDCG_K}": float(per_collection[:, 1].mean()),
        "macro_r_precision": float(per_collection[:, 2].mean()),
        "chance_ap": float(per_collection[:, 3].mean()),
        "chance_r_precision": float(per_collection[:, 4].mean()),
    }, {}


def run_collection_retrieval(
    targets: list[TargetData], _args: argparse.Namespace
) -> None:
    candidate_ids = common_ids(targets)
    data = load_collection_data(candidate_ids)
    if data is None:
        print("Skipping Collection Retrieval: no held-out collection maps.")
        return
    per_target = {
        target.name: evaluate_collection_retrieval(target, data, candidate_ids)
        for target in targets
    }
    result = EvalResult(
        "Collection Retrieval",
        {name: metrics for name, (metrics, _) in per_target.items()},
        {name: detail for name, (_, detail) in per_target.items()},
    )
    for target in targets:
        result.metrics[target.name].update(
            maps=float(len(candidate_ids)),
            beatmapsets=float(len(np.unique(data.set_index))),
            collections=float(len(data.keys)),
            queries=float(len(data.query_maps)),
        )
        result.detail[target.name]["population_sha256"] = fingerprint(
            {
                "candidates": candidate_ids,
                "collections": data.keys,
                "queries": data.query_maps.tolist(),
                "positive_sets": hashlib.sha256(data.pair_set).hexdigest(),
                "positive_rows": hashlib.sha256(data.pair_row).hexdigest(),
            }
        )
    print_eval_result(result)


def run_categorical_probe(
    targets: list[TargetData], beatmaps: pl.DataFrame, column: str, title: str
) -> None:
    beatmaps = beatmaps.drop_nulls(["beatmap_id", column]).unique("beatmap_id")
    ids_by_target = common_ids(targets, set(beatmaps["beatmap_id"].to_list()))
    labels_by_id = dict(
        beatmaps.filter(pl.col("beatmap_id").is_in(ids_by_target))
        .select("beatmap_id", column)
        .iter_rows()
    )
    ids = [beatmap_id for beatmap_id in ids_by_target if beatmap_id in labels_by_id]
    labels = [labels_by_id[beatmap_id] for beatmap_id in ids]
    ids, labels = filter_min_count(ids, labels, PROBE_MIN_LABEL_MAPS)
    result = multiclass_probe(targets, ids, labels, title=title)
    if result:
        print_eval_result(result)


def fingerprint(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def stable_order(value: object, seed: int = 42) -> int:
    return int.from_bytes(
        hashlib.blake2b(f"{seed}:{value}".encode(), digest_size=8).digest(), "little"
    )


def random_average_precision(positives, candidates: int):
    if candidates < 1:
        raise ValueError("Random ranking requires at least one candidate")
    positives = np.asarray(positives, dtype=np.float64)
    if np.any((positives < 1) | (positives > candidates)):
        raise ValueError("Positive count must be between one and candidate count")
    if candidates == 1:
        return np.ones_like(positives)
    harmonic = np.reciprocal(np.arange(1, candidates + 1, dtype=np.float64)).sum()
    return harmonic / candidates + (positives - 1) * (candidates - harmonic) / (
        candidates * (candidates - 1)
    )


def ridge_scores(x, y, train, test, alpha: float, classes: int):
    train_x, test_x = x[train], x[test]
    center = train_x.mean(0)
    train_x, test_x = train_x - center, test_x - center
    gram = train_x.T @ train_x / len(train)
    penalty = alpha * gram.diagonal().mean().clamp_min(1e-8)
    gram.diagonal().add_(penalty)
    target = F.one_hot(y[train], classes).float()
    prior = target.mean(0)
    cross = train_x.T @ (target - prior) / len(train)
    weights = torch.cholesky_solve(cross, torch.linalg.cholesky(gram))
    return test_x @ weights + prior


def class_metrics(scores, labels, classes: int) -> dict[str, np.ndarray]:
    predicted = scores.argmax(1)
    true = torch.bincount(labels, minlength=classes).float()
    selected = torch.bincount(predicted, minlength=classes).float()
    correct = torch.bincount(labels[predicted == labels], minlength=classes).float()
    top5 = (scores.topk(min(5, classes), dim=1).indices == labels[:, None]).any(1)
    top5_counts = torch.bincount(labels[top5], minlength=classes).float()
    return {
        "macro_f1": (2 * correct / (true + selected).clamp_min(1)).cpu().numpy(),
        "macro_recall": (correct / true.clamp_min(1)).cpu().numpy(),
        "top5_recall": (top5_counts / true.clamp_min(1)).cpu().numpy(),
    }


def evaluate_mapper(
    vectors: np.ndarray, panel: list[dict], device: torch.device
) -> dict:
    owners = sorted({row["mapper_id"] for row in panel})
    groups = [row["beatmapset_id"] for row in panel]
    if len(set(groups)) != len(groups):
        raise ValueError("Mapper panel must contain globally distinct beatmapsets")
    owner_index = {owner: index for index, owner in enumerate(owners)}
    labels = torch.tensor(
        [owner_index[row["mapper_id"]] for row in panel], device=device
    )
    folds = np.asarray([row["fold"] for row in panel])
    if set(folds) != {0, 1, 2, 3}:
        raise ValueError("Mapper panel needs four fixed folds")
    for owner in owners:
        counts = [
            sum(row["mapper_id"] == owner and row["fold"] == fold for row in panel)
            for fold in range(4)
        ]
        if min(counts) == 0 or len(set(counts)) != 1:
            raise ValueError("Every mapper must have equal support in each fold")
    x = torch.as_tensor(vectors, dtype=torch.float32, device=device)
    classes = len(owners)
    scores = torch.empty((len(panel), classes), device=device)
    selected_alphas = []
    for fold in range(4):
        train = torch.as_tensor(np.flatnonzero(folds != fold), device=device)
        test = torch.as_tensor(np.flatnonzero(folds == fold), device=device)
        validation_fold = (fold + 1) % 4
        inner_train = torch.as_tensor(
            np.flatnonzero((folds != fold) & (folds != validation_fold)), device=device
        )
        inner_test = torch.as_tensor(
            np.flatnonzero(folds == validation_fold), device=device
        )
        validation = []
        for alpha in RIDGE_GRID:
            inner = ridge_scores(x, labels, inner_train, inner_test, alpha, classes)
            validation.append(
                float(
                    class_metrics(inner, labels[inner_test], classes)["macro_f1"].mean()
                )
            )
        selected = RIDGE_GRID[int(np.argmax(validation))]
        selected_alphas.append(selected)
        scores[test] = ridge_scores(x, labels, train, test, selected, classes)
    by_class = class_metrics(scores, labels, classes)
    result = {
        "metrics": {key: float(value.mean()) for key, value in by_class.items()},
        "mapper_ids": owners,
        "population": {
            "mappers": classes,
            "maps": len(panel),
            "beatmapsets": len(groups),
            "chance_recall": 1 / classes,
            "chance_top5": min(5, classes) / classes,
        },
        "selected_relative_ridge": selected_alphas,
    }
    unit = F.normalize(x, dim=1)
    artists = np.asarray([row["artist"] for row in panel])
    support_scores = {support: [] for support in (1, 5, 10)}
    for fold in range(4):
        test = torch.as_tensor(np.flatnonzero(folds == fold), device=device)
        train_rows = np.flatnonzero(folds != fold)
        by_owner = [
            train_rows[
                np.asarray(
                    [owner_index[panel[index]["mapper_id"]] for index in train_rows]
                )
                == owner
            ]
            for owner in range(classes)
        ]
        for support, support_values in support_scores.items():
            if min(map(len, by_owner)) < support:
                continue
            for draw in range(3):
                selections = [
                    sorted(
                        rows,
                        key=lambda index: stable_order(
                            (draw, panel[index]["beatmap_id"])
                        ),
                    )[:support]
                    for rows in by_owner
                ]
                prototypes = F.normalize(
                    unit[torch.as_tensor(selections, device=device)].mean(1), dim=1
                )
                predicted = (unit[test] @ prototypes.T).argmax(1)
                hits = torch.bincount(
                    labels[test][predicted == labels[test]], minlength=classes
                ).float()
                totals = torch.bincount(labels[test], minlength=classes).float()
                support_values.append((hits / totals).cpu().numpy())
        candidate = torch.as_tensor(train_rows, device=device)
        nearest = unit[test] @ unit[candidate].T
        allowed = torch.as_tensor(
            artists[folds == fold, None] != artists[train_rows][None, :],
            device=device,
        )
        relevant = labels[test, None] == labels[candidate][None, :]
        eligible = (relevant & allowed).sum(1)
        nearest.masked_fill_(~allowed, -torch.inf)
        top = nearest.topk(min(10, len(candidate)), dim=1).indices
        retrieved = relevant.gather(1, top) & allowed.gather(1, top)
        eligible = eligible.cpu().numpy()
        valid = eligible > 0
        retrieved = retrieved.cpu().numpy()
        test_labels = labels[test].cpu().numpy()
        if fold == 0:
            retrieval_sums = np.zeros((classes, 3), dtype=np.float64)
            retrieval_counts = np.zeros(classes, dtype=np.float64)
        np.add.at(
            retrieval_sums,
            test_labels[valid],
            np.column_stack(
                (
                    retrieved.any(1),
                    retrieved.mean(1),
                    retrieved.sum(1) / np.maximum(eligible, 1),
                ),
            )[valid],
        )
        retrieval_counts += np.bincount(test_labels[valid], minlength=classes)
    for support, values in support_scores.items():
        if values:
            per_mapper = np.mean(values, axis=0)
            key = f"prototype_{support}shot_accuracy"
            result["metrics"][key] = float(per_mapper.mean())
    valid_classes = retrieval_counts > 0
    retrieval_values = retrieval_sums / np.maximum(retrieval_counts[:, None], 1)
    for index, key in enumerate(
        (
            "cross_artist_hit@10",
            "cross_artist_precision@10",
            "cross_artist_recall@10",
        )
    ):
        values = retrieval_values[valid_classes, index]
        if len(values):
            result["metrics"][key] = float(values.mean())
    result["cross_artist_mapper_ids"] = [
        owner for owner, valid in zip(owners, valid_classes) if valid
    ]
    result["population"]["cross_artist_queries"] = int(retrieval_counts.sum())
    return result


def run_mapper_eval(targets: list[TargetData], _args: argparse.Namespace) -> None:
    if targets[0].mode != "std":
        run_categorical_probe(
            targets, load_beatmaps(["user_id"]), "user_id", "Mapper Probe"
        )
        return
    panel = pl.read_parquet(DATA_DIR / "mapper_eval.parquet").to_dicts()
    ids = [row["beatmap_id"] for row in panel]
    results = {}
    for target in targets:
        vectors, _ = target.index_vectors(ids)
        results[target.name] = evaluate_mapper(vectors, panel, probe_device())
    print_eval_result(
        EvalResult(
            "Mapper Probe",
            {name: result["metrics"] for name, result in results.items()},
            {
                name: {**result, "population_sha256": fingerprint(panel)}
                for name, result in results.items()
            },
        )
    )


def sample_mapper_verification_pairs(
    frame: pl.DataFrame, max_pairs: int = 2000, seed: int = 42
) -> tuple[list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int]]]:
    if len(frame) < 20:
        return [], [], []
    rng = np.random.default_rng(seed)
    pool = frame.sample(n=min(len(frame), 80_000), seed=seed)
    p_yr = pool["year"].to_numpy()
    p_sr = pool["difficulty_rating"].to_numpy()
    p_srbin = np.floor(p_sr * 2).astype(int)
    p_id = pool["beatmap_id"].to_numpy()
    p_uid = pool["user_id"].to_numpy()
    p_art = pool["artist_norm"].to_numpy()
    p_bpm = pool["bpm"].to_numpy()
    p_len = pool["hit_length"].to_numpy()

    buckets: dict[tuple[int, int], list[int]] = {}
    for index in range(len(pool)):
        buckets.setdefault((int(p_yr[index]), int(p_srbin[index])), []).append(index)
    bucket_arrays = {key: np.asarray(rows) for key, rows in buckets.items()}

    eligible = (
        frame.group_by("user_id")
        .agg(
            pl.col("beatmapset_id").n_unique().alias("sets"),
            pl.col("artist_norm").n_unique().alias("artists"),
        )
        .filter((pl.col("sets") >= 2) & (pl.col("artists") >= 2))
        .sort("user_id")["user_id"]
        .to_numpy()
    )
    if len(eligible) == 0:
        return [], [], []
    chosen = rng.choice(eligible, size=min(len(eligible), max_pairs * 2), replace=False)
    by_user = frame.filter(pl.col("user_id").is_in(chosen.tolist())).partition_by(
        "user_id", as_dict=True
    )

    pos: list[tuple[int, int]] = []
    neg_rand: list[tuple[int, int]] = []
    neg_matched: list[tuple[int, int]] = []
    for (uid,), group in by_user.items():
        if len(pos) >= max_pairs:
            break
        rows = group.to_dicts()
        rows = [rows[int(k)] for k in rng.permutation(len(rows))]
        for i, first in enumerate(rows):
            if len(pos) >= max_pairs:
                break
            found = False
            for second in rows[i + 1 :]:
                if (
                    first["beatmapset_id"] == second["beatmapset_id"]
                    or first["artist_norm"] == second["artist_norm"]
                ):
                    continue
                yr_b = int(second["year"])
                sr_b = int(np.floor(second["difficulty_rating"] * 2))
                nearby = [
                    bucket_arrays[(yr_b + dy, sr_b + ds)]
                    for dy in (-1, 0, 1)
                    for ds in (-1, 0, 1)
                    if (yr_b + dy, sr_b + ds) in bucket_arrays
                ]
                if not nearby:
                    continue
                cands = np.concatenate(nearby)
                valid = cands[
                    (p_uid[cands] != uid)
                    & (p_art[cands] != first["artist_norm"])
                    & (p_art[cands] != second["artist_norm"])
                    & (np.abs(p_sr[cands] - second["difficulty_rating"]) <= 0.35)
                    & (np.abs(p_bpm[cands] - second["bpm"]) <= 10.0)
                    & (np.abs(p_len[cands] - second["hit_length"]) <= 0.25 * second["hit_length"])
                ]
                if len(valid) == 0:
                    continue
                matched_id = int(p_id[rng.choice(valid)])
                for _ in range(32):
                    pick = int(rng.integers(0, len(pool)))
                    if p_uid[pick] != uid and p_art[pick] != first["artist_norm"]:
                        rand_id = int(p_id[pick])
                        break
                else:
                    continue
                pos.append((int(first["beatmap_id"]), int(second["beatmap_id"])))
                neg_rand.append((int(first["beatmap_id"]), rand_id))
                neg_matched.append((int(first["beatmap_id"]), matched_id))
                found = True
                break
            if found:
                break
    return pos, neg_rand, neg_matched


def run_mapper_verification_eval(
    targets: list[TargetData], _args: argparse.Namespace
) -> None:
    mode = targets[0].mode
    shared = common_ids(targets)
    if not shared:
        return
    min_sr = 5.0 if mode == "std" else 3.5
    frame = (
        load_beatmaps(
            [
                "beatmapset_id",
                "user_id",
                "artist",
                "difficulty_rating",
                "bpm",
                "hit_length",
                "ranked_date",
                "submitted_date",
            ]
        )
        .filter(
            pl.col("beatmap_id").is_in(shared)
            & pl.col("user_id").is_not_null()
            & pl.col("difficulty_rating").is_between(min_sr, 11.0)
            & pl.col("bpm").is_not_null()
            & (pl.col("hit_length") >= 45)
        )
        .with_columns(
            pl.col("artist")
            .fill_null("")
            .str.to_lowercase()
            .str.strip_chars()
            .alias("artist_norm"),
            pl.coalesce("ranked_date", "submitted_date")
            .str.slice(0, 4)
            .cast(pl.Int32, strict=False)
            .alias("year"),
        )
        .filter(pl.col("year").is_not_null())
    )
    all_pos, all_nr, all_nm = sample_mapper_verification_pairs(frame, max_pairs=2000)
    if not all_pos:
        return
    col_maps = set(mode_collections(mode).explode("beatmap_id")["beatmap_id"].to_list())
    col_mappers = set(
        frame.filter(pl.col("beatmap_id").is_in(col_maps))["user_id"].to_list()
    )
    zs_pos, zs_nr, zs_nm = sample_mapper_verification_pairs(
        frame.filter(~pl.col("user_id").is_in(col_mappers)), max_pairs=1200
    )

    ids = sorted(
        {
            beatmap_id
            for pairs in (all_pos, all_nr, all_nm, zs_pos, zs_nr, zs_nm)
            for pair in pairs
            for beatmap_id in pair
        }
    )
    lookup = {beatmap_id: index for index, beatmap_id in enumerate(ids)}

    def score_split(
        vectors: np.ndarray,
        pos: list[tuple[int, int]],
        nr: list[tuple[int, int]],
        nm: list[tuple[int, int]],
    ) -> tuple[float, float, float]:
        def cosines(pairs: list[tuple[int, int]]) -> np.ndarray:
            left = [lookup[a] for a, _ in pairs]
            right = [lookup[b] for _, b in pairs]
            return np.sum(vectors[left] * vectors[right], axis=1)

        sp, sr, sm = cosines(pos), cosines(nr), cosines(nm)
        labels = np.concatenate([np.ones(len(sp)), np.zeros(len(sp))])
        return (
            float(roc_auc_score(labels, np.concatenate([sp, sr]))),
            float(roc_auc_score(labels, np.concatenate([sp, sm]))),
            float(np.mean((sp > sm) + 0.5 * (sp == sm))),
        )

    metrics = {}
    for target in targets:
        vectors, _ = target.index_vectors(ids)
        rand_auc, matched_auc, matched_2afc = score_split(
            vectors, all_pos, all_nr, all_nm
        )
        row = {
            "rand_auc": rand_auc,
            "matched_auc": matched_auc,
            "matched_2afc": matched_2afc,
            "pairs": float(len(all_pos)),
        }
        if len(zs_pos) >= 100:
            _, zs_auc, zs_2afc = score_split(vectors, zs_pos, zs_nr, zs_nm)
            row["uncollected_matched_auc"] = zs_auc
            row["uncollected_2afc"] = zs_2afc
            row["uncollected_pairs"] = float(len(zs_pos))
        metrics[target.name] = row
    print_eval_result(EvalResult("Mapper Verification", metrics))


def run_skill_residual_eval(
    targets: list[TargetData], _args: argparse.Namespace
) -> None:
    if targets[0].mode != "std":
        return
    score_paths = sorted(DATA_DIR.glob("top10k*/scores.parquet"))
    if not score_paths:
        return
    shared = set(common_ids(targets))
    scores_lf = (
        pl.scan_parquet(score_paths[-1])
        .filter((pl.col("mods") == 0) & (pl.col("pp") > 0))
        .select(["user_id", "beatmap_id", "pp", "accuracy"])
    )
    counts = (
        scores_lf.group_by("beatmap_id")
        .agg(pl.len().alias("n"))
        .filter(pl.col("n") >= 150)
        .sort("n", descending=True)
        .collect()
    )
    kept = [
        int(beatmap_id)
        for beatmap_id in counts["beatmap_id"].to_list()
        if int(beatmap_id) in shared
    ][:3000]
    if len(kept) < 100:
        return
    bm = (
        load_beatmaps(
            ["beatmapset_id", "user_id", "artist", "difficulty_rating", "bpm", "hit_length"]
        )
        .filter(
            pl.col("beatmap_id").is_in(kept)
            & (pl.col("difficulty_rating") >= 5.0)
            & pl.col("bpm").is_not_null()
            & pl.col("hit_length").is_not_null()
        )
        .with_columns(
            pl.col("artist")
            .fill_null("")
            .str.to_lowercase()
            .str.strip_chars()
            .alias("artist_norm")
        )
    )
    meta = {int(row["beatmap_id"]): row for row in bm.to_dicts()}
    df = (
        scores_lf.filter(pl.col("beatmap_id").is_in(list(meta)))
        .group_by(["user_id", "beatmap_id"])
        .agg(pl.col("pp").max().alias("pp"), pl.col("accuracy").max().alias("acc"))
        .collect()
        .with_columns(
            (
                (pl.col("pp") - pl.col("pp").mean().over("beatmap_id"))
                / (pl.col("pp").std().over("beatmap_id") + 1e-6)
            ).alias("z_pp"),
            (
                (pl.col("acc") - pl.col("acc").mean().over("beatmap_id"))
                / (pl.col("acc").std().over("beatmap_id") + 1e-6)
            ).alias("z_acc"),
        )
        .with_columns(
            (pl.col("z_pp") - pl.col("z_pp").mean().over("user_id"))
            .clip(-3.0, 3.0)
            .alias("r_pp"),
            (pl.col("z_acc") - pl.col("z_acc").mean().over("user_id"))
            .clip(-3.0, 3.0)
            .alias("r_acc"),
        )
    )
    mids = sorted(df["beatmap_id"].unique().to_list())
    users = sorted(df["user_id"].unique().to_list())
    m2i = {int(m): i for i, m in enumerate(mids)}
    u2i = {int(u): i for i, u in enumerate(users)}
    u_idx = torch.from_numpy(df["user_id"].replace_strict(u2i).to_numpy().copy())
    m_idx = torch.from_numpy(df["beatmap_id"].replace_strict(m2i).to_numpy().copy())
    r_pp = torch.from_numpy(df["r_pp"].to_numpy().astype(np.float32).copy())
    r_acc = torch.from_numpy(df["r_acc"].to_numpy().astype(np.float32).copy())

    device = eval_device()
    with torch.inference_mode():
        present = torch.zeros((len(users), len(mids)), dtype=torch.float32, device=device)
        present[u_idx, m_idx] = 1.0
        overlap = (present.T @ present).cpu().numpy()

        def residual_corr(values: torch.Tensor) -> np.ndarray:
            mat = torch.zeros_like(present)
            mat[u_idx, m_idx] = values.to(device)
            dot = mat.T @ mat
            sq = (mat * mat).T @ present
            return (dot / torch.sqrt(torch.clamp(sq * sq.T, min=1e-8))).cpu().numpy()

        corr_pp = residual_corr(r_pp)
        corr_acc = residual_corr(r_acc)
        del present
        if device.type == "cuda":
            torch.cuda.empty_cache()

    diag = np.diag(overlap).copy()
    pmi = np.log(
        np.maximum(overlap, 1.0) * len(users) / np.maximum(diag[:, None] * diag[None, :], 1.0)
    )
    m_set = np.array([meta[m]["beatmapset_id"] for m in mids])
    m_uid = np.array([meta[m]["user_id"] or -1 for m in mids])
    m_art = np.array([meta[m]["artist_norm"] for m in mids])
    m_sr = np.array([meta[m]["difficulty_rating"] for m in mids], dtype=np.float32)
    m_bpm = np.array([meta[m]["bpm"] for m in mids], dtype=np.float32)
    m_len = np.array([meta[m]["hit_length"] for m in mids], dtype=np.float32)

    iu, ju = np.triu_indices(len(mids), k=1)
    mask = (
        (overlap[iu, ju] >= 60)
        & (m_set[iu] != m_set[ju])
        & (m_uid[iu] != m_uid[ju])
        & (m_art[iu] != m_art[ju])
        & (np.abs(m_sr[iu] - m_sr[ju]) <= 0.4)
        & (np.abs(m_bpm[iu] - m_bpm[ju]) <= 12.0)
        & (np.abs(m_len[iu] - m_len[ju]) <= 0.25 * np.minimum(m_len[iu], m_len[ju]))
    )
    pi, pj = iu[mask], ju[mask]
    if len(pi) < 500:
        return
    rng = np.random.default_rng(42)
    sel = rng.choice(len(pi), size=min(len(pi), 30_000), replace=False)
    pi_s, pj_s = pi[sel], pj[sel]
    pp_vals = corr_pp[pi_s, pj_s]
    acc_vals = corr_acc[pi_s, pj_s]
    pmi_vals = pmi[pi_s, pj_s]

    by_anchor: dict[int, list[int]] = {}
    for k in range(len(pi)):
        a, b = int(pi[k]), int(pj[k])
        by_anchor.setdefault(a, []).append(b)
        by_anchor.setdefault(b, []).append(a)

    triples_pp: list[tuple[int, int, int]] = []
    triples_acc: list[tuple[int, int, int]] = []
    triples_pmi: list[tuple[int, int, int]] = []
    pmi_hi = float(np.quantile(pmi_vals, 0.85))
    pmi_lo = float(np.quantile(pmi_vals, 0.15))
    for anchor, neighbors in by_anchor.items():
        if len(neighbors) < 6:
            continue
        nb = np.asarray(neighbors)
        for mat, hi, lo, out in (
            (corr_pp, 0.22, 0.0, triples_pp),
            (corr_acc, 0.22, 0.0, triples_acc),
            (pmi, pmi_hi, pmi_lo, triples_pmi),
        ):
            pos_b = nb[mat[anchor, nb] >= hi]
            neg_b = nb[mat[anchor, nb] <= lo]
            if len(pos_b) and len(neg_b):
                for _ in range(min(3, len(pos_b), len(neg_b))):
                    out.append((anchor, int(rng.choice(pos_b)), int(rng.choice(neg_b))))

    def eval_2afc(
        vectors: np.ndarray, penalties: np.ndarray, triples: list[tuple[int, int, int]]
    ) -> float:
        a = [t[0] for t in triples]
        p = [t[1] for t in triples]
        n = [t[2] for t in triples]
        sp = np.sum(vectors[a] * vectors[p], axis=1) - penalties[p]
        sn = np.sum(vectors[a] * vectors[n], axis=1) - penalties[n]
        return float(np.mean((sp > sn) + 0.5 * (sp == sn)))

    metrics = {}
    for target in targets:
        vectors, penalties = target.index_vectors(mids)
        csls = np.sum(vectors[pi_s] * vectors[pj_s], axis=1) - penalties[pi_s] - penalties[pj_s]
        metrics[target.name] = {
            "pp_residual_rho": float(spearmanr(csls, pp_vals).statistic),
            "pp_residual_2afc": eval_2afc(vectors, penalties, triples_pp),
            "acc_residual_rho": float(spearmanr(csls, acc_vals).statistic),
            "acc_residual_2afc": eval_2afc(vectors, penalties, triples_acc),
            "coplay_pmi_2afc": eval_2afc(vectors, penalties, triples_pmi),
            "pairs": float(len(pi)),
        }
    print_eval_result(EvalResult("Skill Residual (Top 10k)", metrics))


def run_item_item_eval(targets: list[TargetData], _args: argparse.Namespace) -> None:
    if targets[0].mode != "std":
        return
    panel = pl.read_parquet(DATA_DIR / "item_item_eval.parquet").to_dicts()
    ids = sorted(
        {
            beatmap
            for row in panel
            for beatmap in [row["query_id"], row["positive_id"], *row["negative_ids"]]
        }
    )
    metrics = {}
    for target in targets:
        vectors, penalties = target.index_vectors(ids)
        lookup = {beatmap: index for index, beatmap in enumerate(ids)}
        values = []
        for row in panel:
            query = vectors[lookup[row["query_id"]]]
            indexes = [
                lookup[beatmap]
                for beatmap in [row["positive_id"], *row["negative_ids"]]
            ]
            scores = vectors[indexes] @ query - penalties[indexes]
            values.append(
                float(
                    np.mean((scores[0] > scores[1:]) + 0.5 * (scores[0] == scores[1:]))
                )
            )
        metrics[target.name] = {
            "matched_pair_accuracy": float(np.mean(values)),
            "queries": float(len(panel)),
            "chance": 0.5,
        }
    print_eval_result(EvalResult("Item-item Diagnostic", metrics))


def print_eval_result(result: EvalResult) -> None:
    EVAL_RESULTS.append(result)
    keys = list(next(iter(result.metrics.values())).keys())
    print_metrics(result.name, result.metrics, keys)


def json_value(value):
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_value(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, np.generic):
        return json_value(value.item())
    return value


def save_eval_results(targets: list[TargetData], filename: str = "eval.json") -> None:
    generated_at = datetime.now(UTC).isoformat()
    for target in targets:
        evaluations = {
            result.name: result.metrics[target.name]
            for result in EVAL_RESULTS
            if target.name in result.metrics
        }
        payload = json_value(
            {
                "generated_at": generated_at,
                "target": target.name,
                "targets": [item.name for item in targets],
                "model_sha256": checksum(target.artifacts.model),
                "evaluations": evaluations,
                "diagnostics": {
                    result.name: {
                        key: value
                        for key, value in result.detail[target.name].items()
                        if key
                        in {
                            "population",
                            "population_sha256",
                            "selected_relative_ridge",
                            "warning",
                        }
                    }
                    for result in EVAL_RESULTS
                    if result.detail and target.name in result.detail
                },
            }
        )
        output = target.artifacts.directory / filename
        output.write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(f"Saved {output}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare embedding files with retrieval and linear probe evals"
    )
    parser.add_argument("targets", nargs="+", help="Run names or run directories")
    parser.add_argument("--mode", choices=tuple(MODES), default="std")
    parser.add_argument("--eval", default=str(DATA_DIR / "eval.csv"))
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Only run grouped and collection retrieval",
    )
    parser.add_argument(
        "--sr-range",
        nargs=2,
        type=float,
        default=(2.0, 14.0),
        metavar=("MIN", "MAX"),
        help="Star range for retrieval and diagnostics; the standard mapper set stays fixed",
    )
    parser.add_argument(
        "--no-sr-filter",
        action="store_true",
        help="Evaluate all maps regardless of star rating",
    )
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    EVAL_RESULTS.clear()
    targets = load_targets(
        args.targets,
        mode=args.mode,
        star_range=None if args.no_sr_filter else tuple(args.sr_range),
    )
    evals = [run_grouped_retrieval, run_collection_retrieval]
    if not args.retrieval_only:
        evals += [
            run_mapper_eval,
            run_mapper_verification_eval,
            run_skill_residual_eval,
            run_item_item_eval,
        ]
    for run_eval in evals:
        run_eval(targets, args)
    name = "retrieval" if args.retrieval_only else "eval"
    save_eval_results(targets, f"{name}.json")


if __name__ == "__main__":
    main()
