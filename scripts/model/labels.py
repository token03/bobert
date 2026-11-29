import argparse

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

from core.artifacts import run_artifacts
from core.index import read_index
from core.model import BobertEncoder
from core.modes import MODES
from scripts.common.paths import BEATMAPS_PATH, DATA_DIR, RUNS_DIR

TAGS_PATH = DATA_DIR / "tags.csv"

MODE_TAGS: dict[str, dict[str, str]] = {
    "std": {
        "jumps": "skillset/jumps",
        "streams": "skillset/streams",
        "bursts": "streams/bursts",
        "alt": "skillset/alt",
        "tech": "skillset/tech",
        "speed": "streams/speed",
        "reading": "skillset/reading",
        "flow aim": "streams/flow aim",
        "aim control": "tech/aim control",
        "sharp jumps": "jumps/sharp",
        "finger control": "tech/finger control",
        "slider tech": "tech/slider tech",
        "spaced streams": "streams/spaced streams",
        "stamina": "streams/stamina",
        "precision": "skillset/precision",
        "old-style": "expression/old-style revival",
    },
    "mania": {
        "chordjack": "style/chordjack",
        "jumpstream": "style/jumpstream",
        "handstream": "style/handstream",
        "streams": "skillset/streams",
        "speedjack": "skillset/speedjack",
        "speed": "streams/speed",
        "stamina": "streams/stamina",
        "tech": "skillset/tech",
        "ln": "style/LN coordination",
        "chordstream": "style/chordstream",
    },
}

UNLABELED_SAMPLE = 60_000
STEPS = 400
LR = 0.05
WEIGHT_DECAY = 1e-2
MIN_POSITIVES = 50
SEED = 42


def load_tag_targets(
    mode: str, index_ids: np.ndarray, tag_map: dict[str, str]
) -> tuple[np.ndarray, np.ndarray]:
    mode_name = MODES[mode].label
    tags = pl.read_csv(TAGS_PATH, infer_schema_length=10_000)
    beatmaps = pl.read_parquet(BEATMAPS_PATH, columns=["id", "mode"]).filter(
        pl.col("mode") == mode_name
    )
    joined = (
        tags.join(beatmaps, left_on="beatmap_id", right_on="id", how="inner")
        .join(pl.DataFrame({"beatmap_id": index_ids}), on="beatmap_id", how="semi")
        .sort("beatmap_id")
    )
    cols = []
    for label, column in tag_map.items():
        if column not in joined.columns:
            raise ValueError(f"missing tag column {column!r} in {TAGS_PATH}")
        votes = joined[column].cast(pl.Float32, strict=False).fill_null(0.0).to_numpy()
        positives = int((votes >= 1.0).sum())
        if positives < MIN_POSITIVES:
            raise ValueError(f"too few tagged maps for {mode}/{label}: {positives}")
        weights = np.where(
            votes >= 1.0, np.clip(np.log1p(votes) / np.log1p(2.0), 0.5, 2.0), 0.0
        ).astype(np.float32)
        cols.append(weights)
        print(f"  {label:16s}: {positives:5,d} maps (>=2 votes: {int((votes >= 2).sum()):,d})")
    return joined["beatmap_id"].to_numpy().astype(np.int64), np.column_stack(cols)


def fit_pu_head(
    x_pos: np.ndarray, weights_pos: np.ndarray, x_bg: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(SEED)
    xp = torch.from_numpy(x_pos).to(device)
    wp = torch.from_numpy(weights_pos).to(device)
    xb = torch.from_numpy(x_bg).to(device)
    pos_denom = wp.sum(dim=0).clamp_min(1.0)

    dim, n_labels = x_pos.shape[1], weights_pos.shape[1]
    weight = torch.zeros((dim, n_labels), device=device, requires_grad=True)
    bias = torch.zeros(n_labels, device=device, requires_grad=True)
    optimizer = torch.optim.AdamW(
        [{"params": [weight], "weight_decay": WEIGHT_DECAY}, {"params": [bias], "weight_decay": 0.0}],
        lr=LR,
    )

    for _ in range(STEPS):
        optimizer.zero_grad()
        logits_p = xp @ weight + bias
        logits_u = xb @ weight + bias
        pos_loss = (wp * F.softplus(-logits_p)).sum(dim=0) / pos_denom
        bg_loss = torch.log(torch.sigmoid(logits_u).mean(dim=0).clamp_min(1e-7))
        loss = (pos_loss + bg_loss).mean()
        loss.backward()
        optimizer.step()

    with torch.inference_mode():
        w = weight.detach().cpu().numpy().astype(np.float32)
        b = bias.detach().cpu().numpy().astype(np.float32)

    bg_scores = x_bg @ w + b
    pos_scores = x_pos @ w + b
    center = np.median(bg_scores, axis=0)
    scale = np.array(
        [
            max(
                float(np.median(pos_scores[weights_pos[:, j] >= 1.0, j]) - center[j]),
                float(bg_scores[:, j].std()),
                1e-6,
            )
            for j in range(n_labels)
        ],
        dtype=np.float32,
    )
    return (w / scale).astype(np.float32), ((b - center) / scale).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit calibrated PU tag head from official osu! community tags"
    )
    parser.add_argument("-v", "--version", default="current")
    parser.add_argument("--mode", choices=tuple(MODE_TAGS), default="std")
    args = parser.parse_args()

    tag_map = MODE_TAGS[args.mode]
    artifacts = run_artifacts(RUNS_DIR / args.version, args.mode)
    index = read_index(artifacts)
    print(f"Fitting {len(tag_map)} tags for {args.version}/{args.mode}:")
    tagged_ids, pos_weights = load_tag_targets(args.mode, index.ids, tag_map)

    rng = np.random.default_rng(SEED)
    bg_rows = rng.choice(
        len(index.ids), size=min(len(index.ids), UNLABELED_SAMPLE), replace=False
    )
    x_pos = index.vectors(index.rows(tagged_ids))
    x_bg = index.vectors(bg_rows)

    weight, bias = fit_pu_head(x_pos, pos_weights, x_bg)
    model = BobertEncoder.from_pretrained(artifacts.directory, torch.device("cpu"))
    model.set_labels(list(tag_map), weight, bias)
    model.save_pretrained(artifacts.directory)
    print(f"Wrote {len(tag_map)} calibrated labels to {artifacts.model}")


if __name__ == "__main__":
    main()
