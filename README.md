# BoBERT

**Bidirectional osu! Beatmap Encoder Representations from Transformers**

BoBERT is a transformer encoder for osu! beatmaps. It reads a map's hit objects and produces a single embedding of its patterns, rhythm and geometry. Each ruleset (osu!, taiko, catch, mania) has its own model.

It was built for similarity search and recommendation, and the embeddings also work for tagging, clustering and classification.

[Weights](https://huggingface.co/token03/bobert) · [Demo](https://bobert.hiyu.dev/)

## Architecture

![Hit objects become tokens, pass through local and global attention layers, and are mean-pooled into one embedding](docs/assets/architecture.svg)

- Each hit object is one token, built from features like position, jump distance, timing and slider shape.
- Features are embedded separately and projected into the token, like in [FT-Transformer](https://arxiv.org/abs/2106.11959).
- The encoder is [ModernBERT](https://arxiv.org/abs/2412.13663)-style, with global attention every third layer and local attention in the rest.
- The global layers are mean-pooled and passed through a linear adapter to get the embedding.

| Ruleset | Parameters | Layers | Width |
| --- | ---: | ---: | ---: |
| osu! | 39.1M | 12 | 512 |
| taiko | 19.6M | 6 | 512 |
| catch | 4.7M | 6 | 256 |
| mania | 29.4M | 9 | 512 |

The released weights have 6 layers and a width of 256, about 4.7M parameters each.

## Training

- Pretraining hides 30% of the objects and has the model predict them. It also matches short crops to their full map, and predicts each object's strain values from [parsecore](https://github.com/Apart-Studio/parsecore).
- A linear adapter is then trained on maps that appear together in osu!collector and osu!stats collections.
- The released weights are pruned and distilled from the full models.

To train your own, you'll need Linux and an NVIDIA GPU:

```sh
uv sync
uv run pretrain my-run-base --mode std
uv run embed my-run-base --mode std
uv run adapt my-run-base my-run --mode std
uv run distill my-run my-run-mini --mode std
```

[`scripts/`](scripts/README.md) covers the dataset, evaluation and releases.

## Usage

Download the latest release:

```sh
uvx --from huggingface_hub hf download token03/bobert --local-dir runs/latest
mv runs/latest/data/* data/ && ln -sfn latest runs/current
```

Embed a map:

```python
from pathlib import Path
import torch
from core.model import BobertEncoder

model = BobertEncoder.from_pretrained(Path("runs/current/std"), torch.device("cpu"))
embedding = model.embed_osu_bytes(Path("map.osu").read_bytes())
```

To run the demo site locally, you'll also need Docker, `bun` and `mise`. Copy [`.env.example`](.env.example) to `.env`, run `bun install` in `web/`, then `mise run dev`. See [`server/`](server/README.md) and [`web/`](web/README.md) for more.

## Thanks

- [parsecore](https://github.com/Apart-Studio/parsecore) for star ratings, strains and pp
- [osu!collector](https://osucollector.com/) and [osu!stats](https://osustats.ppy.sh/) for collections, and [Beatconnect](https://beatconnect.io/), [Mino](https://catboy.best/), [Nekoha](https://mirror.nekoha.moe/), [osu.direct](https://osu.direct/) and [Hinamizawa](https://mirror.hinamizawa.ai/) for the `.osu` files
- [MusicBERT](https://arxiv.org/abs/2106.05630), [CM3P](https://github.com/OliBomby/CM3P), [ModernBERT](https://github.com/AnswerDotAI/ModernBERT) and [FT-Transformer](https://github.com/yandex-research/rtdl-revisiting-models) for the ideas
- everyone who maps for [osu!](https://osu.ppy.sh/)

[MIT](LICENSE)
