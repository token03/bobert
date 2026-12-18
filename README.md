# BoBERT

**Bidirectional osu! Beatmap Encoder Representations from Transformers**

[Try the search tool](https://bobert.hiyu.dev/) · [Model weights](https://huggingface.co/token03/bobert)

BoBERT turns osu! beatmap hit objects into fixed-size embeddings across all four rulesets (`std`, `taiko`, `catch`, `mania`), capturing patterns, rhythm and map geometry. The model was primarily developed for similarity search and recommendation, but can be applied to other tasks such as classification, clustering and tagging.

## Architecture

Each hit object is tokenized using an [FT-Transformer](https://arxiv.org/abs/2106.11959)-style feature tokenizer and passed through a bidirectional Transformer ([ModernBERT](https://arxiv.org/abs/2412.13663)-style) with alternating local and global attention. Outputs from the global layers are mean-pooled and passed through a linear adapter to produce a single beatmap embedding.

<picture>
  <source srcset="docs/assets/architecture.png">
  <img alt="BoBERT architecture" src="docs/assets/architecture.png">
<picture>

| Ruleset | Parameters | Layers / width | Indexed maps |
| --- | ---: | --- | ---: |
| osu!standard | 39.1M | 12 / 512 | 746k |
| osu!taiko | 19.6M | 6 / 512 | 96k |
| osu!catch | 4.7M | 6 / 256 | 25k |
| osu!mania | 29.4M | 9 / 512 | 315k |

- **Pretraining**: Masked span reconstruction, contrastive learning across segments of the same map, and per-object split difficulty prediction using [parsecore](https://github.com/Apart-Studio/parsecore).
- **Adaptation**: A linear adapter trained on beatmaps that appear together in osu!collector and osu!stats collections.
- **Distillation**: `v18-mini` (the served model) is pruned and distilled from `v18` down to 4.7M parameters (6 layers, 256-dim; `catch` is trained natively at that size) so it can run fast on CPU.

## Limitations

- Difficulty settings (AR, CS, OD, HP) are not inputs.
- Maps longer than 4,096 hit objects are truncated, and very short maps tend to have noisier neighbors.
- Maps in 1/3 and 1/4 rhythm separate in latent space regardless of true similarity.

## Usage

Download a release from [Hugging Face](https://huggingface.co/token03/bobert):

```sh
uvx --from huggingface_hub hf download token03/bobert --revision v18-mini --local-dir runs/v18-mini
mv runs/v18-mini/data/* data/ && ln -sfn v18-mini runs/current
```

Encode a beatmap in Python:

```python
from pathlib import Path
import torch
from core.model import BobertEncoder

model = BobertEncoder.from_pretrained(Path("runs/current/std"), torch.device("cpu"))
embedding = model.embed_osu_bytes(Path("map.osu").read_bytes())
```

To run the search API and web UI locally (`uv`, `bun`, `mise`), copy [`.env.example`](.env.example) to `.env`, run `bun install` in `web/`, and start the stack:

```sh
mise run dev
```

## Training

Targets Linux x86-64, Python 3.12, PyTorch 2.11, CUDA 12.8:

```sh
uv sync --frozen
uv run pretrain my-run-base --mode std
uv run embed my-run-base --mode std
uv run adapt my-run-base my-run --mode std
uv run distill my-run my-run-mini --mode std
```

See [`scripts/README.md`](scripts/README.md) for data sync, evaluation, and release commands.

## Repository layout

| Directory | Contents |
| --- | --- |
| [`core/`](core/) | Parsing, features, encoder, dataset |
| [`training/`](training/) | Pretraining, adaptation, distillation |
| [`scripts/`](scripts/README.md) | Data pipeline, training CLIs, evaluation, releases |
| [`server/`](server/README.md) | FastAPI service, retrieval runtime, IRC bot |
| [`web/`](web/README.md) | React frontend and Cloudflare gateway |
| `data/`, `runs/`, `cache/` | Datasets, model artifacts, runtime cache |

## Acknowledgements

- [MusicBERT](https://arxiv.org/abs/2106.05630), [CM3P](https://github.com/OliBomby/CM3P), [ModernBERT](https://github.com/AnswerDotAI/ModernBERT), [FT-Transformer](https://github.com/yandex-research/rtdl-revisiting-models)
- [parsecore](https://github.com/Apart-Studio/parsecore): star ratings and strain targets
- [osu!collector](https://osucollector.com/) and [osu!stats](https://osustats.ppy.sh/): collection data
- [Beatconnect](https://beatconnect.io/): `.osu` mirror
- [osu!](https://osu.ppy.sh/) and its mapping community

## License

[MIT](LICENSE)
