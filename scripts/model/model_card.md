---
license: mit
tags:
- osu
- representation-learning
- similarity-search
---

# BoBERT · $revision

Transformer encoders for osu! beatmaps. Each reads a map's hit objects and produces a single embedding. There is one model per ruleset. Architecture, training and evaluation are described in [the repository](https://github.com/token03/bobert).

| Mode | Maps | Dimensions | Layers |
|---|---:|---:|---:|
$rows

Each mode's folder has the model, the embedding of every map, stars and pp for every mod combination, and the site's search list. `data/` has the map info.

To load a model from a checkout of the code:

```python
from pathlib import Path
import torch
from core.model import BobertEncoder

model = BobertEncoder.from_pretrained(Path("runs/current/std"), torch.device("cpu"))
```

Built from commit `$commit`.
