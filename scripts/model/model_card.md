---
license: mit
tags:
- osu
- representation-learning
- similarity-search
---

# BoBERT · $revision

Hit-object sequence encoders and retrieval indices for osu! modes. Each mode has its own tokenizer, encoder, layer-centering statistics and collection-trained linear adapter, all in `model.safetensors`.

| Mode | Maps | Dimensions | Layers |
|---|---:|---:|---:|
$rows

`<mode>/embeddings.parquet` holds the beatmap embeddings and CSLS densities, `difficulties.safetensors` holds stars and SS pp for every mod combination in the same row order, and `search.bin` holds the client search catalog. The metadata catalog is in `data/`.

Export workspace: `$commit`.

From a source checkout:

```python
from pathlib import Path
import torch
from core.model import BobertEncoder

model = BobertEncoder.from_pretrained(Path("runs/current/mania"), torch.device("cpu"))
```

[Source, training and evaluation](https://github.com/token03/bobert)
