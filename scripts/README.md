## Commands

| Stage | Command | Purpose |
| --- | --- | --- |
| Data | `update` | Import new maps from the newest data.ppy.sh archive and fetch osu! metadata for maps not yet ranked or loved in the catalog, drop deleted difficulties, then features/strains, embed, difficulties, and `search.bin` rebuild |
| Data | `sync-maps` | Incremental Beatconnect metadata sync and mirror `.osu` download, then the same rebuild |
| Data | `fetch-collections` | Refresh osu!collector and osu!stats collections in `data/collections/` |
| Data | `build-features` | Rebuild `data/features/{mode}_features.bin` from stored maps |
| Data | `build-strains` | Compute `data/strains.parquet` |
| Data | `build-difficulties` | Compute stars and SS pp for every mod combination and build `difficulties.safetensors` per mode |
| Model | `pretrain` | Pretrain a base run |
| Model | `embed` | Embed unindexed maps into a run's `embeddings.parquet` |
| Model | `adapt` | Train collection adapter into a new run |
| Model | `distill` | Prune and distill a run into a smaller student run |
| Model | `build-labels` | Train the play-group label head (`std`) |
| Release | `build-search` | Build `search.bin` per mode |
| Release | `publish` | Upload run and beatmap catalog to Hugging Face under a tag |
| Release | `deploy` | Deploy a published tag to the server |
| Eval | `evaluate` | Retrieval and probe benchmarks |
| Eval | `mine` | Export disagreement neighbors between two runs to `mined.csv` |

## Data & run layout

- `data/beatmaps/{00-99}/{id}.osu.zst`: raw beatmaps
- `data/features/{mode}_features.bin`: extracted features (schema in [`core/modes.py`](../core/modes.py), only rebuild with `build-features` when feature definitions change)
- `runs/<name>/{std,taiko,catch,mania}/`: `config.json`, `model.safetensors`, `embeddings.parquet`, `difficulties.safetensors`, `search.bin`
- `configs/`: base training configs (`configs/local*.yaml` is gitignored)

## Releases

```sh
uv run update v18-mini
uv run publish v18-mini --tag v18-mini
uv run deploy -v v18-mini
```

`deploy` adds the outgoing containers' logs to `backups/server.log.gz` on the server, which keeps the newest 100 MB of text.

## Credentials

| Consumer | `.env` keys |
| --- | --- |
| osu! API | `OSU_CLIENT_ID`, `OSU_CLIENT_SECRET` |
| Beatconnect | `BEATCONNECT_API_TOKEN` |
| Large osu!stats collections | `osu_session`, `osu_stats_session`, `session_data`, `xsrf_token` |
| `publish` | `HF_TOKEN` |
| `deploy` | `DEPLOY_SSH_TARGET`, `DEPLOY_REMOTE_ROOT` |
