# BoBERT scripts

Run any of these with `uv run <command>`. Add `--help` to see the options.

| Command | What it does |
| --- | --- |
| **Data** | |
| `update` | Add the new maps in `data/beatmaps`, drop deleted ones, and rebuild everything the site needs |
| `sync-maps` | Same, but download new and changed maps first |
| `fetch-collections` | Refresh the osu!collector and osu!stats collections |
| `build-features` | Turn stored maps into model inputs |
| `build-strains` | Calculate the difficulty values used in training |
| `build-difficulties` | Calculate stars and pp for every mod combination |
| **Model** | |
| `pretrain` | Train a base model |
| `embed` | Embed maps that don't have an embedding yet |
| `adapt` | Train on collections |
| `distill` | Make a smaller model from a big one |
| `build-labels` | Train the names shown on top play groups |
| **Evaluation** | |
| `evaluate` | Benchmark a run |
| `mine` | List the maps where two runs disagree |
| **Release** | |
| `build-search` | Build the search box's map list |
| `publish` | Upload a run to Hugging Face |
| `deploy` | Put the pushed code, and a published release with `-v`, on the server |

Maps and features live in `data/`, models in `runs/<name>/<mode>/`. `runs/current` points to the one being served.

## Releasing

Push the server code first, because `deploy` pulls it from GitHub. Each release needs a new tag, even if the model didn't change.

```sh
uv run update v18-mini
uv run publish v18-mini --tag v18-mini-2026-12-31
uv run deploy -v v18-mini-2026-12-31
```

If only the server code changed, `mise run deploy:api` deploys it and keeps the current model.

`deploy` puts the old version back if the new one doesn't start. Server logs are kept in `backups/server.log.gz` on the server.

## Keys

These go in `.env`, and you only need the ones for the commands you use.

| For | Keys |
| --- | --- |
| osu! API | `OSU_CLIENT_ID`, `OSU_CLIENT_SECRET` |
| Map downloads | `MIRROR_CONTACT`, how the mirrors can reach you, like a Discord name |
| Beatconnect | `BEATCONNECT_API_TOKEN` |
| Large osu!stats collections | `osu_session`, `osu_stats_session`, `session_data`, `xsrf_token` |
| `publish` | `HF_TOKEN` |
| `deploy` | `DEPLOY_SSH_TARGET`, `DEPLOY_REMOTE_ROOT` |
