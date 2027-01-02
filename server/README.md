# BoBERT server

The API behind the site, plus the in-game chat bot. When someone searches a map that isn't in the index yet, the API embeds it and calculates its stars and pp.

```sh
docker compose up --build api
```

It runs at `http://127.0.0.1:8008`, with every endpoint listed at `/api/docs`.

The same image runs the bot ([`bot.py`](bot.py)), which answers `/np` and `!r` in osu! chat. In production, [`compose.prod.yaml`](../compose.prod.yaml) adds memory limits and the Cloudflare tunnel.

## Settings

| Variable | What it's for |
| --- | --- |
| `OSU_CLIENT_ID`, `OSU_CLIENT_SECRET` | osu! login and API |
| `OSU_REDIRECT_URI` | `https://<site>/api/auth/callback` |
| `SESSION_SECRET` | Signs the login cookie |
| `MIRROR_CONTACT` | How beatmap mirrors can reach you, like a Discord name. Sent with every download |
| `BEATCONNECT_API_TOKEN` | Optional: also download from Beatconnect |
| `OSU_IRC_USERNAME`, `OSU_IRC_PASSWORD` | The bot's osu! account |
| `DEV_USERNAME` | Local only: log in as this player without osu! login |
