# BoBERT web

The site, built with React and Vite.

```sh
bun install
bun run dev
```

It expects the API on port 8008. If you change the API's responses, run `bun run generate:api` to update the types.

## Deploy

Pushing to `master` builds and deploys the site on Cloudflare Pages. If the API changed too, deploy that first.

Requests to `/api` go through a small Cloudflare Worker in `gateway/`, which handles rate limits. To deploy it, copy `gateway/wrangler.example.jsonc` to `gateway/wrangler.jsonc`, fill in the IDs and run `bun run deploy` in `gateway/`.
