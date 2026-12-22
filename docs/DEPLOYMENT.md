# Deploying `4words.app` & `4words.foundation` (Cloudflare Pages)

`4words` is architected so **the entire geo-addressing engine runs 100% client-side in the browser** (`7.10 MB` raw offline data payload including 3-bit neural compatibility tables and CMUdict phonemes, `~3.4 MB` gzipped / `~3.0 MB` brotli compressed, cached aggressively at the edge and in browser cache). Hosting both domains on **Cloudflare Pages** gives unlimited free static bandwidth, automatic DDoS mitigation, native SPA clean URLs (`https://4words.app/word1.word2.word3.word4`, zero Worker invocations), and `$0/mo` baseline cost — even under a Hacker News / Reddit front-page traffic spike.

---

## 1. Build & Automatic Content-Hash Cache Busting

[`scripts/build-static.mjs`](../scripts/build-static.mjs) compiles `dist/codes/` (`4words.app`) and `dist/foundation/` (`4words.foundation`) in `< 1s` and automatically eliminates stale browser/CDN cache issues across deploys by:

- Stamping SHA-256 content hashes onto `style.css?v=...`, `app.js?v=...`, all `/core/*.js?v=...` ES module imports, and `DATA_VERSION` (`?v=...`) for `/data/*` (`prep.txt`, `adv.txt`, `adj.txt`, `verb.txt`, `verb_intr.txt`, `noun.txt`, `phonemes.tsv`, `tier_mask.bin`, `neural_tables.bin`).
- Emitting `dist/codes/_headers` with `Cache-Control: public, max-age=0, must-revalidate` on HTML entrypoints and `immutable` caching on hashed assets.

```bash
npm run build
```

---

## 2. Deploy `4words.app` (Main Interactive Map)

Deploy directly via Wrangler CLI (**always run from the repository root** so Cloudflare Pages automatically detects and bundles [`functions/api/search.js`](../functions/api/search.js)):

```bash
npm run build
npx wrangler pages deploy dist/codes --project-name=4words-map --branch=main
```

Or connect via **Cloudflare Dashboard → Workers & Pages → Create → Pages → Connect to Git**:
- **Project name**: `4words-map`
- **Build command**: `npm run build`
- **Build output directory**: `dist/codes`
- **Custom domain**: `4words.app`

*(Note: Keep `data/generated/` committed so Cloudflare Pages builds in ~3 seconds with zero Python step needed.)*

---

## 3. Deploy `4words.foundation` (Foundation Site)

```bash
npm run build
npx wrangler pages deploy dist/foundation --project-name=4words-foundation --branch=main
```

Or connect a second Cloudflare Pages project to the same repo with:
- **Project name**: `4words-foundation`
- **Build command**: `npm run build`
- **Build output directory**: `dist/foundation`
- **Custom domain**: `4words.foundation`

---

## 4. Built-In Failsafes (How It Survives a Traffic Spike)

| Subsystem | Primary | Automatic Failsafe(s) | Cost under 1M visitors |
|---|---|---|---|
| **4words encode / decode / 4m grid** | Browser JS (`/core/*` + `/data/*`, edge cached) | 100% offline — cannot crash | `$0` |
| **Clean path URLs (`/a.b.c.d`)** | Cloudflare Pages native SPA fallback (`index.html`) | Zero Worker invocations; legacy `/#a.b.c.d` links redirect cleanly | `$0` |
| **Map Tiles** ([`public/tiles.js`](../public/tiles.js)) | **OpenFreeMap Liberty** (vector, keyless) | Auto-switches on timeout or `≥ 4` errors: **OpenFreeMap Bright** → **OSM Raster** → **Esri Street** | `$0` |
| **Place Search** ([`functions/api/search.js`](../functions/api/search.js)) | **Cloudflare Edge Cache (24h)** → **Komoot Photon** | Auto-failover to **OSM Nominatim** → client-side **offline landmarks**; explicit dotted `a.b.c.d` queries never hit external geocoders | `$0` free tier (`$5/mo` for 10M Worker reqs) |
| **Iconic Cartoons** ([`functions/api/illustrate.js`](../functions/api/illustrate.js)) | **Cloudflare Edge Cache (30d)** → **Workers AI** (`[ai]` binding: `flux-2-klein-4b` → `flux-1-schnell`, `10,000` free Neurons/day) | Circuit-broken auto-failover to **HF Gradio Spaces** (`Z-Image-Turbo`, `FLUX.1-schnell`, `FLUX.2-klein-4B`) → **Pollinations** → **Dynamic AI Horde**; strictly on-demand + session LRU cache | `$0` free tier (hard-caps at daily Neurons) |

### Optional Upgrade: Self-Hosted Protomaps Tiles on Cloudflare R2 (`~$1.50/mo`)

If `4words.app` grows huge and you want 100% independence from every third-party tile server:
1. Upload a global planet `.pmtiles` archive (~100 GB) to a public **Cloudflare R2** bucket (`$0.015/GB` storage, **`$0` egress bandwidth**).
2. Point `window.FOURWORD_CONFIG = { pmtilesStyleUrl: 'https://tiles.4words.app/style.json' }` before loading `/app.js` — [`public/tiles.js`](../public/tiles.js) automatically prioritizes it as Provider #0 while keeping OpenFreeMap / OSM / Esri as live backups.
