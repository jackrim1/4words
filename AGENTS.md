# AGENTS.md — AI Coding Agent Contract for `4words`

This file defines the repo structure, exact commands, and hard invariants for any AI coding agent working on `4words`. Read this before modifying core math, wordlists, or binary formats.

## Repository Map

```text
src/core/                 Pure ES modules (ZERO external deps; Node & browser compatible)
  grid.js                 Stage 1: WGS84 4m x 4m zoned latitude-band grid + Haversine
  mask.js                 Stage 2: 2-tier (Habited <=75km / Non-inhabited) RLE binary mask reader (FWMK v2)
  feistel.js              Stage 3: 8-round unbalanced SipHash-2-4 cycle-walking Feistel (b=42 / b=45)
  packer.js               Stage 4: 0-KB 8,112-box Top-Score Simplex + Light Option A Typed Grammar packer
  overrides.js            Genesis Override Table (uint48 binary FWOV v1, Case A & B)
  codec.js                End-to-end FourWordsCodec (encode / decode / randomInTier)
  parser.js               Stage 5: normalization, transposition repair, Damerau-Levenshtein-1 recovery
pipeline/                 Python 3 data curation & mask builders (stdlib + numpy)
  word_filters.py         Orthography, grammar, UK/US parity, CMUdict+RP homophones, safety bans
  word_scoring.py         Smooth psycholinguistic merit scorer (Brysbaert + CMUdict brevity, verb_brys_lookup)
  semantic_classes.py     Light Option A semantic sets & exact fixed block boundary constants (mirrored in packer.js)
  build_adjs.py           Generates data/generated/adj.txt (750: 552 Univ / 123 Mood / 25 Taste / 50 T2)
  build_verbs.py          Generates data/generated/verb.txt (600: 366 Gen / 154 Sent / 80 T2; 545 -ed + 55 irreg)
  build_animals.py        Generates data/generated/animals.txt (500 recognizable animals)
  build_nouns.py          Generates data/generated/noun.txt (8,500 Brysbaert: 350 Anim / 340 Food / 3560 Other / 4250 T2)
  build_mask.py           Generates data/generated/tier_mask.bin (FWMK v2, 388.1 KB, 149,824 runs, <=75km Habited)
  test_word_filters.py    Python unittest suite for word_filters.py
data/raw/                 Natural Earth 50m/10m GeoJSON, CMUdict, Brysbaert concreteness TSV
data/generated/           Generated wordlists (adj/verb/animals/noun.txt) & tier_mask.bin
data/eval/                Locked 2,000-grid Control Group (control_group.json) + experimental benchmarks
public/                   Mobile-native PWA map UI (index.html, style.css, app.js, tiles.js, manifest.webmanifest, icon.svg)
foundation/               Static 4words.foundation landing site
functions/api/search.js   Cloudflare Pages Function: edge-cached Photon -> Nominatim failsafe geocoder
scripts/build-static.mjs  Builds dist/codes & dist/foundation with automatic SHA-256 cache-busting hashes
server.js                 Zero-dependency Node 22 local HTTP server (clean SPA routes + search proxy)
tests/                    Node built-in test runner suite (35 tests across 8 files)
docs/                     SPEC.md, DECISIONS.md, EXPERIMENTS.md, WORDLIST_POLICY.md, DEPLOYMENT.md
```

## Exact Commands

```bash
# Run all JavaScript tests (35 tests; note: tests/server.test.js binds 127.0.0.1)
npm test

# Run core tests without binding a local socket (34 tests)
node --test tests/datasets.test.js tests/wordlists.test.js tests/grid.test.js tests/mask.test.js tests/feistel_packer_overrides.test.js tests/codec_parser.test.js tests/failsafes.test.js

# Run Python word-filter tests (5 tests)
python3 -m unittest discover -s pipeline -p "test_*.py"

# Rebuild all wordlists (MUST run in this order to preserve cross-slot disjointness!)
python3 pipeline/build_adjs.py
python3 pipeline/build_verbs.py
python3 pipeline/build_nouns.py

# Rebuild 2-tier Habited (<= 75 km) spatial mask (data/generated/tier_mask.bin)
python3 pipeline/build_mask.py

# Build production static bundles (dist/codes & dist/foundation)
npm run build

# Start local map server (default http://127.0.0.1:3456)
npm start

# Deploy main app to Cloudflare Pages (run from repo root so functions/api/search.js bundles!)
npx wrangler pages deploy dist/codes --project-name=4words-map --branch=main
```

## Non-Negotiable Invariants

Never break any of the following without updating `docs/SPEC.md`, `docs/DECISIONS.md`, and the corresponding tests:

1. **Exact Grid Constants**: `N_LAT = 5,000,983`, `ZONE_ROWS = 4,096` (constant `N_LON` per 16.4 km zone so maps render straight square grids), `TILE_SIZE = 1,024`, exact global total `31,932,662,014,442n` cells. `src/core/grid.js` and `pipeline/build_mask.py` MUST compute identical `N_LON(row)`.
2. **2-Tier Habited (`≤ 75 km`) Geography (No City-Only Split)**: Tier 1 = Habited land + 4 km coast within `75 km` of Natural Earth 10m settlements (`3,684,358,589,440n` cells `<= 3,863,539,638,880n` capacity), Tier 2 = Non-inhabited wilderness & oceans (`28,248,303,425,002n` cells `<= 28,645,135,361,120n` capacity). Do NOT re-introduce a city-only Tier 1 (see ADR-003 & ADR-009).
3. **Exact Wordlist Sizes, Semantic Blocks & Disjointness**:
   - `adj.txt = 750` (`552` Univ / `123` Mood / `25` Taste / `50` T2)
   - `verb.txt = 600` (`366` Gen / `154` Sent / `80` T2; `545` `-ed` + `55` whitelisted irregulars)
   - `noun.txt = 8,500` (`350` Anim / `340` Food / `3,560` Other / `4,250` T2 — 100% Brysbaert, zero `web2`)
   - Block constants in `pipeline/semantic_classes.py` and `src/core/packer.js` MUST stay synchronized.
   - `Set(Adj)`, `Set(Noun)`, and `Set(Verb)` MUST be pairwise disjoint (`∅` intersection) with zero CMUdict/UK-RP homophones per slot.
4. **Strict Bijection, Zero Repetition & Zero Semantic Clashes**: `decode(encode(grid_id)) === grid_id`, `N1 !== N2` across 100% of addresses, and `isHabitedSimplexValid` holds for 100% of Tier 1 Habited phrases (`TOTAL_PHRASES === 32,508,675,000,000n`).
5. **Zero External Runtime Dependencies**: Keep `src/core/*` and `server.js` dependency-free Node 22 / browser ES modules.
6. **Strict Safety By Construction**: No humans/roles, body parts/sexual organs, weapons/violence, porn/adult tags, medical/drug terms, profanity, slurs, or UK/US divergent spellings. Any newly spotted leak goes into `pipeline/word_filters.py` + `tests/wordlists.test.js` regression test.

## Known Gotchas

- **Deploy from repo root**: Always run `npx wrangler pages deploy dist/codes ...` from `/Users/j/code/fourwords` so Cloudflare Pages auto-bundles `functions/api/search.js`.
- **Automatic cache busting**: Always run `npm run build` before deploying — `scripts/build-static.mjs` stamps SHA-256 content hashes onto `style.css`, `app.js`, `/core/*.js` imports, and `DATA_VERSION` for `/data/*`.
- **`/api/illustrate` is an opt-in experimental test**: Do not auto-invoke it on map clicks.
- **Basemaps must be keyless**: Do not default to CARTO (`basemaps.cartocdn.com` stamps `API KEY REQUIRED`).
- **Wordlist rebuild order**: `build_verbs.py` reads `adj.txt`; `build_nouns.py` reads `adj.txt` + `verb.txt` + `animals.txt`.
