# AGENTS.md — AI Coding Agent Contract for `4words`

This file defines the repo structure, exact commands, and hard invariants for any AI coding agent working on `4words` (`v0.2-alpha`). Read this before modifying core math, wordlists, neural tables, or binary formats.

## Repository Map

```text
src/core/                 Pure ES modules (ZERO external deps; Node 22+ & browser compatible)
  grid.js                 Stage 1: WGS84 4m x 4m zoned latitude-band grid + Haversine
  mask.js                 Stage 2: 3-tier (Populated <=30km+Urban / Rural 30..75km / Wilderness) RLE mask reader (FWMK v3)
  feistel.js              Stage 3: 8-round unbalanced SipHash-2-4 cycle-walking Feistel (dynamic capacities from FWPK)
  packer.js               Stage 4: Exact O(log N) 3-tier, 4-template (POS-disjoint) 3-bit Neural + Imagery DP packer (FWPK v1)
  overrides.js            Genesis Override Table (uint48 binary FWOV v1, Case A & B)
  codec.js                End-to-end FourWordsCodec (encode / decode / decodeTuple / classifyToken / randomInTier)
  parser.js               Stage 5: spoken-article stripping, 4-template transposition repair, Damerau-Levenshtein-1 & 1-phoneme ARPAbet recovery
src/eval/                 Zero-dependency evaluation library
  sentence_metrics.js     Mental Imagery (0-100), Speech Clarity (0-100), clash diagnostics & exact 4-template Top/Bottom 1,000
pipeline/                 Python 3 data curation, mask & offline GPT-2 table builders
  word_filters.py         Orthography, grammar, UK/US parity, global US+UK-RP homophones, safety & medical-suffix bans
  word_scoring.py         Smooth psycholinguistic + mental-imagery (Conc.M / Conc.SD) merit scorer
  semantic_classes.py     v0.2 6-slot semantic blocks & exact boundary constants (synchronized with FWPK header)
  build_lexicon.py        Unified Stage 1 builder -> all 6 disjoint, 0-cross-slot-homophone wordlists + phonemes.tsv
  build_mask.py           Generates data/generated/tier_mask.bin (FWMK v3, 687.5 KB, 283,584 runs, 3 tiers)
  build_neural_tables.py  Offline GPT-2 + visual-caption + PMI + imagery scorer -> data/generated/neural_tables.bin (FWPK v1)
  test_word_filters.py    Python unittest suite for word_filters.py
data/raw/                 Natural Earth 50m/10m GeoJSON, CMUdict, Brysbaert concreteness TSV
data/generated/           Generated 6 wordlists (prep/adv/adj/verb/verb_intr/noun.txt), phonemes.tsv, tier_mask.bin, neural_tables.bin
data/eval/                Locked control groups (habited_control_1000.json, legacy control_group.json), baseline_v01_snapshot.json, GPT-2 Top/Control/Bottom benchmarks
public/                   Mobile-native PWA map UI (index.html, style.css, app.js, tiles.js, manifest.webmanifest, icon.svg)
foundation/               Static 4words.foundation landing site
functions/api/search.js   Cloudflare Pages Function: edge-cached Photon -> Nominatim failsafe geocoder
scripts/
  build-static.mjs              Builds dist/codes & dist/foundation with automatic SHA-256 cache-busting hashes
  build_habited_control_group.mjs  Generates locked 1,000-grid Tier 1A + 1,000-grid Tier 1B control groups
  eval_habited_sentences.py     Offline GPT-2 fluency + visual-caption depictability benchmark (Top/Control/Rural/Bottom 1,000)
server.js                 Zero-dependency Node 22 local HTTP server (clean SPA routes + search proxy)
tests/                    Node built-in test runner suite (41 tests across 9 files)
docs/                     SPEC.md, DECISIONS.md, EXPERIMENTS.md, WORDLIST_POLICY.md, DEPLOYMENT.md
```

## Exact Commands

```bash
# Run all JavaScript tests (41 tests; note: tests/server.test.js binds 127.0.0.1)
npm test

# Run all socket-free core + Mental Imagery + Speech + Sentence Quality tests (40 tests)
node --test tests/datasets.test.js tests/wordlists.test.js tests/grid.test.js tests/mask.test.js tests/feistel_packer_overrides.test.js tests/codec_parser.test.js tests/failsafes.test.js tests/sentence_quality.test.js

# Run Mental Imagery, Speech Clarity & Top/Control/Bottom 1,000 suite only (5 tests)
npm run test:sentences

# Run Python word-filter tests (5 tests)
python3 -m unittest discover -s pipeline -p "test_*.py"

# Rebuild all 6 wordlists + phonemes.tsv (unified global cross-slot homophone scrub)
python3 pipeline/build_lexicon.py

# Rebuild 3-tier spatial mask (data/generated/tier_mask.bin, FWMK v3)
python3 pipeline/build_mask.py

# Rebuild precomputed 3-bit Neural + Imagery DP tables (requires torch + transformers + local gpt2)
/Users/j/code/paint-outline/.venv/bin/python pipeline/build_neural_tables.py

# Rebuild locked Tier 1A / Tier 1B control groups & full offline GPT-2 benchmark
npm run build:control:habited
npm run eval:sentences

# Build production static bundles (dist/codes & dist/foundation)
npm run build

# Start local map server (default http://127.0.0.1:3456)
npm start

# Deploy main app & foundation site to Cloudflare Pages (run from repo root so functions/api/search.js bundles!)
npx wrangler pages deploy dist/codes --project-name=4words-map --branch=main
npx wrangler pages deploy dist/foundation --project-name=4words-foundation --branch=main
```

## Non-Negotiable Invariants

Never break any of the following without updating `docs/SPEC.md`, `docs/DECISIONS.md`, and the corresponding tests:

1. **Exact Grid Constants**: `N_LAT = 5,000,983`, `ZONE_ROWS = 4,096` (constant `N_LON` per 16.4 km zone so maps render straight square grids), `TILE_SIZE = 1,024`, exact global total `31,932,662,014,442n` cells. `src/core/grid.js` and `pipeline/build_mask.py` MUST compute identical `N_LON(row)`.
2. **3-Tier C1 Geography (`FWMK` v3)**:
   - Tier 1 (Populated & Visited `≤ 30 km` + Urban + 4 km coast): `1,134,093,664,256n` cells `<= packer.tierCapacities[1]` (`+105B` Genesis surplus).
   - Tier 2 (Rural Habited `30..75 km`): `2,553,118,100,480n` cells `<= packer.tierCapacities[2]` (`+155B` surplus).
   - Tier 3 (Wilderness & Oceans): `28,245,450,249,706n` cells `<= packer.tierCapacities[3]`.
   - Do NOT drop rural areas out of Habited (`≤ 75 km` still receives Tier 1A or Tier 1B concrete guardrailed phrases).
3. **Exact 6-Slot Wordlist Sizes, Global Disjointness & Zero Cross-Slot Homophones**:
   - `prep.txt = 26`, `adv.txt = 84`, `adj.txt = 600` (100% curated safe visual/sensory/mood/taste lists; zero raw Brysbaert adjective sweep), `verb.txt = 600` (`100` strictly spatial/optical `V_PHYS` / `380` `V_AGENT` / `120` T3), `verb_intr.txt = 180`, `noun.txt = 8,800` (`300` Anim / `180` Force-Veh / `360` Food-Plant / `3,460` T1A_Obj / `3,200` T1B_Obj / `1,300` T3).
   - All 6 lists MUST be pairwise disjoint (`∅` intersection) with **ZERO** US ARPAbet or UK-RP coda-R homophone collisions *within or across* all 6 slots!
   - `NeuralFourTemplatePacker` asserts exact bit-for-bit capacity parity against Python's `FWPK` v1 header at load time.
4. **Strict Bijection, Zero Repetition & Zero Inanimate-Agentive Weirdness**: `decode(encode(grid_id)) === grid_id`, `N1 !== N2` across 100% of T1/T2/T4 addresses, Royal Order `a1 < aR1 <= a2` for T3, `0.0%` inanimate-agentive clashes in Tier 1A, and `TOTAL_PHRASES === 33,125,043,600,000n`.
5. **Zero External Runtime Dependencies**: Keep `src/core/*`, `src/eval/*`, and `server.js` dependency-free Node 22 / browser ES modules.
6. **Strict Safety By Construction**: No humans/roles, body parts/sexual organs, weapons/violence, porn/adult tags, medical/surgical procedures (`*ostomy`, `*ectomy`, `*oscopy`, `*plasty`, etc.), drugs, brands, profanity, slurs, or UK/US divergent spellings. Any newly spotted leak goes into `pipeline/word_filters.py` + `tests/wordlists.test.js`.
7. **Preserve Evaluation Baselines**: Never overwrite `data/eval/control_group.json` (v0.1 historical archive) or `data/eval/baseline_v01_snapshot.json` (locked v0.1 Before-vs-After comparison baseline).

## Known Gotchas

- **Deploy from repo root**: Always run `npx wrangler pages deploy dist/codes ...` from `/Users/j/code/fourwords` so Cloudflare Pages auto-bundles `functions/api/search.js`.
- **Automatic cache busting**: Always run `npm run build` before deploying — `scripts/build-static.mjs` stamps SHA-256 content hashes onto `style.css`, `app.js`, `/core/*.js` imports, and `DATA_VERSION` for all 9 files in `/data/*`.
- **Raw GPT-2 pair cache**: `pipeline/build_neural_tables.py` caches raw GPT-2 float32 score matrices in `data/cache/` (gitignored) keyed by wordlist SHA-256, making threshold/quantization re-runs take ~5 seconds.
- **`/api/illustrate` is an opt-in experimental test**: Do not auto-invoke it on map clicks.
- **Basemaps must be keyless**: Do not default to CARTO (`basemaps.cartocdn.com` stamps `API KEY REQUIRED`).
