# AGENTS.md — AI Coding Agent Contract for `4words`

This file defines the repo structure, exact commands, and hard invariants for any AI coding agent working on `4words` (`v0.3-alpha`). Read this before modifying core math, wordlists, neural tables, or binary formats.

## Repository Map

```text
src/core/                 Pure ES modules (ZERO external deps; Node 22+ & browser compatible)
  grid.js                 Stage 1: WGS84 4m x 4m zoned latitude-band grid + Haversine
  mask.js                 Stage 2: 4-tier sharp 2 km RLE mask reader (FWMK v4, TILE_SIZE = 512)
  feistel.js              Stage 3: 8-round unbalanced SipHash-2-4 cycle-walking Feistel (dynamic capacities from FWPK v2)
  packer.js               Stage 4: Exact O(log N) 4-tier, 5-template (adverb-free storybook) 4-bit Neural + Imagery DP packer (FWPK v2)
  overrides.js            Genesis Override Table (uint48 binary FWOV v1, Case A & B)
  codec.js                End-to-end FourWordsCodec (encode / decode / decodeTuple / classifyToken / randomInTier)
  parser.js               Stage 5: spoken-article stripping, 5-template transposition repair, Damerau-Levenshtein-1 & 1-phoneme ARPAbet recovery
src/eval/                 Zero-dependency evaluation library
  sentence_metrics.js     Mental Imagery (0-100), Speech Clarity (0-100), clash diagnostics & exact 5-template Top/Bottom 1,000
src/directions.js         Keyless FOSSGIS OSM-DE -> OSRM failover router + 1-click Google Maps deep link builder
src/illustrate.js         Shared free iconic cartoon generator (CF Workers AI -> HF Spaces -> Pollinations -> Dynamic AI Horde)
src/search_failsafe.js    Keyless Photon -> Nominatim failover geocoder
pipeline/                 Python 3 data curation, spatial audit, mask & offline GPT-2 table builders
  word_filters.py         Orthography, grammar, UK/US parity, global US+UK-RP homophones, safety & medical-suffix bans
  word_scoring.py         Smooth psycholinguistic + mental-imagery (Conc.M / Conc.SD) merit scorer
  semantic_classes.py     v0.3 5-slot semantic blocks & exact boundary constants (synchronized with FWPK v2 header)
  english_prevalence.py   Country-level L1+L2 English prevalence & Anglosphere core definitions
  build_animals_lexicon.py 4-dataset 10yo animal pipeline (WordNet animal.n.01 + SUBTLEX-UK CBBC/CBeebies + Kuperman AoA + Brysbaert 2019 Prevalence) -> data/generated/animals_scored.tsv
  build_verbs_lexicon.py  6-dataset + 4-axis GPT-2 10yo concrete verb pipeline (WordNet data.verb + SUBTLEX-UK CBBC/CBeebies + Kuperman AoA + Brysbaert 2019/2014 + Lancaster Sensorimotor + GPT-2 prober) -> data/generated/verbs_scored.tsv
  build_adjs_lexicon.py   6-dataset + 4-axis GPT-2 expansion-first 10yo adjective pipeline (WordNet index.adj + SUBTLEX-UK CBBC/CBeebies + Kuperman AoA + Brysbaert 2019/2014 + Lancaster Sensorimotor + GPT-2 OSASCOMP Royal Order prober) -> data/generated/adjs_scored.tsv
  build_nouns_lexicon.py  6-dataset + WordNet 26-supersense + 4-axis GPT-2 concrete noun pipeline (N_FORCE / N_FOOD / N_OBJ, incl. iconic storybook mass nouns) -> data/generated/nouns_scored.tsv
  build_lexicon.py        Unified builder -> all 5 disjoint, 0-cross-slot-homophone wordlists + phonemes.tsv (no adv.txt)
  build_mask.py           Generates data/generated/tier_mask.bin (FWMK v4, 3.54 MB raw / 1.43 MB gz, 4 tiers, 2 km tiles)
  spatial_eval.py         1,000-random-per-tier spatial audit + exact 2.02M-hex global population & landmark recall matrix
  experiment_masks.py     Spatial mask candidate comparator (archived benchmark results in data/eval/spatial_mask_experiments.json)
  build_neural_tables.py  Offline GPT-2 chain-rule fluency + visual-caption + imagery scorer -> data/generated/neural_tables.bin (FWPK v2)
  test_word_filters.py    Python unittest suite for word_filters.py
data/raw/                 Natural Earth 50m/10m GeoJSON, CMUdict, Brysbaert concreteness TSV
data/cache/               Gitignored local caches (GPT-2 pair/unigram `.npz` + `spatial/` Kontur H3 r6, GeoNames cities500, NE 10m)
data/generated/           Generated 5 wordlists (prep/adj/verb/verb_intr/noun.txt), phonemes.tsv, tier_mask.bin, neural_tables.bin
data/eval/                Locked control groups (habited_control_1000.json, legacy control_group.json), baseline_v01_snapshot.json, spatial & GPT-2 benchmarks
public/                   Mobile-native PWA map UI (index.html, style.css, app.js, tiles.js, offline_places.js, manifest.webmanifest, icon.svg)
foundation/               Static 4words.foundation landing site
functions/api/            Cloudflare Pages Functions: edge-cached search.js, route.js, & illustrate.js (Workers AI + failover)
e2e/                      Playwright desktop + mobile (375x667 SE & 412x915 modern) browser regression suite
scripts/
  build-static.mjs              Builds dist/codes & dist/foundation with automatic SHA-256 cache-busting hashes
  build_habited_control_group.mjs  Generates locked 1,000-grid Tier 1 Prime + Tier 2 Urban + Tier 3 Rural control groups
  eval_habited_sentences.py     Offline GPT-2 fluency + visual-caption depictability benchmark (Top/Control/Urban/Rural/Bottom 1,000)
server.js                 Zero-dependency Node 22 local HTTP server (clean SPA routes + search/route proxy)
tests/                    Node built-in test runner suite (48 tests across 10 files)
docs/                     SPEC.md, DECISIONS.md, EXPERIMENTS.md, WORDLIST_POLICY.md, DEPLOYMENT.md
```

## Exact Commands

```bash
# Run all JavaScript tests (48 tests; note: tests/server.test.js binds 127.0.0.1)
npm test

# Run all socket-free core + Mental Imagery + Speech + Sentence Quality tests (47 tests)
node --test tests/datasets.test.js tests/wordlists.test.js tests/grid.test.js tests/mask.test.js tests/feistel_packer_overrides.test.js tests/codec_parser.test.js tests/failsafes.test.js tests/directions.test.js tests/sentence_quality.test.js

# Run Mental Imagery, Speech Clarity & Top/Control/Bottom 1,000 suite only (5 tests)
npm run test:sentences

# Run Playwright cross-viewport browser E2E suite (12 tests: desktop, mobile-se, mobile-modern)
npm run test:e2e

# Run Python word-filter tests (5 tests)
python3 -m unittest discover -s pipeline -p "test_*.py"

# Rebuild all 5 wordlists + phonemes.tsv (unified global cross-slot homophone scrub)
python3 pipeline/build_lexicon.py

# Rebuild 4-tier sharp 2 km spatial mask (data/generated/tier_mask.bin, FWMK v4) & run 4,000-point spatial audit
/Users/j/code/paint-outline/.venv/bin/python pipeline/build_mask.py
npm run eval:spatial

# Rebuild precomputed 4-bit Neural + Imagery DP tables (requires torch + transformers + local gpt2)
/Users/j/code/paint-outline/.venv/bin/python pipeline/build_neural_tables.py

# Rebuild locked Tier 1/2/3 control groups & full offline GPT-2 benchmark
npm run build:control:habited
npm run eval:sentences

# Build production static bundles (dist/codes & dist/foundation)
npm run build

# Start local map server (default http://127.0.0.1:3456)
npm start

# Deploy main app & foundation site to Cloudflare Pages (run from repo root so functions/api/*.js bundle!)
npx wrangler pages deploy dist/codes --project-name=4words-map --branch=main
npx wrangler pages deploy dist/foundation --project-name=4words-foundation --branch=main
```

## Non-Negotiable Invariants

Never break any of the following without updating `docs/SPEC.md`, `docs/DECISIONS.md`, and the corresponding tests:

1. **Exact Grid Constants**: `N_LAT = 5,000,983`, `ZONE_ROWS = 4,096` (constant `N_LON` per 16.4 km zone so maps render straight square grids), `TILE_SIZE = 512` (~2.05 km coarse mask tiles, `N_BANDS = 9,768`), exact global total `31,932,662,014,442n` cells. `src/core/grid.js` and `pipeline/build_mask.py` MUST compute identical `N_LON(row)`.
2. **4-Tier Sharp 2 km OSM-Kontur + English-First Geography (`FWMK` v4)**:
   - Tier 1 (`Prime Populated`): `67,699,212,288n` cells `<= packer.tierCapacities[1]` (`70.48B` at `S >= [36,38,40,36,36]`, `+2.78B` Genesis surplus; `<= 2%` empty waste, `90.9%` populated).
   - Tier 2 (`Global Urban & Towns`): `587,746,770,944n` cells `<= packer.tierCapacities[2]` (`617.35B`).
   - Tier 3 (`Rural Habited`): `1,291,707,482,112n` cells `<= packer.tierCapacities[3]` (`1.41T`).
   - Tier 4 (`Wilderness & Oceans`): `29,985,508,549,098n` cells `<= packer.tierCapacities[4]` (`53.54T`; Mongolia steppe `47.49853, 101.31074` MUST be Tier 4).
3. **Exact 5-Slot Adverb-Free Wordlist Sizes, Global Disjointness & Zero Cross-Slot Homophones (`100%` 10yo-verified across ALL 5 Tier 1 Prime slots)**:
   - `prep.txt = 26` (`[0..22]` singular-grammatical Prime incl. `upon`; `[23..25]` `amid/among/between` demoted out of Tier 1), **NO `adv.txt`**, `adj.txt = 600` (`205` R1_UNIV [`175` Prime] / `65` R1_MOOD [`55` Prime] / `175` R2_UNIV [`145` Prime] / `35` R2_TASTE [`30` Prime] → `480` scored core, `405` 10yo-verified Prime from `adjs_scored.tsv` / `120` T4), `verb.txt = 600` (`80` 10yo-verified `V_PHYS` / `360` `V_AGENT` [`280` 10yo-verified Prime] / `160` T4 from `verbs_scored.tsv`), `verb_intr.txt = 180` (`150` 10yo-verified Prime from `verbs_scored.tsv`), `noun.txt = 8,600` (`345` 10yo-verified Anim from `animals_scored.tsv` / `135` 10yo-verified active Force-Veh -> `N_AGENT_END = 480` / `345` 10yo-verified Food-Plant -> `N_FOOD_END = 825` / `1,475` 10yo-verified concrete objects -> `N_T1_PRIME = 2,300` from `nouns_scored.tsv` / `N_T2_URBAN = 3,600` / `N_T3_RURAL = 5,200` scored core / `3,400` T4 tail).
   - All 5 lists MUST be pairwise disjoint (`∅` intersection) with **ZERO** US ARPAbet or UK-RP coda-R homophone collisions *within or across* all 5 slots!
   - `NeuralStorybookPacker` asserts exact bit-for-bit capacity parity against Python's `FWPK` v2 header at load time.
4. **Strict Bijection, Zero Repetition & Strict Prime Tier-Gating**: `decode(encode(grid_id)) === grid_id`, `N1 !== N2` across 100% of T1/T2/T4/T5 addresses, Royal Order `a1 < aR1 <= a2` for T3, `0.0%` inanimate verb subjects and `0.0%` plural-prep clashes in Tier 1 Prime, and `TOTAL_PHRASES === 55,640,063,280,000n`.
5. **Zero External Runtime Dependencies**: Keep `src/core/*`, `src/eval/*`, `src/directions.js`, `src/search_failsafe.js`, `functions/api/*`, and `server.js` dependency-free Node 22 / browser ES modules (`@playwright/test` is `devDependency` only).
6. **Strict Safety By Construction**: No humans/roles, body parts/sexual organs, gross/violent verbs, weapons/violence, porn/adult tags, medical/surgical procedures (`*ostomy`, `*ectomy`, `*oscopy`, `*plasty`, etc.), drugs, brands, profanity, slurs, or UK/US divergent spellings. Any newly spotted leak goes into `pipeline/word_filters.py` + `tests/wordlists.test.js`.
7. **Preserve Evaluation Baselines**: Never overwrite `data/eval/control_group.json` (v0.1 historical archive), `data/eval/baseline_v01_snapshot.json` (v0.1 baseline), or `data/eval/spatial_audit_v02_baseline.json` (v0.2 spatial baseline).

## Known Gotchas

- **Deploy from repo root**: Always run `npx wrangler pages deploy dist/codes ...` from `/Users/j/code/fourwords` so Cloudflare Pages auto-bundles `functions/api/search.js`, `functions/api/route.js`, and `functions/api/illustrate.js` (along with the `[ai] binding = "AI"` in `wrangler.toml`).
- **Automatic cache busting**: Always run `npm run build` before deploying — `scripts/build-static.mjs` stamps SHA-256 content hashes onto `style.css`, `app.js`, `/core/*.js` imports, and `DATA_VERSION` for all 8 files in `/data/*`.
- **Raw GPT-2 pair & unigram cache**: `pipeline/build_neural_tables.py` caches raw GPT-2 float32 score matrices and unigram vectors in `data/cache/` (gitignored) keyed by wordlist SHA-256, making threshold/quantization/guardrail re-runs take **~1.8 seconds**.
- **`/api/illustrate` is strictly on-demand**: Never auto-invoke it on map clicks; users trigger it via the **Cartoon** button and the cartoon renders to the right of the 4 words main section (30-day Cloudflare Edge Cache + session LRU cache).
- **Basemaps must be keyless**: Do not default to CARTO (`basemaps.cartocdn.com` stamps `API KEY REQUIRED`).
