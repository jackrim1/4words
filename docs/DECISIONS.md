# Architecture Decision Records (ADRs)

Short records of **why** key design choices were made in `4words` — intended to save future contributors and AI coding agents from re-litigating or accidentally reversing deliberate decisions.

---

## ADR-001: Syntactically Locked 4-Word Phrases Over a 4m × 4m Grid

- **Decision**: Use 4 words over a 4m × 4m grid instead of 3 words over a 3m × 3m grid. *(Initial prototype used `Adj + Noun + Verb(-ing) + Noun`; grammar refined in ADR-007 & ADR-008.)*
- **Why**:
  - 3-word systems at 3m resolution need ~40,000 words per slot, forcing abstract terms, plurals, homophones, and unmemorable triplets.
  - 4 words at 4m resolution (16 m², still tighter than consumer phone GPS accuracy of 4–7m) slashes total vocabulary to **9,850 concrete, familiar words** while forming a single memorable mental scene.
  - Strictly singular nouns + disjoint `Adj / Verb / Noun` wordlists eliminate plural/tense ambiguity and unlock unambiguous automatic word-order repair.

## ADR-002: 4,096-Row (~16.4 km) Zoned `N_LON` Instead of Per-Row `N_LON(r)`

- **Decision**: Compute `N_LON` at the midpoint of every **4,096-row (~16.4 km)** latitude zone rather than recalculating `N_LON(r)` on every individual 4m latitude row.
- **Why**:
  - Recomputing `N_LON(r)` on every 4m row reduces column count by 1–2 cells per row, shifting vertical cell borders by ~2m per row halfway around the globe (staggered brickwork instead of a clean square grid).
  - Holding `N_LON` constant across 4,096-row zones gives **razor-straight 4m × 4m square grids** across entire cities/neighborhoods, adds only **`+0.000027%`** total Earth cells (`31,932,662,014,442` vs `31,932,653,236,267`), keeps cell diagonals `<= 5.67m` across `|lat| <= 75°`, and eliminates the inner per-row loop in `mask.js` (~50× faster rank/select).

## ADR-003: Unified 2-Tier Geography Without City-Only Privilege *(Refined by ADR-009)*

- **Decision**: Do **not** reserve the best phrases exclusively for dense urban polygons at the expense of rural land, trails, farms, parks, and coastlines.
- **Why**:
  - People in cities already have street numbers and postcodes; hikers, rural homes, campsites, beaches, and emergency responders outside cities benefit *most* from memorable geo-addressing.
  - Initially unified all dry land + 4 km coast (`9.413T` cells) into Tier 1; later refined in **ADR-009** to **Habited (`≤ 75 km` from settlements)** vs. **Non-inhabited** so countryside and national parks keep Tier 1 while Antarctica, Sahara, and deep Amazon shift to Tier 2.

## ADR-004: Zero-Dependency ES Module Prototype Before Rust/WASM

- **Decision**: Implement the `v0.1-alpha` reference core and local map server in pure Node 22 / browser ES modules (`BigInt`, zero npm runtime packages) with Python 3 + NumPy offline data pipelines.
- **Why**:
  - Enables instant local iteration, testing (`node --test`), and interactive map exploration without requiring a Rust/WASM toolchain during rapid spec validation.
  - Pure `BigInt` + IEEE-754 `f64` math plus explicit binary formats (`FWMK` v2, `FWOV` v1) serve as an unambiguous executable reference for a future Rust/WASM port.

## ADR-005: Keyless Map Tiles, Failsafe Search & Opt-In Experimental AI Icon

- **Decision**: Use keyless **OpenFreeMap Liberty** (with automatic failover to OpenFreeMap Bright → OpenStreetMap Raster → Esri Street) and **Komoot Photon** (with Cloudflare edge cache + automatic failover to Nominatim → offline landmarks); keep `/api/illustrate` strictly opt-in.
- **Why**:
  - Free-tier vector basemaps like CARTO stamp `API KEY REQUIRED` watermarks, breaking zero-config setup.
  - Keyless automatic failover across multiple free providers keeps `4words.app` resilient under traffic spikes at `$0/mo` baseline cost.

## ADR-006: Zero-Displacement Genesis Overrides Before Immutable `v1.0.0` Freeze

- **Decision**: Support bounded pre-v1.0 custom phrase pinning via a binary-searchable `uint48` override table (`FWOV` v1) drawing from the Tier-1 Habited surplus (`179.2B` cells) or symmetric Tier-2 swaps, followed by a permanent cryptographic freeze at `v1.0.0`.
- **Why**:
  - Enables sustainable open-source funding and landmark pinning without stealing any third party's natural address, while keeping the offline bundle tiny (12 bytes per override entry).

## ADR-007: Past-Tense Mini-Sentences (`N1 + Past Verb + Adj + N2`) Over `-ing` or `-s` *(Refined by ADR-008)*

- **Decision**: Format every 4words phrase as **`Singular Noun + Past Verb + Adjective + Singular Noun`** (e.g., `dog ate full meal`, `cat took warm bath`), reserving `-ed` strictly for Slot 2 Verbs and excluding `-ed` adjectives from Slot 3.
- **Why**:
  - Reads as a complete, finite English mini-sentence without articles (`a`/`the`), improving human recall over participle fragments.
  - Preserves **zero `-s` / zero plurals** across the entire protocol (avoiding 3rd-person `-s` plural-noun illusions like `maps`, `stacks`, `clips` and sibilant `-s` loss over radio).
  - Placing `Adj` between `Verb` and `N2` eliminates past-participle garden-path ambiguity while keeping `Noun / Verb / Adj` 100% disjoint for Stage 5 transposition repair.

## ADR-008: Smooth Psycholinguistic Merit Scoring & 55 Short Irregular Past Verbs

- **Decision**: Replace hard concreteness thresholds and `/usr/share/dict/web2` filler with a **smooth merit scorer** ([`pipeline/word_scoring.py`](../pipeline/word_scoring.py)) combining Brysbaert concreteness (`Conc.M`), recognition (`Percent_known`), spoken frequency (`SUBTLEX`), and CMUdict brevity/syllables, and admit **55 explicitly whitelisted short, unambiguous irregular past verbs** (`found`, `built`, `held`, `made`, `took`, `gave`, `ate`, `wore`, `drove`, `flew`, etc.).
- **Why**:
  - **Controlled A/B failure of hard concreteness cliff (Round 3)**: Gating nouns at `Conc.M >= 3.55` discarded short familiar words and scraped 10–12 char compounds, *dropping* `all ≤ 8 chars` from `64.3%` down to `48.8%`. Smooth merit scoring kept short everyday animate creatures (`dog`, `cat`, `fox`, `owl`) and simple concrete objects at the very top.
  - **Verb stem inflation bug fix**: Naive Brysbaert lookup scored denominal verbs (`sided`, `roofed`, `windowed`, `canned`, `willed`) using their high-frequency noun/modal stems. `verb_brys_lookup()` now requires true verb POS frequency, lifting true-verb rate from `63.3% → 98.2%`.
  - **55 irregular past verbs**: Whitelisting only unambiguous transitive irregulars (strictly excluding present/past homographs like `read/cut/put/set` and noun/adj homographs like `saw/ground/wound/bent/lit/left/felt`, plus CMUdict/UK-RP homophone checks) shortened average verb length and dramatically improved sentence naturalness without hurting parser disjointness.
  - **100% Brysbaert nouns**: Eliminated `/usr/share/dict/web2` archaic gibberish even in Tier 2.

## ADR-009: Habited (`≤ 75 km`) vs. Non-inhabited Geography

- **Decision**: Redefine Tier 1 from *All Dry Land (`9.413T` cells)* to **Habited Earth (`≤ 75 km` of 6,488 Natural Earth 10m settlements with `pop_max ≥ 5,000`, `lat > -60°`, intersected with land + 4 km coast)** (`3.684T` cells), moving oceans plus extreme uninhabited wilderness (Antarctica, Sahara, Rub' al Khali, Greenland interior, deep Amazon, central Outback, far Siberia) to Tier 2 (`28.248T` cells).
- **Why**:
  - Preserves ADR-003's core principle: **all cities, towns, countryside, farms, beaches, and national parks** (London, Ben Nevis, Lake District, Cornwall, Zermatt, rural Kansas, Hokkaido) remain in Tier 1 (`≤ 75 km`).
  - Slashes Tier 1 cell count by **61%** (`9.413T → 3.684T`), allowing Habited addresses to concentrate dramatically into the shortest, most recognizable everyday words (`all ≤ 8 chars` jumped from `44.5% → 83.7%` in control benchmarks) while keeping `tier_mask.bin` compact at `388.1 KB` (`149,824` runs).

## ADR-010: Light Option A Semantic Blocks Over Heavy Classes or GPT-2 Pair Bitmasks

- **Decision**: Partition wordlists into **Light Option A semantic blocks** (`A_UNIV / A_MOOD / A_TASTE`, `V_GEN / V_SENT`, `N_ANIM / N_FOOD / N_OTHER`) enforced directly in the packer (`0 KB` download), rather than Heavy Semantic Classes or an offline GPT-2 individual pair bitmask (`Option B`).
- **Why** (see [`docs/EXPERIMENTS.md`](./EXPERIMENTS.md) for full data):
  - **Heavy Option A** (`152–237` object verbs) cut Pair 1 capacity in half, forcing Habited nouns up to `5,000+` and crashing `all ≤ 8 chars` from `86.9% → 49.7%`.
  - **Option B (GPT-2 7.425M-pair bitmask)** proved a hard combinatorial bound: to reach `3.68T` unique phrases from `N` nouns, average pairs per noun must satisfy `AvgVerbs × AvgAdjs >= 3.68T / N²`. Even at `4,800` nouns, you must keep `~300+` verbs and `~450+` adjs per noun, while adding **`325–740 KB` gzipped** and dropping `all ≤ 8 chars` to `66–69%`.
  - **Light Option A** eliminates **`100%` of glaring category clashes** (mental verbs like `guessed/wanted/loved` on inanimate objects, mood adjs like `sleepy/drowsy` on inanimate objects, taste adjs like `crispy/spicy` on non-foods) at **`0 KB` overhead** while keeping word lengths tight.

## ADR-011: 0-KB Top-Score Simplex Over Rectangular Box Cut

- **Decision**: Subdivide each Light Option A semantic block into rank-derived merit bands (`13 × 6 × 8 × 13 = 8,112` disjoint 4D boxes) and fill Tier 1 (Habited) with every Typed-Grammar-valid box whose additive score **`s(n1) + s(v) + s(a) + s(n2) + animBonus >= 19`** (capped strictly at `N < 6,000` so deep-ocean nouns never enter Habited).
- **Why**:
  - A flat rectangular box weights borderline long words equally with elite short words, allowing 4 mediocre words to land together in Habited (`17.2%` of phrases had `2+` words `≥ 8` chars).
  - The **0-KB Top-Score Simplex** literally fills Habited with the Top `3.864T` highest-scoring phrases: average word length drops `6.25 → 6.05`, `2+ long word` combos fall by **`-37%`** (`17.2% → 10.9%`), Animate subjects jump **`+67%`** (`10.1% → 16.9%`), and everyday spoken words (`SUBTLEX ≥ 50`) rise `59.5% → 66.3%` — all with **0 KB** extra download and `O(1)` packing (`< 0.002 ms`).

## ADR-012: Clean Path URLs (`/a.b.c.d`), Strict Dotted Search, Mobile-Native PWA & Content-Hash Cache Busting

- **Decision**:
  1. Use clean path URLs (`https://4words.app/word1.word2.word3.word4`, redirecting legacy `#` links) via Cloudflare Pages native SPA fallback (`0` Worker invocations).
  2. Treat explicit dot-separated 4-word inputs strictly as 4words grid lookups — never falling through to Photon/Nominatim place search.
  3. Build mobile-first PWA UX (`manifest.webmanifest`, `100dvh`, `viewport-fit=cover`, collapsible bottom sheet, Web Share API, passive auto-geolocation on open).
  4. Automatically stamp SHA-256 content hashes onto `style.css`, `app.js`, `/core/*.js` imports, and `DATA_VERSION` for `/data/*` in [`scripts/build-static.mjs`](../scripts/build-static.mjs), with `Cache-Control: public, max-age=0, must-revalidate` on HTML entrypoints.
- **Why**:
  - Eliminated stale browser/CDN cache bugs where phones showed previously removed words after a deploy.
  - Prevented unmapped 4words queries from returning confusing unrelated street addresses from external geocoders.

---

## ADR-013: Stage 1 Global Cross-Slot Homophone, Curated-Adjective & Medical-Safety Scrub (`v0.2`)

- **Decision**: Replace independent per-slot builders with a unified sequential lexicon builder ([`pipeline/build_lexicon.py`](../pipeline/build_lexicon.py)) sharing a single US ARPAbet + UK RP coda-`R` phonetic reservation table across all 6 slots; eliminate raw Brysbaert adjective sweeps in favor of 100% human-curated visual/sensory/mood/taste pools; and enforce surgical/medical-suffix safety bans (`*ostomy`, `*ectomy`, `*oscopy`, `*plasty`, `*emia`, etc.) plus GPT-2 human-role/brand/abstract audits.
- **Why**:
  - `v0.1` only deduplicated homophones *within* each slot, leaving `7.7%` of Habited addresses with cross-slot speech traps (`new/knew`, `blew/blue`, `plain/plane`, `wood/would`, `knot/not`). Global reservation drops cross-slot homophones to **`0.0%`**.
  - Raw Brysbaert adjective sweeps leaked predicative-only adjectives (`11.5%` clash rate), noun tags (`canopy`, `stagehand`, `billfold`), and unsafe tail terms. Curating all `600` adjectives eliminates `100%` of those leaks even in Tier 3.
  - Prioritizing high Brysbaert `Conc.M`, low `Conc.SD` (inter-rater visual consensus), and 100% CMUdict coverage in Tier 1A boosts concrete visual recall and unlocks exact 1-phoneme speech recovery.

## ADR-014: Strictly POS-Disjoint 4-Template Grammar + 3-Bit Neural & Mental Imagery DP Packer (`Option B`, Supersedes ADR-010/011)

- **Decision**: Relax the strict `0-KB` payload constraint (all grids are deterministic and pre-determined offline) and adopt **4 strictly POS-disjoint visual templates** (`T1 SVO-Adj`, `T2 SVO-Adv`, `T3 Royal-Intr`, `T4 Spatial-Prep`) packed by an exact `O(log N)` **3-bit Neural + Mental Imagery DP** (`neural_tables.bin`, `FWPK` v1, `3.03 MB` gzipped) with hard semantic guardrails (`V_PHYS = 100` strictly spatial/optical verbs for inanimate subjects; `V_AGENT = 380` restricted strictly to Animate & Force/Vehicle subjects; animate/plant-only intransitive verb gates).
- **Why**:
  - `v0.1`'s `0-KB` Simplex still suffered **`52.9%` inanimate-subject + agentive-verb weirdness** (`sponge fed`, `screwdriver soaked`, `toaster built`) because `N1` was inanimate in `83%` of Habited squares.
  - Adding `Spatial-Prep` (`pink.container.over.dumbbell`, Method-of-Loci), `Royal-Intr` (`big.black.bear.fell`), and `SVO-Adv` (`chicken.easily.picked.olive`) alongside strictly spatial/optical `V_PHYS` eliminates inanimate-agentive clashes (**`52.9% → 0.0%`**) while lifting **Mental Imagery from `66.3 → 86.6/100`** (`35.2% → 90.8%` vivid scenes) and cutting GPT-2 median perplexity by **`-41.1%`** (`1,615.7 → 951.0`).
  - Duplicate-order templates (e.g. `Adj N1 V N2` alongside `N1 V Adj N2`) were explicitly rejected because duplicate POS multisets break Stage 5 transposition repair and create word-order recall traps when spoken aloud.

## ADR-015: 3-Tier C1 Geography — Populated (`≤ 30 km` + Urban) / Rural Habited (`30–75 km`) / Wilderness & Oceans (Refines ADR-009)

- **Decision**: Split `v0.1`'s single `3.684T` Habited (`≤ 75 km`) tier into **Tier 1A · Populated & Visited Earth (`≤ 30 km` + NE 50m Urban + 4 km coast: `1.134T` cells)** and **Tier 1B · Rural Habited (`30..75 km`: `2.553T` cells)** in `FWMK` v3 (`tier_mask.bin`, `687.5 KB` raw / `341 KB` gz), keeping **Tier 3 · Wilderness & Oceans** (`28.245T` cells) intact.
- **Why**:
  - Satisfies ADR-010's combinatorial capacity bound without sacrificing rural coverage: tightening Tier 1A to `1.134T` cells gives the 3-bit Neural DP steep selectivity (`T1 >= 9, T2 >= 9, T3 >= 6, T4 >= 6`) over `4,300` ultra-concrete nouns, while every rural park, coastline, and village in `30..75 km` (Lake District, Zermatt, Cornwall, Machu Picchu) still receives guardrailed, zero-inanimate-agentive Tier 1B concrete scenes.

## ADR-016: Stage 5 Spoken-Article Stripping, 1-Phoneme Speech Recovery & Quantitative Mental Imagery Test Suite

- **Decision**: Extend Stage 5 ([`src/core/parser.js`](../src/core/parser.js)) with automatic `"the/a/an"` spoken-article stripping and ARPAbet 1-phoneme edit-distance recovery ([`data/generated/phonemes.tsv`](../data/generated/phonemes.tsv)), and make **Mental Imagery (`0–100`)**, **Speech Clarity (`0–100`)**, **GPT-2 Visual-Caption Depictability (`"A vivid illustration of …"`)**, and **Top-1,000 / Control-1,000 / Bottom-1,000** regression checks first-class tests in [`tests/sentence_quality.test.js`](../tests/sentence_quality.test.js).
- **Why**:
  - Humans naturally speak 4words addresses with articles (`"the big black bear fell"`) and mishear 1-phoneme pairs that are 2 letters apart (`threw` ↔ `drew`, `flew` ↔ `blew`).
  - Testing Mental Imagery quantitatively against locked `v0.1` baselines (`baseline_v01_snapshot.json`) ensures future wordlist or model changes can never silently regress visual vividness or floor quality.


---

## ADR-017: 4-Tier Sharp 2 km OSM-Kontur + English-First Spatial Mask (`FWMK` v4, Supersedes ADR-015)

- **Decision**: Replace `v0.2`'s coarse 30 km city-disk 3-tier mask (`1,134.1B` Tier 1A cells, `33.4%` empty uninhabited waste) with a **4-tier, 2 km resolution (`TILE_SIZE = 512`) `FWMK` v4 mask** ([`pipeline/build_mask.py`](../pipeline/build_mask.py)) fused from **Kontur Population H3 r6** (2.02M hexes combining OpenStreetMap buildings/residential + GHSL + Meta HRSL + MS Buildings across 8.03B humans), **Natural Earth 10m Urban Areas**, **GeoNames `cities500`** (237,848 settlements), and **country-level English prevalence** ([`pipeline/english_prevalence.py`](../pipeline/english_prevalence.py)).
- **Why**:
  - Real-world testing caught `Random populated` landing on empty Mongolian steppe (`47.49853, 101.31074`, `<1/km²`, `supermarket.taped.royal.horn`) because 30 km disks around sparse towns bloated `18.1M km²` into Tier 1.
  - A 1,000-random-per-tier spatial audit ([`pipeline/spatial_eval.py`](../pipeline/spatial_eval.py)) proved `v0.3` shrinks Tier 1 by **16.8×** (`1,134.1B → 67.7B` cells), cuts empty waste by **27.8×** (`33.4% → 1.2%`), raises median population density by **24.9×** (`19.1 → 474.7/km²`), increases English-speaker efficiency by **10.2×** (`101.2M → 1,035.7M` English speakers per 100B cells), preserves 100% recall on Anglosphere/High-English/Global megacities plus `10/10` wilderness negative controls in Tier 4, and still covers **97.9% of humanity** across Tiers 1–3!

## ADR-018: Adverb-Free 5-Template Storybook Grammar & 4-Bit Tier-Gated Chain-Rule Neural DP (`FWPK` v2, Supersedes ADR-014)

- **Decision**: Eliminate clunky `-ly` adverbs globally (remove `adv.txt`), adopt **5 adverb-free storybook templates** (`T1: N1 V Adj N2`, `T2: Adj N1 V N2`, `T3: Adj1 Adj2 N Vi`, `T4: Adj N1 Prep N2`, `T5: N1 Prep Adj N2`), and upgrade `neural_tables.bin` to **4-bit (`0..15`) Tier-Gated Chain-Rule GPT-2 + Imagery DP (`FWPK` v2, `3.85 MB` raw / `1.09 MB` gz)** with strict `Prime ∈ 9..15`, `T2 ∈ 2..3`, `T3 = 1` quantization and `t1Thresh >= 34`.
- **Why**:
  - Shrinking Tier 1 by **16.8×** (`67.7B` cells) unlocked an exclusive Prime storybook vocabulary (`~2,200` concrete nouns, `275` animals, `115` genuinely active forces/vehicles with stationary appliances purged, `23` strictly singular-grammatical prepositions with `amid/among/between` demoted, and `ANIMATE_ONLY_TRANS_VERBS` preventing vehicles from doing animal verbs).
  - Adding exact GPT-2 chain-rule left-word unigram fluency (`log P(a | "A")`, `log P(n1 | "The")`) and removing distorted row-PMI fixed left-slot word selection, lifting Tier 1 Control **Mental Imagery from `86.6 → 94.6/100`** (`99.6%` vivid scenes), **Speech Clarity to `89.0/100`** (`1.68` avg syllables), **Control GPT-2 probability by `302×` (`+5.71 nats`)**, and **Bottom-1,000 floor probability by `615,000×` (`+13.33 nats`)** — while shrinking `neural_tables.bin` by **64% (`3.03 MB → 1.09 MB` gz)**!
  - Although `T1/T2` and `T4/T5` share POS multisets, Stage 5 transposition repair resolves scrambled inputs cleanly via inversion-distance + Haversine tie-breaking (verified across all 5 templates in `tests/codec_parser.test.js`).

## ADR-019: Keyless Multi-Provider Directions, 1-Click Google Maps & Cross-Viewport Playwright E2E Suite

- **Decision**: Add turnkey Directions (Driving / Walking / Cycling) using keyless FOSSGIS OSM-DE dedicated profiles with automatic failover to Project OSRM and Haversine straight-line fallback ([`src/directions.js`](../src/directions.js), [`functions/api/route.js`](../functions/api/route.js)) plus a 1-click **Open in Google Maps** universal deep link (`https://www.google.com/maps/dir/?api=1&...`), and guard desktop + mobile layouts with a 12-test Playwright E2E regression suite ([`e2e/map.spec.js`](../e2e/map.spec.js)) across Desktop (`1280×800`, `960×720`), Mobile SE (`375×667`), and Mobile Modern (`412×915`).
- **Why**:
  - Preserves 4words' zero-API-key, zero-vendor-lock-in ethos while giving users seamless handoff to turn-by-turn navigation in Google Maps on iOS, Android, and desktop.
  - Automated geometric bounding-box overlap assertions (`assertNoOverlap`) immediately caught mobile action-row overflow and guarantee the desktop Locate FAB never overlaps MapLibre zoom/attribution controls.
