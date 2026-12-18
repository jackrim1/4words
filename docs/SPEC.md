# 4words Technical Specification (`v0.3-alpha` / Living Spec)

This document is the canonical protocol specification synchronized to the reference implementation in [`src/core/`](../src/core/) and verified by [`tests/`](../tests/).

---

## 1. Protocol Overview

`4words` defines a deterministic, 100% offline bijection between every 4m × 4m WGS84 cell on Earth and one of **5 adverb-free storybook English 4-word templates**:

```text
T1 (SVO-ObjAdj)  : Noun1 + TransitivePastVerb + Adj + Noun2          (e.g. cat.ate.large.apple)
T2 (SubjAdj-SVO) : Adj + Noun1 + TransitivePastVerb + Noun2          (e.g. little.cat.ate.banana)
T3 (Royal-Intr)  : Adj1(Size/Shape) + Adj2(Color/Mat) + Noun + Vi    (e.g. big.black.bear.fell)
T4 (Spatial-L)   : Adj + Noun1 + SpatialPrep + Noun2                 (e.g. big.waterfall.into.dome)
T5 (Spatial-R)   : Noun1 + SpatialPrep + Adj + Noun2                 (e.g. beehive.under.white.mural)
```

All 5 templates draw from **5 pairwise-disjoint, globally US+UK-RP homophone-free wordlists** (`Prep / Adj / Verb / VerbIntr / Noun`, with clunky `-ly` adverbs eliminated completely).

End-to-end pipeline:

```text
encode(lat, lon) -> (row, col) -> grid_id -> [Genesis Override?] -> (tier, tier_local_idx)
                 -> Feistel scramble -> tier_phrase_offset -> 5-Template 4-Bit DP Packer -> tuple -> phrase

decode(phrase)   -> Stage 5 speech parser -> tuple -> 5-Template 4-Bit DP Packer -> phrase_id
                 -> [Genesis Override / Retired?] -> Feistel unscramble -> (tier, tier_local_idx)
                 -> grid_id -> (row, col) -> (lat, lon, bbox)
```

Canonical shareable URL format: **`https://4words.app/word1.word2.word3.word4`** (clean path without `#`; legacy `#` links redirect automatically).

---

## 2. Stage 1 — Deterministic WGS84 4m × 4m Zoned Grid

Reference: [`src/core/grid.js`](../src/core/grid.js), [`tests/grid.test.js`](../tests/grid.test.js).

### Constants

| Constant | Exact Value | Notes |
|---|---|---|
| `WGS84_A` | `6,378,137.0` m | WGS84 semi-major axis |
| `WGS84_B` | `6,356,752.314245` m | WGS84 semi-minor axis |
| `WGS84_E2` | `1 - b² / a²` | First eccentricity squared |
| `CELL_SIZE_M` | `4.0` m | Nominal cell side (~16 m² area) |
| `MERIDIONAL_M` | `20,003,931.46` m | Pole-to-pole meridional arc |
| `N_LAT` | `5,000,983` | `ceil(20,003,931.46 / 4.0)`, rows `r ∈ [0, 5,000,982]` S→N |
| `DELTA_LAT_DEG` | `180.0 / 5,000,983` | Uniform latitude step per row |
| `ZONE_ROWS` | `4,096` | Constant `N_LON` across each ~16.4 km latitude zone |
| `CHECKPOINT_STRIDE` | `1,024` | `4,884` `uint64` checkpoints (~39 KB) |
| Equator `N_LON` | `10,018,755` | Columns in equatorial zone |
| **Total Earth Cells** | **`31,932,662,014,442`** | `44.86` bits — fits cleanly in `uint48` |

### Column Count Formula (`N_LON(r)`)

`N_LON(r)` is held constant across each `ZONE_ROWS = 4,096` row zone (~16.4 km tall) and evaluated at the zone midpoint:

```text
zStart = floor(r / 4096) * 4096
zEnd   = min(N_LAT, zStart + 4096)
phi_z  = -π/2 + ((zStart + zEnd) / 2) * (π / N_LAT)
nu(φ)  = a / sqrt(1 - e² * sin²(φ))
C(φ)   = 2π * nu(φ) * cos(φ)
N_LON(r) = max(1, ceil(C(phi_z) / 4.0))
```

Across all inhabited latitudes (`|lat| <= 75°`), cell width stays within `3.98m – 4.02m` and cell diagonal stays `<= 5.67m`.

---

## 3. Vocabulary Budget, 5 Disjoint Slots & 4-Tier Geography

Reference: [`pipeline/build_lexicon.py`](../pipeline/build_lexicon.py), [`pipeline/semantic_classes.py`](../pipeline/semantic_classes.py), [`docs/WORDLIST_POLICY.md`](./WORDLIST_POLICY.md).

### 5 Pairwise-Disjoint, Globally Homophone-Free Wordlists (10,006 Unique Words)

All 5 lists are built sequentially with a shared US ARPAbet + UK RP coda-`R` phonetic reservation table (**0 homophone collisions within OR across all 5 slots**; `adv.txt` removed):

- **`prep.txt`** (`26`): Crisp spatial prepositions — `[0..22]` (`23`) strictly singular-grammatical Prime (`above`, `across`, `beneath`, `inside`, `under`, `upon`, …); `[23..25]` (`3`: `amid`, `among`, `between`) demoted to Tier 2/3.
- **`adj.txt`** (`600`, expansion-first 10-year-old attributive visual/sensory/mood/taste adjectives built from WordNet `index.adj` + SUBTLEX-UK `CBBC`/`CBeebies` + Kuperman AoA + Brysbaert 2019/2014 + Lancaster Sensorimotor Norms + 4-axis offline GPT-2 prober in [`adjs_scored.tsv`](../data/generated/adjs_scored.tsv); scored core = `480`, **Tier 1 Prime = `405`** [`100%` 10yo-verified]):
  - `0..204` (`205`, Prime `0..174`): **Royal Order 1 Universal** (opinion/size/age/shape/temperature/weather/state — `hot`, `new`, `straight`, `open`, `blank`, `floppy`, `spooky`, `empty`, `massive`, `ancient`, `beautiful`, `magical`, `comfy`, `bumpy`, `pointy`, …)
  - `205..269` (`65`, Prime `205..259`): **Royal Order 1 Animate-Mood** (`brave`, `happy`, `funny`, `silly`, `cheeky`, `grumpy`, `clumsy`, `goofy`, `adorable`, `friendly`, `playful`, `scruffy`, `wiggly`, … → Animate `N` only)
  - `270..444` (`175`, Prime `270..414`): **Royal Order 2 Universal** (color/material/texture/habitat/craft — `plastic`, `iron`, `sticky`, `soggy`, `spotty`, `waterproof`, `overgrown`, `underground`, `glittery`, `colorful`, `silvery`, `turquoise`, `prickly`, `spiky`, `bubbly`, `metallic`, …)
  - `445..479` (`35`, Prime `445..474`): **Royal Order 2 Food-Taste** (`sweet`, `sour`, `bitter`, `salty`, `spicy`, `tasty`, `yummy`, `crispy`, `crunchy`, `fizzy`, `crumbly`, `minty`, `tangy`, `mushy`, `toasty`, … → Food/Plant `N` only)
  - `480..599` (`120`): Tier 4 Wilderness/Ocean tail adjectives
- **`verb.txt`** (`600`, 10-year-old concrete transitive past verbs built from WordNet `data.verb` + SUBTLEX-UK `CBBC`/`CBeebies` + Kuperman AoA + Brysbaert 2019/2014 + Lancaster Sensorimotor Norms + 4-axis offline GPT-2 prober in [`verbs_scored.tsv`](../data/generated/verbs_scored.tsv); scored core = `440`, Prime `0..279`):
  - `0..79` (`80`): **`V_PHYS`** strictly spatial/optical/thermal/physical contact verbs (`100%` 10yo verified)
  - `80..439` (`360`, Prime `80..279`): **`V_AGENT`** vivid concrete agentive verbs (`100%` 10yo verified in Prime; data-driven animate-only subject, strict food-object, and inanimate-object guardrails in `Q_nv`/`Q_vn`)
  - `440..599` (`160`): Tier 4 tail verbs
- **`verb_intr.txt`** (`180`, Prime `0..149`): 10-year-old-verified vivid drawable intransitive past verbs from [`verbs_scored.tsv`](../data/generated/verbs_scored.tsv) (`jumped`, `walked`, `ran`, `smiled`, `galloped`, `sparkled`, `glittered`, `purred`, `soared`, `blossomed`, …; animate-only & plant-only verbs hard-gated in `Q_nvi`).
- **`noun.txt`** (`8,600`, scored core `N_CORE = 5,200`; **100% 10yo-verified across all `2,300` Tier 1 Prime nouns**, zero manual exclusion hacks):
  - `0..344` (`345`): **10-Year-Old-Verified Real Animals** built by intersecting Princeton WordNet (`animal.n.01`) + SUBTLEX-UK (`CBBC` & `CBeebies`) + Kuperman (2012) AoA + Brysbaert (2019) Word Prevalence ([`animals_scored.tsv`](../data/generated/animals_scored.tsv))
  - `345..479` (`135`): **10-Year-Old-Verified Active Natural Forces & Moving Vehicles** ([`nouns_scored.tsv`](../data/generated/nouns_scored.tsv): `car`, `sun`, `moon`, `river`, `train`, `rain`, `boat`, `snow`, `cloud`, `storm`, `helicopter`, `motorcycle`, `spaceship`, `thunderstorm`, …; stationary appliances purged)
  - `480..824` (`345`): **10-Year-Old-Verified Foods, Drinks, Trees & Flowers** ([`nouns_scored.tsv`](../data/generated/nouns_scored.tsv): `apple`, `pizza`, `pie`, `peach`, `chocolate`, `cauliflower`, `honey`, `milk`, `bread`, `cheese`, `soup`, `tea`, `flower`, …; poisons purged, non-edible plants blocked from eating verbs)
  - `825..2,299` (`1,475`, `N_T1_PRIME = 2,300`): **10-Year-Old-Verified Tier 1 Prime Concrete Storybook Objects & Nature** ([`nouns_scored.tsv`](../data/generated/nouns_scored.tsv): `house`, `water`, `toy`, `cup`, `book`, `ocean`, `sea`, `sky`, `beach`, `telescope`, `wheelbarrow`, `farmhouse`, `riverbank`, `skyscraper`, `xylophone`, …; medical/body/alcohol/role/action/sport leaks purged)
  - `2,300..3,599`: **Tier 2 Global Urban Concrete Nouns** (`N_T2_URBAN = 3,600`)
  - `3,600..5,199`: **Tier 3 Rural Concrete Nouns** (`N_T3_RURAL = 5,200`)
  - `5,200..8,599` (`3,400`): **Tier 4 Deep Wilderness & Ocean Nouns**

### 4-Tier Sharp 2 km Geographic Capacities (`v0.3`)

| Tier | Geography | Exact Phrase Capacity | Actual Cells (`v0.3`) | Surplus / Headroom |
|---|---|---:|---:|---:|
| **Tier 1 · Prime Populated** | 2 km OSM-Kontur populated Anglosphere + High-English urban + global megacity cores (`1.2%` waste, `474.7/km²` med) | **`70,478,614,988`** (`70.48B`, `S >= [36,38,40,36,36]`) | **`67,699,212,288`** (`67.70B`) | **`+2.78B`** Genesis surplus |
| **Tier 2 · Global Urban & Towns** | Remaining global urban cores, suburbs & towns (`1.9%` waste, `55.5%` of world pop) | **`617,347,309,712`** (`617.35B`) | **`587,746,770,944`** (`587.75B`) | **`+29.60B`** surplus |
| **Tier 3 · Rural Habited** | Rural villages, farmland & inhabited parks (`18.0%` of world pop; `97.9%` of humanity in T1–T3) | **`1,413,464,820,176`** (`1.41T`) | **`1,291,707,482,112`** (`1.29T`) | **`+121.76B`** headroom |
| **Tier 4 · Wilderness & Oceans** | Open oceans, deserts, Antarctica, Greenland, uninhabited steppes (incl. Mongolia `47.50, 101.31`) | **`53,538,772,535,124`** (`53.54T`) | **`29,985,508,549,098`** (`29.99T`) | **`+23.55T`** headroom |
| **Total** | Whole Earth | **`55,640,063,280,000`** (`55.64T`) | **`31,932,662,014,442`** (`31.93T`) | **`+23.71T`** global headroom |

---

## 4. Stage 2 — 4-Tier Sharp 2 km Spatial Mask (`FWMK` v4)

Reference: [`pipeline/build_mask.py`](../pipeline/build_mask.py), [`src/core/mask.js`](../src/core/mask.js).

Coarse tiles of `TILE_SIZE = 512 × 512` cells (~2.05 km × 2.05 km) across `N_BANDS = 9,768` latitude bands, with 1-tile coastal country dilation and 1-tile urban hole-closing.

### Binary Format (`tier_mask.bin`, little-endian, `3,536.5 KB` raw / `1,427.8 KB` gz, `1,634,857` runs)

| Section | Type / Size | Description |
|---|---|---|
| Header | 24 bytes | `magic = "FWMK"` (`4B`), `version = 4` (`u32`), `tile_size = 512` (`u32`), `n_bands = 9768` (`u32`), `total_runs` (`u32`), `num_tiers = 4` (`u32`) |
| `cum_counts` | `(n_bands + 1) × 4 × u64` | Exact cumulative cell counts before each band for Tiers 1, 2, 3, 4 |
| `run_offsets` | `(n_bands + 1) × u32` | Start index in `runs` for each band |
| `runs` | `total_runs × u16` | Top 2 bits = code (`3` = Tier 1 Prime, `2` = Tier 2 Global Urban, `1` = Tier 3 Rural Habited, `0` = Tier 4 Wilderness/Ocean); bottom 14 bits = run length in `[1, 16383]` coarse tiles |

---

## 5. Stage 3 — Format-Preserving Permutation (Dynamic Unbalanced Feistel)

Reference: [`src/core/feistel.js`](../src/core/feistel.js).

Maps `tier_local_idx ∈ [0, M_t)` onto `tier_phrase_offset ∈ [0, M_t)` via an **8-round unbalanced cycle-walking Feistel network** using **SipHash-2-4** keyed by `DEFAULT_GENESIS_SEED = 'fourwords-v0.3-storybook-4tier-5tmpl-2026'`. Minimal bit widths `(lBits, rBits)` with `2^(lBits+rBits) >= M_t` are derived dynamically from `packer.tierCapacities` (`Tier 1: 37 bits`, `Tier 2: 40 bits`, `Tier 3: 41 bits`, `Tier 4: 46 bits`).

---

## 6. Stage 4 — 5-Template 4-Bit Storybook Neural + Mental Imagery DP Packer (`FWPK` v2)

Reference: [`pipeline/build_neural_tables.py`](../pipeline/build_neural_tables.py), [`src/core/packer.js`](../src/core/packer.js).

### Offline Chain-Rule Pair Scoring & Strict 4-Bit Tier-Gating

6 shared 4-bit (`0..15`) compatibility matrices are precomputed offline over the scored core (`N_CORE = 5,200`, `V_CORE = 440`, `A_CORE = 440`, `VI = 180`, `PREP = 26`) using exact GPT-2 multi-token continuation log-probabilities + GPT-2 chain-rule left-word unigram fluency (`log P(a | "A")`, `log P(n1 | "The")`) + `"A vivid illustration of …"` visual-caption prompts + gentle column-only PMI + Brysbaert concreteness/consensus/brevity priors:

1. **`Q_nv` `[5200 × 440]`**: `0` for inanimate `N1 >= 390` with `V >= 100`, `0` for active Force/Vehicle `[275..390)` with `ANIMATE_ONLY_TRANS_VERBS`, `0` for stem echoes; Prime `9..15` restricted strictly to `N1 < 390` agents & `V < 270`.
2. **`Q_vn` `[440 × 5200]`**: `0` for culinary verbs on non-edible objects/plants, craft verbs on animals, and stem echoes.
3. **`Q_an` `[440 × 5200]`**: `0` for Mood adjectives on non-animals and Taste adjectives on non-foods (shared by all 5 templates).
4. **`Q_nvi` `[5200 × 180]`**: `0` for animate-only intransitives on non-animals, plant-only intransitives on non-plants, and stem echoes (T3).
5. **`Q_n1p` `[5200 × 26]` & `Q_pn2` `[26 × 5200]`**: Spatial preposition visual compatibility; plural-only prepositions (`amid/among/between`, indices `23..25`) capped out of Prime (T4, T5).

**Strict Tier-Gating Invariant**: Prime entries quantize to `9..15`, Tier 2 entries cap at `2..3`, Tier 3 entries cap at `1`. Any tuple containing even one non-Prime word, plural-only preposition, or inanimate verb subject has max sum `15 + 15 + 3 = 33 < 34`, so with `t1Thresh >= 34` it is **mathematically impossible** for non-Prime leaks to enter Tier 1!

### Exact 4-Tier Partition & `O(log N)` Packing

- **Tier 1 (Prime Populated)**: `s1 + s2 + s3 >= t1Thresh` (`T1 >= 34`, `T2 >= 34`, `T3 >= 36`, `T4 >= 34`, `T5 >= 35`; shares: `T1 32.0%`, `T2 34.6%`, `T3 1.3%`, `T4 17.1%`, `T5 15.0%`).
- **Tier 2 (Global Urban & Towns)**: `t2Thresh <= s1 + s2 + s3 < t1Thresh` (`[18..33]`, `[17..33]`, `[27..35]`, `[17..33]`, `[17..34]`).
- **Tier 3 (Rural Habited)**: `3 <= s1 + s2 + s3 < t2Thresh` (all remaining valid core tuples).
- **Tier 4 (Wilderness & Oceans)**: Exact disjoint complement = `5` Core-Rejected segments (`s1*s2*s3 === 0` inside `N_CORE`) + `17` rectangular 4D Outer boxes covering tail adjectives, tail verbs, and deep nouns `[5200..8600)`.

### Binary Format (`neural_tables.bin`, little-endian, `3.85 MB` raw / `1.09 MB` gz)

- **Header (216 bytes, `<4sIIIIIIIIIII5B5B5BB4Q5Q5Q5Q`)**: `magic = "FWPK"`, `version = 2`, exact dimensions `(n_core, n_total, a_r1, a_core, a_total, v_phys, v_core, v_total, vi_cnt, prep_cnt)`, `t1_thresh[5]`, `t2_thresh[5]`, `t3_thresh[5]`, `pad`, exact `u64` `tier_caps[4]`, `tmpl_t1_caps[5]`, `tmpl_t2_caps[5]`, `tmpl_t3_caps[5]`.
- **Payload**: All 6 matrices row-major, 4-bit nibble-packed (2 scores per byte, low nibble first). `NeuralStorybookPacker` rebuilds flat typed prefix tables at startup (~0.3s) and asserts **bit-for-bit capacity equality** against the header.

---

## 7. Genesis Override Table (`FWOV` v1)

Reference: [`src/core/overrides.js`](../src/core/overrides.js).

Unchanged from `v0.1`: sorted `(uint48 grid_id, uint48 phrase_id)` overrides + retired original `phrase_id`s drawing from Tier 1 Prime's **`2.77B` surplus pool** (Case A) or symmetric swaps (Case B), with zero bystander displacement.

---

## 8. Stage 5 — Speech-Resilient 5-Template Parser

Reference: [`src/core/parser.js`](../src/core/parser.js), [`data/generated/phonemes.tsv`](../data/generated/phonemes.tsv).

1. **Spoken-Article Stripping**: If normalized input has `5–7` words and removing `{"the", "a", "an"}` yields 4 words, parses seamlessly (`status: 'repaired_spoken_articles'`).
2. **5-Template Transposition Repair**: Evaluates every grammatical template matching the 4-word POS multiset (e.g. `T1/T2` for `{Adj, V, N, N}` and `T4/T5` for `{Adj, Prep, N, N}`), ranking candidates by minimum inversion distance to the user's typed order and Haversine distance to `focusCoord`.
3. **Orthographic + 1-Phoneme Speech Recovery**: Runs both Damerau-Levenshtein `<= 1` and **ARPAbet 1-phoneme edit distance `<= 1`** (using `phonemes.tsv`, catching acoustic confusions like `threw` ↔ `drew` or `flew` ↔ `blew` that are 2 letters apart), ranked by Haversine distance to `focusCoord`.
4. **Strict Dotted Search**: Explicit `a.b.c.d` queries never fall through to external place geocoders.
