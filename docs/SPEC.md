# 4words Technical Specification (`v0.2-alpha` / Living Spec)

This document is the canonical protocol specification synchronized to the reference implementation in [`src/core/`](../src/core/) and verified by [`tests/`](../tests/).

---

## 1. Protocol Overview

`4words` defines a deterministic, 100% offline bijection between every 4m × 4m WGS84 cell on Earth and one of **4 strictly POS-disjoint, high-imagery English 4-word templates**:

```text
T1 (SVO-Adj)      : Noun1 + TransitivePastVerb + Adj + Noun2          (e.g. cat.ate.large.tree)
T2 (SVO-Adv)      : Noun1 + MannerAdv(-ly) + TransitivePastVerb + N2  (e.g. chicken.easily.picked.olive)
T3 (Royal-Intr)   : Adj1(Size/Shape) + Adj2(Color/Mat) + Noun + Vi    (e.g. big.black.bear.fell)
T4 (Spatial-Prep) : Adj + Noun1 + SpatialPrep + Noun2                 (e.g. pink.container.over.dumbbell)
```

Because the 4 templates have **pairwise-disjoint POS multisets** (`{N,N,V,Adj}`, `{N,N,V,Adv}`, `{Adj1,Adj2,N,Vi}`, `{Adj,Prep,N,N}`) across 6 disjoint, globally homophone-free wordlists, any scrambled 4-word input uniquely identifies its template without ambiguity.

End-to-end pipeline:

```text
encode(lat, lon) -> (row, col) -> grid_id -> [Genesis Override?] -> (tier, tier_local_idx)
                 -> Feistel scramble -> tier_phrase_offset -> 4-Template 3-Bit DP Packer -> tuple -> phrase

decode(phrase)   -> Stage 5 speech parser -> tuple -> 4-Template 3-Bit DP Packer -> phrase_id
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

## 3. Vocabulary Budget, 6 Disjoint Slots & 3-Tier Geography

Reference: [`pipeline/build_lexicon.py`](../pipeline/build_lexicon.py), [`pipeline/semantic_classes.py`](../pipeline/semantic_classes.py), [`docs/WORDLIST_POLICY.md`](./WORDLIST_POLICY.md).

### 6 Pairwise-Disjoint, Globally Homophone-Free Wordlists (10,290 Unique Words)

All 6 lists are built sequentially with a shared US ARPAbet + UK RP coda-`R` phonetic reservation table (**0 homophone collisions within OR across all 6 slots**):

- **`prep.txt`** (`26`): Crisp spatial prepositions (`above`, `across`, `beneath`, `inside`, `under`, …)
- **`adv.txt`** (`84`): Strictly physical/visual/motion `-ly` manner adverbs (`slowly`, `gently`, `neatly`, `brightly`, `silently`, …; zero human-emotion/discourse adverbs)
- **`adj.txt`** (`600`, **100% curated safe visual/sensory/mood/taste pools**; zero raw Brysbaert sweep):
  - `0..199` (`200`): **Royal Order 1 Universal** (size/age/shape/state)
  - `200..254` (`55`): **Royal Order 1 Animate-Mood** (`brave`, `happy`, `shy`, … → Animate `N` only)
  - `255..489` (`235`): **Royal Order 2 Universal** (color/material/texture/weather)
  - `490..519` (`30`): **Royal Order 2 Food-Taste** (`crispy`, `spicy`, `ripe`, … → Food/Plant `N` only)
  - `520..599` (`80`): Tier 3 Wilderness/Ocean tail adjectives
- **`verb.txt`** (`600`, transitive past verbs):
  - `0..99` (`100`): **`V_PHYS`** strictly spatial/optical/physical contact verbs valid for inanimate OR agent subjects (`covered`, `framed`, `mirrored`, `shaded`, `bridged`, `ringed`, …)
  - `100..479` (`380`): **`V_AGENT`** agentive action/craft/eating/movement verbs (**Animate & Force/Vehicle `N1 < 480` ONLY**)
  - `480..599` (`120`): Tier 3 tail verbs
- **`verb_intr.txt`** (`180`): Vivid drawable intransitive past verbs (`glowed`, `fell`, `vanished`, `creaked`, `sparkled`, …; animate-only & plant-only verbs hard-gated in `Q_nvi`)
- **`noun.txt`** (`8,800`, 100% real Brysbaert English nouns; Tier 1A 100% CMUdict-verified):
  - `0..299` (`300`): **Animate** creatures (`dog`, `cat`, `fox`, `bear`, `owl`, `otter`, …)
  - `300..479` (`180`): **Natural Forces, Vehicles & Machines** (`boat`, `ship`, `train`, `lamp`, `bell`, `moon`, …)
  - `480..839` (`360`): **Foods & Plants** (`apple`, `pie`, `peach`, `oak`, `fern`, …)
  - `840..4,299` (`3,460`): **Tier 1A Core Concrete Objects/Places** (`N < 4,300`, `Conc.M >= 3.65`, CMUdict-verified)
  - `4,300..7,499` (`3,200`): **Tier 1B Rural Concrete Nouns** (`N < 7,500`)
  - `7,500..8,799` (`1,300`): **Tier 3 Deep Wilderness & Ocean Nouns**

### 3-Tier Geographic Capacities (C1)

| Tier | Geography | Exact Phrase Capacity | Actual Cells (`v0.2`) | Surplus / Headroom |
|---|---|---:|---:|---:|
| **Tier 1 (Tier 1A · Populated & Visited)** | Land + 4 km coast within **`≤ 30 km`** of Natural Earth 10m settlements (`pop_max ≥ 5,000`) `∪` NE 50m Urban polygons | **`1,239,309,012,624`** (`1.239T`) | **`1,134,093,664,256`** (`1.134T`) | **`+105.2B`** Genesis surplus |
| **Tier 2 (Tier 1B · Rural Habited)** | Remaining Habited land + 4 km coast in **`30..75 km`** (Lake District, Zermatt, Cornwall, Machu Picchu, rural parks) | **`2,708,615,655,339`** (`2.709T`) | **`2,553,118,100,480`** (`2.553T`) | **`+155.5B`** surplus |
| **Tier 3 (Tier 2 · Wilderness & Oceans)** | Open oceans + extreme wilderness (Antarctica, Sahara, Greenland interior, deep Amazon, Outback, far Siberia) | **`29,177,118,932,037`** (`29.177T`) | **`28,245,450,249,706`** (`28.245T`) | **`+931.7B`** headroom |
| **Total** | Whole Earth | **`33,125,043,600,000`** (`33.125T`) | **`31,932,662,014,442`** (`31.933T`) | **`+1.192T`** global headroom |

---

## 4. Stage 2 — 3-Tier Spatial Mask (`FWMK` v3)

Reference: [`pipeline/build_mask.py`](../pipeline/build_mask.py), [`src/core/mask.js`](../src/core/mask.js).

Coarse tiles of `TILE_SIZE = 1,024 × 1,024` cells (~4.096 km × 4.096 km) across `N_BANDS = 4,884` latitude bands.

### Binary Format (`tier_mask.bin`, little-endian, `687.5 KB`, `283,584` runs)

| Section | Type / Size | Description |
|---|---|---|
| Header | 24 bytes | `magic = "FWMK"` (`4B`), `version = 3` (`u32`), `tile_size = 1024` (`u32`), `n_bands = 4884` (`u32`), `total_runs` (`u32`), `reserved = 0` (`u32`) |
| `cum_counts` | `(n_bands + 1) × 3 × u64` | Exact cumulative cell counts before each band for Tier 1, Tier 2, Tier 3 |
| `run_offsets` | `(n_bands + 1) × u32` | Start index in `runs` for each band |
| `runs` | `total_runs × u16` | Top 2 bits = code (`2` = Tier 1 Populated, `1` = Tier 2 Rural Habited, `0` = Tier 3 Wilderness/Ocean); bottom 14 bits = run length in `[1, 16383]` coarse tiles |

---

## 5. Stage 3 — Format-Preserving Permutation (Dynamic Unbalanced Feistel)

Reference: [`src/core/feistel.js`](../src/core/feistel.js).

Maps `tier_local_idx ∈ [0, M_t)` onto `tier_phrase_offset ∈ [0, M_t)` via an **8-round unbalanced cycle-walking Feistel network** using **SipHash-2-4** keyed by `DEFAULT_GENESIS_SEED = 'fourwords-v0.2-neural-4tmpl-2026'`. Minimal bit widths `(lBits, rBits)` with `2^(lBits+rBits) >= M_t` are derived dynamically from `packer.tierCapacities` (`Tier 1: 41 bits`, `Tier 2: 42 bits`, `Tier 3: 45 bits`).

---

## 6. Stage 4 — 4-Template 3-Bit Neural + Mental Imagery DP Packer (`FWPK` v1)

Reference: [`pipeline/build_neural_tables.py`](../pipeline/build_neural_tables.py), [`src/core/packer.js`](../src/core/packer.js).

### Offline Pair Scoring & Hard Guardrails

7 shared 3-bit (`0..7`) compatibility matrices are precomputed offline using local GPT-2 exact multi-token continuation log-probabilities + `"A painting of …"` visual-scene prompts + symmetric PMI + Brysbaert concreteness/consensus/brevity bonuses, overlaid with **hard `0` guardrails**:

1. **`Q_nv` `[7500 × 480]`**: `0` for inanimate `N1 >= 480` with agentive `V >= 100` (`0%` inanimate-agentive clashes!) and `0` for same-root noun/verb pairs.
2. **`Q_vn` `[480 × 7500]`**: `0` for culinary verbs on non-food `N2`, craft verbs on animals, and same-root pairs.
3. **`Q_an` `[520 × 7500]`**: `0` for Mood adjectives on non-animals and Taste adjectives on non-foods (shared by T1, T3, T4).
4. **`Q_adv_v` `[84 × 480]`**: Physical manner adverb → transitive verb compatibility (T2).
5. **`Q_nvi` `[7500 × 180]`**: `0` for animate-only intransitives on non-animals, plant-only intransitives on non-plants, and same-root pairs (T3).
6. **`Q_n1p` `[7500 × 26]` & `Q_pn2` `[26 × 7500]`**: Spatial preposition head & landmark visual compatibility (T4).

### Exact 3-Tier Partition & `O(log N)` Packing

- **Tier 1 (Tier 1A Populated)**: `N < 4,300`, all 3 pair scores `> 0`, and `s1 + s2 + s3 >= t1aThresh[template - 1]` (`T1 >= 9`, `T2 >= 9`, `T3 >= 6`, `T4 >= 6`; shares: `T1 69.7%`, `T2 12.8%`, `T3 1.4%`, `T4 16.0%`).
- **Tier 2 (Tier 1B Rural Habited)**: Remaining valid guardrailed tuples inside `N < 7,500` (`s1, s2, s3 > 0`).
- **Tier 3 (Wilderness & Oceans)**: Exact disjoint complement = `4` Core-Zero segments (`s1*s2*s3 === 0` inside `N < 7,500`) + `12` rectangular 4D Outer boxes covering tail adjectives, tail verbs, and deep nouns `[7500..8800)`.

### Binary Format (`neural_tables.bin`, little-endian, `6.14 MB` raw / `3.03 MB` gz)

- **Header (156 bytes, `<4s13I8B3Q4Q4QI`)**: `magic = "FWPK"`, `version = 1`, exact dimensions `(n_t1a, n_t1b, n_total, a_r1, a_hab, a_total, v_phys, v_hab, v_total, adv_cnt, vi_cnt, prep_cnt)`, `t1a_thresh[4]`, `t1b_thresh[4]`, exact `u64` `tier_caps[3]`, `tmpl_t1_caps[4]`, `tmpl_t2_caps[4]`, reserved `u32`.
- **Payload**: All 7 matrices row-major, 4-bit nibble-packed (2 scores per byte, low nibble first). `NeuralFourTemplatePacker` rebuilds flat typed suffix/prefix count tables at startup (~0.5s) and asserts **bit-for-bit capacity equality** against the header.

---

## 7. Genesis Override Table (`FWOV` v1)

Reference: [`src/core/overrides.js`](../src/core/overrides.js).

Unchanged from `v0.1`: sorted `(uint48 grid_id, uint48 phrase_id)` overrides + retired original `phrase_id`s drawing from Tier 1A's **`105.2B` surplus pool** (Case A) or symmetric swaps (Case B), with zero bystander displacement.

---

## 8. Stage 5 — Speech-Resilient 4-Template Parser

Reference: [`src/core/parser.js`](../src/core/parser.js), [`data/generated/phonemes.tsv`](../data/generated/phonemes.tsv).

1. **Spoken-Article Stripping**: If normalized input has `5–7` words and removing `{"the", "a", "an"}` yields 4 words, parses seamlessly (`status: 'repaired_spoken_articles'`).
2. **Zero-Ambiguity 4-Template Transposition Repair**: Because all 4 templates have unique POS multisets across 6 disjoint slots, scrambled inputs map unambiguously to their template (with Haversine-ranked `N1/N2` swap for T1/T2/T4 and zero-ambiguity Royal Order auto-repair for T3).
3. **Orthographic + 1-Phoneme Speech Recovery**: Runs both Damerau-Levenshtein `<= 1` and **ARPAbet 1-phoneme edit distance `<= 1`** (using `phonemes.tsv`, catching acoustic confusions like `threw` ↔ `drew` or `flew` ↔ `blew` that are 2 letters apart), ranked by Haversine distance to `focusCoord`.
4. **Strict Dotted Search**: Explicit `a.b.c.d` queries never fall through to external place geocoders.
