# 4words Technical Specification (`v0.1-alpha` / Living Spec)

This document is the canonical protocol specification synchronized to the reference implementation in [`src/core/`](../src/core/) and verified by [`tests/`](../tests/).

---

## 1. Protocol Overview

`4words` defines a deterministic, 100% offline bijection between every 4m × 4m WGS84 cell on Earth and a syntactically locked 4-word English mini-sentence:

```text
Slot 1 (Noun 1)  +  Slot 2 (Past Verb)  +  Slot 3 (Adj)  +  Slot 4 (Noun 2)
```

End-to-end pipeline:

```text
encode(lat, lon) -> (row, col) -> grid_id -> [Genesis Override?] -> (tier, tier_local_idx)
                 -> Feistel scramble -> tier_phrase_offset -> 0-KB Simplex Packer -> (a, n1, v, n2) -> phrase

decode(phrase)   -> Stage 5 parser -> (a, n1, v, n2) -> 0-KB Simplex Packer -> phrase_id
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

To produce straight, uniform square grids on zoomed-in maps (no row-to-row brickwork stagger), `N_LON(r)` is held constant across each `ZONE_ROWS = 4,096` row zone (~16.4 km tall) and evaluated at the zone midpoint:

```text
zStart = floor(r / 4096) * 4096
zEnd   = min(N_LAT, zStart + 4096)
phi_z  = -π/2 + ((zStart + zEnd) / 2) * (π / N_LAT)
nu(φ)  = a / sqrt(1 - e² * sin²(φ))
C(φ)   = 2π * nu(φ) * cos(φ)
N_LON(r) = max(1, ceil(C(phi_z) / 4.0))
```

Across all inhabited latitudes (`|lat| <= 75°`), cell width stays within `3.98m – 4.02m` and cell diagonal stays `<= 5.67m` (within the `5.7m` accuracy ceiling).

### Coordinate ↔ `grid_id`

```text
row      = clamp(floor((lat + 90.0) / DELTA_LAT_DEG), 0, N_LAT - 1)
lonShift = ((lon + 180.0) mod 360.0 + 360.0) mod 360.0   (if >= 360.0 -> 0.0)
col      = clamp(floor(lonShift / (360.0 / N_LON(row))), 0, N_LON(row) - 1)
grid_id  = row_offset(row) + col
```

Inverse `grid_id -> (row, col)` binary-searches the 4,884 `uint64` checkpoints (`<= 13` steps) and steps across `<= 1,023` rows.

---

## 3. Vocabulary Budget, Semantic Blocks & 2-Tier Geography

Reference: [`pipeline/word_scoring.py`](../pipeline/word_scoring.py), [`pipeline/semantic_classes.py`](../pipeline/semantic_classes.py), [`docs/WORDLIST_POLICY.md`](./WORDLIST_POLICY.md).

### Wordlists (9,850 Unique Real English Words — Zero `/usr/share/dict/web2` Gibberish)

Every wordlist is merit-scored using Brysbaert concreteness/recognition (`Conc.M`, `Percent_known`, `SUBTLEX`) + CMUdict syllable/character brevity, then partitioned into exact **Light Option A** semantic prefix blocks (preserving merit-score order within each block):

- **`adj.txt`** (`750` words, no `-ed`, `-ing`, or `-s`):
  - `0 .. 551` (`552`): **Universal** visual, size, color, material, and quality adjectives (`big`, `warm`, `tiny`, `golden`…)
  - `552 .. 674` (`123`): **Animate-Mood** adjectives (`sleepy`, `brave`, `happy`, `hungry`…) — Tier 1 pairs strictly with Animate `N2`
  - `675 .. 699` (`25`): **Food-Taste** adjectives (`tasty`, `spicy`, `crispy`, `ripe`…) — Tier 1 pairs strictly with Food/Plant `N2`
  - `700 .. 749` (`50`): Tier 2 Non-inhabited tail adjectives
- **`verb.txt`** (`600` words: `545` regular `-ed` + `55` short, unambiguous, non-homograph irregular past verbs like `found`, `built`, `held`, `made`, `took`, `gave`, `ate`):
  - `0 .. 365` (`366`): **General** physical, spatial, and visual transitive verbs (`made`, `held`, `framed`, `covered`, `warmed`…)
  - `366 .. 519` (`154`): **Sentient-Only** mental, speech, eating, buying, wearing, and craft verbs (`guessed`, `wanted`, `loved`, `knew`, `baked`…) — Tier 1 pairs strictly with Animate `N1`
  - `520 .. 599` (`80`): Tier 2 Non-inhabited tail verbs
- **`noun.txt`** (`8,500` words, 100% real Brysbaert English nouns):
  - `0 .. 349` (`350`): **Animate** creatures (`dog`, `cat`, `fox`, `owl`, `otter`, `parrot`…)
  - `350 .. 689` (`340`): **Food & Plants** (`apple`, `pie`, `pizza`, `lemon`, `oak`, `lily`…)
  - `690 .. 4,249` (`3,560`): **Concrete Objects, Vehicles & Places** (`watch`, `coat`, `clock`, `teapot`, `kayak`, `lamp`…)
  - `4,250 .. 5,999` (`1,750`): **Extra Simplex** nouns — eligible for Tier 1 *only* when combined with 3 elite words clearing the Simplex threshold
  - `6,000 .. 8,499` (`2,500`): **Deep Non-inhabited** nouns (Tier 2 only)

### Geographic Tiers & Exact Capacities

| Tier | Geography | Phrase Capacity | Actual Cells (`v0.1`) | Surplus / Headroom |
|---|---|---|---|---|
| **Tier 1 (Habited `≤ 75 km`)** | Land + 4 km coast within `75 km` of 6,488 Natural Earth 10m settlements (`pop_max ≥ 5,000`, `lat > -60°`) — covers cities, towns, rural countryside, national parks & coastlines | **`3,863,539,638,880`** (`3.864T`) | **`3,684,358,589,440`** (`3.684T`) | **`+179.2B`** Genesis surplus |
| **Tier 2 (Non-inhabited)** | Open oceans + extreme wilderness (Antarctica, Greenland interior, Sahara, Rub' al Khali, deep Amazon, central Outback, far Siberia) | **`28,645,135,361,120`** (`28.645T`) | **`28,248,303,425,002`** (`28.248T`) | **`+396.8B`** headroom |
| **Total** | Whole Earth | **`32,508,675,000,000`** (`32.509T`) | **`31,932,662,014,442`** (`31.933T`) | **`+576.0B`** global headroom |

---

## 4. Stage 2 — Coarse Spatial Tier Mask (`FWMK` v2)

Reference: [`pipeline/build_mask.py`](../pipeline/build_mask.py), [`src/core/mask.js`](../src/core/mask.js).

Cells are grouped into coarse tiles of `TILE_SIZE = 1,024 × 1,024` cells (~4.096 km × 4.096 km) across `N_BANDS = 4,884` latitude bands. Exact 75 km spherical disks around 6,488 Natural Earth 10m settlements (`pop_max >= 5,000`, `lat > -60°`) are intersected with Natural Earth 50m Land dilated by 1 coarse tile (~4 km coastal buffer, with antimeridian wrap).

Because `ZONE_ROWS (4,096)` is an exact multiple of `TILE_SIZE (1,024)`, every row inside a band has identical `N_LON`, making rank/select `O(runs in band)` with zero per-row loops.

### Binary Format (`tier_mask.bin`, little-endian, `388.1 KB`, `149,824` runs)

| Section | Type / Size | Description |
|---|---|---|
| Header | 24 bytes | `magic = "FWMK"` (`4B`), `version = 2` (`u32`), `tile_size = 1024` (`u32`), `n_bands = 4884` (`u32`), `total_runs` (`u32`), `reserved = 0` (`u32`) |
| `cum_counts` | `(n_bands + 1) × 2 × u64` | Exact cumulative cell counts before each band: `[b*2 + 0]` = Tier 1 (Habited), `[b*2 + 1]` = Tier 2 (Non-inhabited) |
| `run_offsets` | `(n_bands + 1) × u32` | Start index in `runs` for each band |
| `runs` | `total_runs × u16` | Top 2 bits = code (`1` = Habited / Tier 1, `0` = Non-inhabited / Tier 2); bottom 14 bits = run length in `[1, 16383]` coarse tiles |

---

## 5. Stage 3 — Format-Preserving Permutation (Unbalanced Feistel)

Reference: [`src/core/feistel.js`](../src/core/feistel.js).

Maps `tier_local_idx ∈ [0, M_t)` onto a spatially scrambled `tier_phrase_offset ∈ [0, M_t)` using an **8-round unbalanced cycle-walking Feistel network** with **SipHash-2-4**:

- **Tier 1 (Habited)**: `M_1 = 3,863,539,638,880`, `b = 42` (`L = 21`, `R = 21`, `2^42 = 4.398T`)
- **Tier 2 (Non-inhabited)**: `M_2 = 28,645,135,361,120`, `b = 45` (`L = 23`, `R = 22`, `2^45 = 35.184T`)
- **Round PRF**: SipHash-2-4 keyed by 128-bit `(k0, k1)` derived deterministically from `GENESIS_SEED`, hashing `(tier << 60) | (roundIdx << 56) | R`.
- **Invertibility with uneven halves**: Half widths `(wL, wR)` swap on each round; with an even number of rounds (`8`), `(wL, wR)` return to `(lBits, rBits)` cleanly and invert identically.
- **Cycle-Walking**: Repeat block encrypt/decrypt until output `< M_t` (averages `< 1.25` iterations).

---

## 6. Stage 4 — 0-KB Top-Score Simplex + Typed-Grammar Disjoint Packer (`N1 != N2`)

Reference: [`src/core/packer.js`](../src/core/packer.js).

Instead of a flat rectangular box cut, each semantic block is subdivided into rank-derived merit bands (**0 bytes downloaded** — computed in ~1.5 ms at startup):

- **13 Noun bands** (`Anim`: 3 bands `[0..350)`, `Food`: 3 bands `[350..690)`, `Other`: 4 bands `[690..4250)`, `Extra`: 2 bands `[4250..6000)`, `Deep`: 1 band `[6000..8500)`)
- **6 Verb bands** (`VGen`: 3 bands `[0..366)`, `VSent`: 2 bands `[366..520)`, `T2V`: 1 band `[520..600)`)
- **8 Adj bands** (`AUniv`: 4 bands `[0..552)`, `AMood`: 2 bands `[552..675)`, `ATaste`: 1 band `[675..700)`, `T2A`: 1 band `[700..750)`)

The cartesian product `13 × 6 × 8 × 13 = 8,112` disjoint 4D boxes partitions all `32,508,675,000,000` phrases (`N1 != N2` enforced per box via exact overlap split + skip/unskip). A box belongs to **Tier 1 (Habited)** if and only if:

1. **Pair 1 Typed Grammar holds**: `N1 ∈ Anim` with `V ∈ VGen ∪ VSent`, **or** `N1 ∈ Food ∪ Other ∪ Extra` with `V ∈ VGen` only (zero `"photo guessed"` / `"anvil wanted"` clashes).
2. **Pair 2 Typed Grammar holds**: `Adj ∈ AUniv` with `N2 < 6000`, **or** `Adj ∈ AMood` with `N2 ∈ Anim`, **or** `Adj ∈ ATaste` with `N2 ∈ Food` (zero `"drowsy computer"` / `"crispy spoon"` clashes).
3. **Top-Score Simplex cutoff holds**: `score(n1Band) + score(vBand) + score(aBand) + score(n2Band) + (n1Band.tag === 'Anim' ? 2 : 0) >= 19`.

All remaining boxes form **Tier 2 (Non-inhabited)** — an exact, gap-free, overlap-free complement. `packTuple` runs in **O(1)** via a flat `8,112`-entry lookup grid; `unpackTierOffset` runs via binary search in `<= 12` steps.

---

## 7. Genesis Override Table (`FWOV` v1)

Reference: [`src/core/overrides.js`](../src/core/overrides.js).

Supports bounded pre-v1.0 custom phrase-to-location pinning with **zero bystander displacement**:
- **Case A (Surplus Pool Pin)**: Pins `grid_id -> P_surplus` (drawn from the `179.2B` unmapped Tier-1 Habited surplus) and marks `grid_id`'s original algorithmic `P_orig` as retired/unmapped.
- **Case B (Non-inhabited Swap)**: Records a symmetric 2-way swap `(G <-> G_sea)` so `G` receives `P_sea` and `G_sea` receives `P_orig`.

Binary format (`FWOV` v1, little-endian):
- Header (16 bytes): `magic = "FWOV"` (`4B`), `version = 1` (`u32`), `nEntries` (`u32`), `nRetired` (`u32`).
- Entries (`nEntries × 12` bytes): sorted by `grid_id`, each storing `(uint48 grid_id, uint48 phrase_id)`.
- Retired (`nRetired × 6` bytes): sorted `uint48` retired original `phrase_id` values.

---

## 8. Stage 5 — Resilient Parser & Strict Dotted Search

Reference: [`src/core/parser.js`](../src/core/parser.js), [`public/app.js`](../public/app.js).

1. **Normalization**: Lowercase, trim, split on any non-alpha delimiter (`[^a-z]+`).
2. **Strict Dotted 4words Input**: Explicit dot-separated queries (`a.b.c.d`, `/a.b.c.d`, or pasted `https://4words.app/a.b.c.d`) are treated exclusively as 4words grid lookups and **never** fall through to external place geocoders (immediately showing per-word ✓/✕ diagnostics if invalid or unmapped).
3. **Transposition Repair**: Because `Adj`, `Verb`, and `Noun` sets are strictly disjoint, scrambled orders are unambiguously reassembled, with `N1`/`N2` swap candidates ranked by Haversine distance to the user's focus coordinate.
4. **Fuzzy Typo Recovery**: When 1 word is unrecognized (or an exact decode lands `> 500 km` from `focusCoord`), Damerau-Levenshtein-1 matches (single substitution, insertion, deletion, or adjacent character swap) are searched within that slot's wordlist only and ranked by Haversine distance.
