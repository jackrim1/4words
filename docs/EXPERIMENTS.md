# 4words Experiment & Benchmark Log

Every major wordlist, geography, grammar, and packing change in `4words` is evaluated head-to-head against our **locked 2,000-grid Control Group** ([`data/eval/control_group.json`](../data/eval/control_group.json): 1,000 fixed 4m Land `gridId`s + 1,000 fixed 4m Ocean `gridId`s, built by [`scripts/build_control_group.mjs`](../scripts/build_control_group.mjs)) before promoting to production.

This log records what worked, what failed, and the quantitative evidence behind each decision.

---

## Experiment 1: Psycholinguistic Word Scoring & Irregular Verbs (Rounds 1–5)

**Goal:** Eliminate obscure/archaic words, noun-stem-inflated denominal verbs (`sided`, `roofed`, `windowed`, `canned`), and awkward long words while keeping `N1 + Verb + Adj + N2` vivid, short, and concrete.

**Key Findings:**
- **Round 1 (Baseline vs. Smooth Merit)**: Replacing raw Brysbaert ordering + `/usr/share/dict/web2` ocean filler with smooth Brysbaert + CMUdict brevity scoring (`pipeline/word_scoring.py`) removed all gibberish words even in Tier 2.
- **Round 2 (True Verb POS Lookup)**: `verb_brys_lookup()` stopped denominal verbs (`sided`, `roofed`, `canned`, `willed`) from borrowing their high-frequency noun/modal stems, lifting true-verb rate from **`63.3% → 98.2%`**.
- **Round 3 (Hard Concreteness Cliff — FAILED & REVERTED)**: Hard-gating Land nouns at `Conc.M >= 3.55` discarded short, well-known everyday words and scraped rare 10–12 char compounds from lower ranks, *dropping* `all ≤ 8 chars` from **`64.3% → 48.8%`**. Replaced with smooth concreteness weighting + animate-creature & everyday-object bonuses.
- **Round 4 (Short Irregular Past Verbs + Animate Priority)**: Admitting 55 explicitly audited, unambiguous transitive irregular past verbs (`found`, `built`, `held`, `made`, `took`, `gave`, `ate`, `wore`, `drove`, `flew`) and boosting short familiar animate creatures (`dog` #0, `cat` #2, `fox` #8, `owl`, `otter`, `parrot`) made mini-sentences dramatically shorter and more natural.

---

## Experiment 2: Geographic Tier Redefinition — Land (`9.41T`) vs. Habited (`≤ 75 km`, `3.68T`)

**Question:** Can we shrink Tier 1 without excluding rural homes, trails, coastlines, or national parks?

**Setup:** Intersect Natural Earth 50m Land (+4 km coast) with spherical disks of radius `R` around 6,488 Natural Earth 10m settlements (`pop_max >= 5,000`, `lat > -60°`).

| Geography Definition | Tier 1 Cells | Tier 2 Cells | Coverage Check |
|---|---:|---:|---|
| All Land + 4 km Coast | `9.413T` | `22.519T` | Wastes 61% of Tier 1 on Antarctica, Sahara, deep Amazon, Siberia, Outback |
| **Habited `≤ 75 km` (Adopted)** | **`3.684T`** | **`28.248T`** | Keeps **all** cities, towns, Ben Nevis, Lake District, Cornwall, Zermatt, rural Kansas, Hokkaido; moves extreme wilderness to Tier 2 |
| Habited `≤ 50 km` | `2.170T` | `29.763T` | Covers most populated areas, slightly tighter on remote rural parks |

**Result on 1,000 Habited vs. Original Land Baseline (Control Group):**
- Avg word length: **`6.73 → 6.02`** chars
- Avg syllables: **`2.05 → 1.73`**
- All 4 words ≤ 8 chars: **`44.5% → 83.7%`**
- All 4 words ≤ 7 chars: **`21.3% → 51.5%`**
- Known `≥ 95%`: **`80.3% → 92.5%`**
- Spoken `SUBTLEX ≥ 50`: **`55.3% → 71.5%`**
- True transitive verb POS: **`63.3% → 98.2%`**
- Mask size: `388.1 KB` (`149,824` runs, `0.74s` build time).

---

## Experiment 3: Pair Matchability — Typed Grammar (Option A) vs. GPT-2 Bitmask (Option B)

**Motivation:** Even with great single words, independent slot sampling produced jarring semantic mismatches like `"photo guessed rustic okra"` (an inanimate photo cannot guess) or `"drowsy computer"` / `"crispy spoon"`.

We benchmarked **three architectures** on the exact same **396 Habited (`≤ 75 km`) control grids**:

1. **Heavy Option A** ([`scripts/eval_typed_grammar.py`](../scripts/eval_typed_grammar.py), [`scripts/eval_typed_a1_a2.py`](../scripts/eval_typed_a1_a2.py)): Restrict inanimate objects to only `152–237` strictly physical/spatial verbs and `465–543` universal adjectives (`0 KB`).
2. **Light Option A** ([`scripts/eval_light_a.py`](../scripts/eval_light_a.py)): Quarantine only the `154` purely mental/speech/eating/buying/wearing/craft verbs to Animate `N1`, `123` mood/personality adjs to Animate `N2`, and `25` taste adjs to Food/Plant `N2` (`0 KB`).
3. **Option B — Neural Pair-by-Pair Bitmask** ([`scripts/eval_option_b_pairs.py`](../scripts/eval_option_b_pairs.py)): Scored all **7,425,000** `(N1, Verb)` and `(Adj, N2)` pairs offline in 17 seconds using local `gpt2` (`"The {n1}" → verb` and `"The {n2} is" → adj`), packing 1-bit-per-pair lookup bitmasks.

### Results (396 Exact Habited Control Grids)

| Variant | Extra Download | Avg Len | All ≤ 8 chars | Mental-Verb Clash | Mood-Adj Clash | Food-Adj Clash |
|---|---:|---:|---:|---:|---:|---:|
| Cleaned LIVE (`≤ 75 km` flat box) | `0 KB` | `6.02` | `82.3%` | `23.2%` | `17.9%` | `3.8%` |
| Heavy Option A (`≤ 75 km`, `237` obj verbs) | `0 KB` | `6.65` | `49.7%` | `0.0%` | `0.0%` | `0.0%` |
| **Light Option A (`≤ 75 km`, Adopted)** | **`0 KB`** | **`6.21`** | **`77.8%`** | **`0.0%`** | **`0.0%`** | **`0.0%`** |
| Option B1 (`≤ 75 km`, GPT-2 top 58–84%) | `324–742 KB gz` | `6.35` | `68.9%` | `~8%` | `~6%` | `~1%` |
| Option B2 (`≤ 50 km`, GPT-2 top 45–66%) | `441–698 KB gz` | `6.32` | `66.9%` | `~6%` | `~4%` | `~1%` |

### Key Technical Lessons from Option B (GPT-2 Pair Scoring)
1. **GPT-2 BPE First-Token Pitfall**: Measuring only the first BPE token of multi-token target words inflated verbs like `buttered` (`[' but', 'tered']`), `soothed` (`[' so', 'ot', 'hed']`), and `wagged` (`[' w', 'agged']`) into the top 36% across all nouns. Filtering to exact single-token targets eliminated this artifact immediately (`photo + guessed` dropped to the bottom 12%; `dog + ate` hit 99.9%).
2. **Hard Combinatorial Ceiling for Pair Bitmasks**: To hold `3.68 trillion` unique phrases from `N` nouns, average valid pairs per noun must satisfy:
   $$\text{Avg Verbs per } N_1 \times \text{Avg Adjs per } N_2 \ge \frac{3.68\text{ trillion}}{N^2}$$
   Even at `N = 4,800` nouns (`N² = 23M`), you still must retain **~300+ verbs and ~450+ adjs per noun** — far more than an arbitrary object naturally takes in English. Only an urban-only tier (`~100–250B` cells) has enough selectivity for individual pair bitmasks to feel consistently idiomatic, which violates ADR-003.
3. **Winner:** **Light Option A** wiped out `100%` of mental-verb, mood-adj, and food-adj clashes at **`0 KB`** cost without bloating the noun list.

---

## Experiment 4: Global Top-1,000 Ranker & 0-KB Top-Score Simplex

**Question:** Can we rank 4-word phrases globally and fill Habited with the highest-scoring phrases without brute-forcing 3.85 trillion combinations or shipping a lookup table?

### 4a. Global Top-1,000 Full-Sentence Ranker ([`scripts/top1000_phrases.py`](../scripts/top1000_phrases.py))
- Combined exact `O(K log K)` max-heap merging over top `(N1, Verb)` and `(Adj, N2)` pairs with full-sentence GPT-2 total log-probability (`"The {n1} {v} a {a} {n2}."`, using `.sum()` rather than `.mean()` to avoid multi-token subword bias).
- Produced live, storybook-quality addresses directly from our Light Option A wordlists (e.g., `dog.ate.full.meal`, `cat.took.warm.bath`, `toad.found.safe.place`, `dragon.found.safe.place`, `bird.took.long.shot`, `lion.ate.black.sheep`, `toad.knew.small.town`).

### 4b. 0-KB Top-Score Simplex ([`scripts/eval_simplex.py`](../scripts/eval_simplex.py)) — **ADOPTED**
Instead of a flat 4D rectangular box (where 4 borderline words can combine into a clunky Habited phrase), we partitioned the existing sorted semantic blocks into rank-derived merit bands (`13 × 6 × 8 × 13 = 8,112` disjoint 4D boxes) and filled Tier 1 with every Typed-Grammar-valid box satisfying `score(n1) + score(v) + score(a) + score(n2) + animBonus >= 19` (capped at `N < 6,000`).

| Metric (396 Exact Habited Control Grids) | Light Option A Box | **0-KB Top-Score Simplex** | Delta |
|---|---:|---:|---:|
| Avg word length | `6.25` chars | **`6.05` chars** | **`-0.20` chars** |
| All 4 words ≤ 7 chars | `38.9%` | **`42.7%`** | **`+3.8%`** |
| Heavy combos (`2+` words `≥ 8` chars) | `17.2%` | **`10.9%`** | **`-37%`** |
| Animate creature as Subject (`N1`) | `10.1%` | **`16.9%`** | **`+67%`** |
| Everyday spoken words (`SUBTLEX ≥ 50`) | `59.5%` | **`66.3%`** | **`+6.8%`** |
| Known `≥ 95%` | `82.4%` | **`83.3%`** | **`+0.9%`** |
| Extra client download | `0 KB` | **`0 KB`** | **Identical (`468.0 KB` raw)** |

**Verified Bijection:** All `8,112` box boundary transitions (`16,224` endpoints) and `50,000` random samples across Tier 1 (`3,863,539,638,880` phrases) and Tier 2 (`28,645,135,361,120` phrases) pass exact round-trip and `N1 != N2` checks in `tests/feistel_packer_overrides.test.js`.
