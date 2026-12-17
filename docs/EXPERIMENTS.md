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

1. **Heavy Option A** (`eval_typed_grammar.py`, `eval_typed_a1_a2.py` — archived in commit `ce82706`): Restrict inanimate objects to only `152–237` strictly physical/spatial verbs and `465–543` universal adjectives (`0 KB`).
2. **Light Option A** (`eval_light_a.py` — archived in commit `ce82706`): Quarantine only the `154` purely mental/speech/eating/buying/wearing/craft verbs to Animate `N1`, `123` mood/personality adjs to Animate `N2`, and `25` taste adjs to Food/Plant `N2` (`0 KB`).
3. **Option B — Neural Pair-by-Pair Bitmask** (`eval_option_b_pairs.py` — archived in commit `ce82706`): Scored all **7,425,000** `(N1, Verb)` and `(Adj, N2)` pairs offline in 17 seconds using local `gpt2` (`"The {n1}" → verb` and `"The {n2} is" → adj`), packing 1-bit-per-pair lookup bitmasks.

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

### 4a. Global Top-1,000 Full-Sentence Ranker (`top1000_phrases.py` — archived in commit `ce82706`)
- Combined exact `O(K log K)` max-heap merging over top `(N1, Verb)` and `(Adj, N2)` pairs with full-sentence GPT-2 total log-probability (`"The {n1} {v} a {a} {n2}."`, using `.sum()` rather than `.mean()` to avoid multi-token subword bias).
- Produced live, storybook-quality addresses directly from our Light Option A wordlists (e.g., `dog.ate.full.meal`, `cat.took.warm.bath`, `toad.found.safe.place`, `dragon.found.safe.place`, `bird.took.long.shot`, `lion.ate.black.sheep`, `toad.knew.small.town`).

### 4b. 0-KB Top-Score Simplex (`eval_simplex.py` — archived in commit `ce82706`) — **ADOPTED**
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

---

## Experiment 5: Mental Imagery, Speech Clarity & Top/Control/Bottom-1,000 Upgrade (`v0.1-alpha → v0.2-alpha`)

**Motivation:** Auditing `v0.1-alpha` via a new **Top 1,000 / 1,000-Grid Control / Bottom 1,000** benchmark ([`scripts/eval_habited_sentences.py`](../scripts/eval_habited_sentences.py), snapshot locked in [`data/eval/baseline_v01_snapshot.json`](../data/eval/baseline_v01_snapshot.json)) exposed four structural ceilings in the `0-KB` single-template architecture:
1. **`52.9%` inanimate-subject + agentive-verb weirdness** (`sponge fed`, `photo guessed` remnants via non-mental agentive verbs).
2. **`32.1%` abstract/leak nouns** (`law`, `ego`, `sum`, human roles) and **`11.5%` predicative-only adjectives** (`alive`, `alone`, `ahead`), dragging `v0.1` Control **Mental Imagery** to `66.3/100` (`35.2%` vivid) and the Bottom-1,000 floor to `17.6/100` (`eyebath fended alone hobbyhorse`, GPT-2 `logP = -96.57`).
3. **`7.7%` cross-slot homophones** (`new/knew`, `blew/blue`, `plain/plane`) hurting spoken reliability.
4. **Hard combinatorial ceiling** of fitting `3.684T` Habited cells into a single SVO template.

**Architecture Adopted (`v0.2-alpha`):**
- **Stage 1**: Unified 6-slot globally US+UK-RP homophone-free lexicon (`build_lexicon.py`), 100%-curated safe visual adjectives (`600`), GPT-2 human-role/brand/abstract audit, and surgical/medical-suffix safety bans.
- **Option B**: 4 strictly POS-disjoint visual templates (`T1 SVO-Adj`, `T2 SVO-Adv`, `T3 Royal-Intr`, `T4 Spatial-Prep`) with offline GPT-2 + `"A painting of …"` visual-caption + PMI 3-bit DP (`neural_tables.bin`, `FWPK` v1, `3.03 MB` gz) and hard physical-verb/animate/plant guardrails.
- **C1**: 3-tier spatial mask (`FWMK` v3, `687.5 KB` raw): **Tier 1A Populated (`≤ 30 km` + Urban, `1.134T` cells)**, **Tier 1B Rural Habited (`30–75 km`, `2.553T` cells)**, and **Tier 3 Wilderness & Oceans (`28.245T` cells)**.

### Before (`v0.1-alpha`) vs. After (`v0.2-alpha`) Results

Evaluated on locked 1,000-grid Control Groups (`habited_control_1000.json`) plus exact Top-1,000 and Bottom-1,000 searches (`src/eval/sentence_metrics.js` & `scripts/eval_habited_sentences.py`, 100% live-verified via JS `FourWordsCodec`):

| Metric | `v0.1-alpha` Control 1k | **`v0.2-alpha` Tier 1A Control 1k** | Delta |
|---|---:|---:|---:|
| **Mental Imagery Mean (`0–100`)** | `66.3` | **`86.6`** | **`+20.3 pts`** |
| **Vivid Scenes (`>= 75/100`)** | `35.2%` | **`90.8%`** | **`+55.6 pp` (2.6×)** |
| **Weak Imagery (`< 50/100`)** | `~13.5%` | **`0.0%`** | **Eliminated** |
| **Bottom-1,000 Mental Imagery Floor** | `17.6` | **`66.9`** | **`+49.3 pts`** |
| **Clash-Free Rate** | `27.8%` | **`99.9%`** | **`+72.1 pp`** |
| **Inanimate-Subject + Agentive Verb** | `52.9%` | **`0.0%`** | **Eliminated** |
| **Predicative Adj / Non-NP Verb** | `11.5% / 5.1%` | **`0.0% / 0.0%`** | **Eliminated** |
| **Abstract / Leak Nouns** | `32.1%` | **`0.1%`** *(1 word: `aurora`)* | **`-32.0 pp`** |
| **Cross-Slot Homophones (US + UK-RP)** | `7.7%` | **`0.0%`** | **Eliminated** |
| **Avg Noun Concreteness (`Conc.M` / `SD`)** | `4.22 / 0.92` | **`4.53 / 0.81`** | **Higher vividness & consensus** |
| **GPT-2 Fluency Median Perplexity** | `1,615.7` | **`951.0`** | **`-41.1%`** |
| **GPT-2 Visual-Caption Median PPL** | *(new)* | **`330.3`** | *`"A vivid illustration of …"`* |
| **GPT-2 Bottom-1,000 Mean `logP` (worst)** | `-84.89` (`-96.57`) | **`-74.56`** (`-83.56`) | **`+10.33 nats` floor rescue** |

### Full `v0.2` Four-Cohort GPT-2 Fluency & Visual-Caption Snapshot

| Cohort (Live-Verified) | GPT-2 `logP` Mean | Fluency Med PPL | Visual-Caption `logP` | Visual Med PPL | Mental Imagery |
|---|---:|---:|---:|---:|---:|
| **Top 1,000 (Tier 1A)** | `-37.59` | `717.7` | `-57.45` | `258.9` | **`99.9 / 100`** |
| **Control 1,000 (Tier 1A Populated)** | `-56.39` | **`951.0`** | `-76.09` | **`330.3`** | **`86.6 / 100`** |
| **Rural Control 1,000 (Tier 1B)** | `-59.21` | `1,395.5` | `-78.83` | `426.9` | `57.5 / 100` |
| **Bottom 1,000 (Tier 1A Floor)** | `-74.56` | `615.2` | `-94.67` | `301.0` | **`66.9 / 100`** |

**Verified Bijection:** All 72 exact Tier 1 / Tier 2 / Tier 3-Core / 12 Outer-Box boundaries and `30,000` random samples pass exact round-trip and guardrail assertions in [`tests/feistel_packer_overrides.test.js`](../tests/feistel_packer_overrides.test.js), and all Mental Imagery, Speech Clarity, and Top/Control/Bottom-1,000 assertions pass in [`tests/sentence_quality.test.js`](../tests/sentence_quality.test.js).
