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


---

## Experiment 6: Sharp 2 km OSM-Kontur + English-First Spatial Audit & 5-Template Adverb-Free Storybook Upgrade (`v0.2-alpha → v0.3-alpha`)

**Motivation:** Clicking `Random populated` in `v0.2` landed on empty Mongolian steppe (`47.49853, 101.31074`, `<1 person/km²`, `supermarket.taped.royal.horn`). Auditing `v0.2`'s `tier_mask.bin` with 1,000 random samples per tier ([`pipeline/spatial_eval.py`](../pipeline/spatial_eval.py)) revealed that 30 km city disks made Tier 1A `1,134.1B` cells (`18.1M km²`) with **`33.4%` empty uninhabited waste**, forcing `N_T1A = 4,300` nouns, clunky `-ly` adverbs, and inanimate verb subjects (`paperclip flatly splashed campfire`).

### 6a. Spatial Mask Optimization (1,000 Random Points per Tier + 2.02M-Hex Global Integration)

Fused **Kontur Population H3 r6** (OSM buildings/residential + GHSL + Meta HRSL + MS Buildings), **Natural Earth 10m Urban**, **GeoNames `cities500`**, and **country-level English prevalence** at `2.05 km` tile resolution (`TILE_SIZE = 512`, `FWMK` v4, [`data/eval/spatial_mask_experiments.json`](../data/eval/spatial_mask_experiments.json)):

| Spatial Metric (1,000 random samples) | `v0.2` Tier 1A (30 km disks) | **`v0.3` Tier 1 Prime (2 km)** | `v0.3` Tier 2 Urban | `v0.3` Tier 3 Rural |
|---|---:|---:|---:|---:|
| **Cells (Billions)** | `1,134.1B` | **`67.7B` (`16.8×` sharper)** | `587.8B` | `1,291.7B` |
| **Area (`km²`)** | `18,145,499` | **`1,083,187`** | `9,403,948` | `20,667,320` |
| **Empty Waste (`<1/km²`)** | `33.4%` | **`1.2%` (`27.8×` lower)** | `1.9%` | `8.4%` |
| **Populated (`≥25/km²`) / Urban (`≥300/km²`)** | `41.5% / 17.4%` | **`90.9% / 66.2%`** | `83.9% / 55.6%` | `47.1% / 0.5%` |
| **Median Population Density (`/km²`)** | `19.1` | **`474.7` (`24.9×` denser)** | `310.2` | `42.4` |
| **English Speakers / 100B Cells** | `101.2M` | **`1,035.7M` (`10.2×`)** | `115.3M` | `19.8M` |
| **World Pop / Anglosphere Pop Covered** | `60.7% / 83.0%` | **`24.5% / 79.7%`** | `55.5% / 14.1%` | `18.0% / 1.1%` |

- **Landmark & Negative-Control Recall**: Anglosphere cities `17/17` T1, High-English hubs `13/13` T1, Global megacities `12/12` T1, Negative wilderness controls `10/10` T4 (including Mongolia steppe `47.49853, 101.31074`!). Total humanity in Tiers 1–3: **`97.9%`**.

### 6b. Adverb-Free 5-Template Storybook DP + Chain-Rule GPT-2 Unigram Fluency (`v0.2 → v0.3`)

Leveraging the **16.8× smaller Tier 1**, eliminated `-ly` adverbs globally (`adv.txt` deleted), upgraded to 5 storybook templates (`SVO-ObjAdj`, `SubjAdj-SVO`, `Royal-Intr`, `Spatial-L`, `Spatial-R`), applied 4-bit tier-gating (`Prime ∈ 9..15`, `T2 ∈ 2..3`, `T3 = 1`, `t1Thresh >= 34`), purged stationary appliances from Forces, blocked `ANIMATE_ONLY_TRANS_VERBS` from vehicles/forces, demoted plural-only prepositions (`amid/among/between`) out of Tier 1, and restored exact GPT-2 chain-rule left-word unigram fluency (`log P(a | "A")`, `log P(n1 | "The")`):

| Metric (1,000-Grid Control & Exact Extremes) | `v0.1-alpha` | `v0.2-alpha` (T1A) | **`v0.3-alpha` (T1 Prime)** | `v0.2 → v0.3` Gain |
|---|---:|---:|---:|---:|
| **Control 1k — Mental Imagery (`0–100`)** | `66.3` | `86.6` | **`94.6` (`99.6%` vivid)** | **`+8.0 pts`** |
| **Control 1k — Speech Clarity (`0–100`)** | `75.1` | `84.6` | **`89.0` (`1.68` syl)** | **`+4.4 pts`** |
| **Control 1k — Brysbaert `Conc.M` / `SD`** | `4.22 / 0.92` | `4.53 / 0.81` | **`4.72 / 0.63`** | **`+0.19 / -22% SD`** |
| **Control 1k — Clash-Free / Inanim Verb Subj** | `27.8% / 83%` | `99.9% / ~40%` | **`100.0% / 0.0%`** | **Zero clashes & 0% inanim subj** |
| **Control 1k — Exact GPT-2 Sentence `logP`** | `-61.71` | `-56.39` | **`-50.68`** | **`+5.71 nats` (`302×` prob)** |
| **Control 1k — Visual-Caption `logP`** | *(n/a)* | `-76.09` | **`-69.76`** | **`+6.33 nats` (`561×` prob)** |
| **Bottom 1k Floor — Exact GPT-2 `logP`** | `-84.89` | `-74.56` | **`-61.23`** | **`+13.33 nats` (`615,000×` prob)** |
| **Bottom 1k Floor — Visual-Caption `logP`** | *(n/a)* | `-94.67` | **`-82.67`** | **`+12.00 nats` (`163,000×` prob)** |
| **Offline `neural_tables.bin` Size (gzip)** | `0 KB` | `3.03 MB` | **`1.09 MB`** | **`-64%` smaller** |

### Full `v0.3` Five-Cohort GPT-2 Fluency & Visual-Caption Snapshot

| Cohort (Live-Verified via JS `FourWordsCodec`) | GPT-2 `logP` Mean | Fluency Med PPL | Visual-Caption `logP` | Visual Med PPL | Mental Imagery |
|---|---:|---:|---:|---:|---:|
| **Top 1,000 (Tier 1 Prime)** | `-36.15` | **`520.1`** | `-55.03` | **`221.6`** | **`100.0 / 100`** |
| **Control 1,000 (Tier 1 Prime)** | **`-50.68`** | **`917.8`** | **`-69.76`** | **`321.8`** | **`94.6 / 100`** |
| **Urban Control 1,000 (Tier 2 Global Urban)** | `-54.53` | `1,171.5` | `-73.55` | `353.4` | **`86.3 / 100`** |
| **Rural Control 1,000 (Tier 3 Rural)** | `-57.42` | `1,123.3` | `-76.64` | `358.9` | `74.8 / 100` |
| **Bottom 1,000 (Tier 1 Prime Floor)** | **`-61.23`** | `1,660.7` | **`-82.67`** | `535.7` | **`70.5 / 100`** |

**Verified Bijection & Regression Coverage:** All 48 JS tests (`tests/*.test.js` including `40,000` random samples + exact segment boundaries + `5,000` live-verified GPT-2 tuples), 5 Python tests, and 12 Playwright Desktop/Mobile E2E tests (`e2e/map.spec.js`) pass 100%.

---

## Experiment 7: 4-Dataset 10-Year-Old Animal Lexicon (`v0.3.1`) + 6-Dataset Lancaster Sensorimotor & 4-Axis GPT-2 Concrete Verb Lexicon (`v0.3.2`)

**Motivation:** After `v0.3-alpha`, auditing Slot 1 animals and Slot 2 verbs against child-acquisition & sensorimotor psycholinguistic norms exposed two clear gaps:
1. **`v0.3.1` Animals ([`pipeline/build_animals_lexicon.py`](../pipeline/build_animals_lexicon.py) → [`animals_scored.tsv`](../data/generated/animals_scored.tsv))**: Intersecting Princeton WordNet (`animal.n.01`) + SUBTLEX-UK (`CBBC`/`CBeebies`) + Kuperman (2012) AoA + Brysbaert (2019) Prevalence rescued `43` animals from inanimate `N_OBJ` and discovered `55` brand-new 10-year-old animals (`lamb`, `toad` [freed by yielding `towed`], `orca`, `narwhal`, `capybara`, `dalmatian`, `clownfish`, `wildebeest`, `corgi`, `budgie`, `marlin`, `robin`, `minnow`, `kingfisher`, `tarantula`, `bulldog`), expanding `N_ANIM_COUNT` from `275 → 345`.
2. **`v0.3.2` Verbs & Spatial Preps ([`pipeline/build_verbs_lexicon.py`](../pipeline/build_verbs_lexicon.py) → [`verbs_scored.tsv`](../data/generated/verbs_scored.tsv))**: Intersecting Princeton WordNet (`data.verb` 15 supersenses + 35 subcategorization frames) + SUBTLEX-UK (`CBBC`/`CBeebies` + `DomPoS`/`DomPoSLemma`) + Kuperman AoA + Brysbaert (2019) Prevalence & (2014) Concreteness + **Lancaster Sensorimotor Norms (Lynott et al., 2020)** (`Visual`, `Haptic`, `Auditory`, `Hand_arm`, `Foot_leg`, `Mouth`, `Torso`) + an **offline 4-axis GPT-2 prober** (active-verb vs. participial-adjective, transitivity vs. intransitive/prep/clause, inanimate physical subject, neutral `"She {v} the"` object-class affinity):
   - Purged all rare adult jargon (`bridged`, `bolstered`, `gilded`, `spanned`, `flanked`, `embossed`, `adorned`, `veiled`, `cloaked`, `tethered`, `latched`, `sifted`, `pried`) and participial `-ed` adjectives (`striped`, `speckled`, `curved`, `arched`, `angled`, `padded`, `scented`, `perfumed`) from `V_PHYS` / `V_PRIME`.
   - Tightened `V_PHYS` (`100 → 80`) to 100% 10yo-verified inanimate-capable physical verbs, expanded `V_AGENT_PRIME` (`170 → 200`, `V_PRIME = 280` total) with `59` brand-new (`lit`, `kicked`, `hugged`, `poured`, `planted`, `followed`, `cuddled`, `sliced`, `diced`, `sketched`, `squished`, `crafted`, `decorated`, `delivered`, `unwrapped`, `harvested`, …) and `57` promoted (`chased`, `polished`, `knitted`, `chopped`, `repaired`, `paddled`, `nibbled`, `munched`, `tickled`, `stacked`, `unlocked`, …) everyday concrete verbs, upgraded `VI_PRIME` (`150`) with `40` vivid intransitives (`jumped`, `walked`, `ran`, `galloped`, `sparkled`, `glittered`, `purred`, `quacked`, `soared`, `rumbled`, `stumbled`, `chuckled`, `blossomed`, `fluttered`, `pranced`, `waved`, …), and upgraded `atop → upon` in `prep.txt`.
   - Fixed a `word_filters.py` heuristic bug that had falsely banned `poured` (`-oured`) and `squished` (`-shed`), and wired data-driven verb guardrails & Lancaster imagery priors into `build_neural_tables.py` (`0.95 MB` gz).

| Benchmark Cohort & Metric | `v0.3-alpha` | `v0.3.1` (Animals) | **`v0.3.2` (Animals + Verbs)** | `v0.3.1 → v0.3.2` Delta |
|---|---:|---:|---:|---:|
| **Control 1k (T1 Prime) — Mental Imagery** | `94.6` (`99.6%` vivid) | `95.0` (`99.8%` vivid) | **`94.9`** (`99.7%` vivid) | `-0.1` (100% Clash-Free!) |
| **Control 1k (T1 Prime) — Clash-Free Rate** | `100.0%` | `99.9%` | **`100.0%`** | **`+0.1 pp` (0 clashes)** |
| **Control 1k (T1 Prime) — GPT-2 `logP`** | `-50.68` | `-50.53` | **`-50.44`** | **`+0.09 nats`** |
| **Control 1k (T1 Prime) — Visual-Caption `logP`** | `-69.76` | `-69.54` | **`-69.53`** | **`+0.01 nats`** |
| **Urban Ctrl 1k (T2 Urban) — GPT-2 `logP`** | `-54.53` | `-54.34` | **`-54.17`** | **`+0.17 nats`** |
| **Urban Ctrl 1k (T2 Urban) — Visual-Caption `logP`** | `-73.55` | `-73.62` | **`-73.26`** | **`+0.36 nats`** |
| **Bottom 1k Floor (T1 Prime) — GPT-2 `logP`** | `-61.23` | `-59.58` | **`-58.87`** | **`+0.71 nats` (`2.0×` prob!)** |
| **Bottom 1k Floor (T1 Prime) — Visual-Caption `logP`** | `-82.67` | `-80.76` | **`-79.37`** | **`+1.39 nats` (`4.0×` prob!)** |
| **Offline `neural_tables.bin` Size (gzip)** | `1.09 MB` | `1.09 MB` | **`0.95 MB`** | **`-13%` smaller** |

---

## Experiment 8: Expansion-First 6-Dataset + Lancaster + 4-Axis GPT-2 Adjective Lexicon (`v0.3.3`)

**Motivation:** Rather than over-cutting `adj.txt`, we applied the same 6-dataset psycholinguistic + Lancaster Sensorimotor + 4-axis offline GPT-2 prober ([`pipeline/build_adjs_lexicon.py`](../pipeline/build_adjs_lexicon.py) → [`adjs_scored.tsv`](../data/generated/adjs_scored.tsv)) across all `16,352` WordNet adjectives with an **expansion-first** goal: keep almost all strong existing adjectives (`241/290`, `83.1%`), gently demote only ~28 genuinely archaic/stiff words (`russet`, `spry`, `cobalt`, `tranquil`, `robust`, `musky`, `balmy`, `mauve`, `topaz`, `meek`, `dewy`, `homey`, `bland`, `dull`, `fond`, `spun`), rescue ~100 simple everyday adjectives trapped in T2–T4, add ~60 missing everyday 10-year-old adjectives (including `sweet`, `straight`, and `iron` via 3 surgical low-value noun yields `suite`/`strait`/`ion`), and expand the Tier 1 Prime adjective pool by **`+40%`** (`290 → 405`, 100% 10yo-verified across `175 R1_UNIV + 55 R1_MOOD + 145 R2_UNIV + 30 R2_TASTE`; scored core `440 → 480`).

**Key Discovery (Capacity-Driven Quality Lift):** Expanding Tier 1 Prime adjectives from `290 → 405` grew total Prime-eligible capacity (`S >= 34`) from `69.81B → 96.43B`, enabling `build_neural_tables.py` to automatically tighten all 5 Tier 1 DP thresholds from `[34, 34, 34, 34, 34]` → **`[36, 37, 35, 35, 35]`** — pruning the weakest `26B` Prime combinations while preserving all `345` verified animals, `280` Prime transitive verbs, `150` Prime intransitives, and `26` prepositions bit-for-bit!

| Benchmark Cohort & Metric (1,000 live-verified phrases each) | `v0.3.2` (Animals + Verbs) | **`v0.3.3` (+40% Expanded Prime Adjs)** | `v0.3.2 → v0.3.3` Delta |
|---|---:|---:|---:|
| **Control 1k (T1 Prime) — Mental Imagery** | `94.9` (`99.7%` vivid) | **`95.2`** (`99.9%` vivid) | **`+0.3 pts` (`+0.2 pp` vivid)** |
| **Control 1k (T1 Prime) — GPT-2 `logP`** | `-50.44` | **`-49.40`** (medPPL `933.6`) | **`+1.04 nats` (`2.8×` prob!)** |
| **Control 1k (T1 Prime) — Visual-Caption `logP`** | `-69.53` | **`-68.26`** (visPPL `312.6`) | **`+1.27 nats` (`3.6×` prob!)** |
| **Urban Ctrl 1k (T2 Urban) — Mental Imagery** | `86.3` | **`87.3`** (`90.4%` vivid) | **`+1.0 pts`** |
| **Urban Ctrl 1k (T2 Urban) — GPT-2 / Visual `logP`** | `-54.17 / -73.26` | **`-54.08 / -73.14`** | **`+0.09 / +0.12 nats`** |
| **Rural Ctrl 1k (T3 Rural) — GPT-2 / Visual `logP`** | `-57.42 / -76.46` | **`-57.21 / -76.09`** | **`+0.21 / +0.37 nats`** |
| **Bottom 1k Floor (T1 Prime) — GPT-2 `logP`** | `-58.87` | **`-57.38`** | **`+1.49 nats` (`4.4×` prob!)** |
| **Bottom 1k Floor (T1 Prime) — Visual-Caption `logP`** | `-79.37` | **`-79.02`** | **`+0.35 nats`** |
| **Bottom 1k Floor (T1 Prime) — Mental Imagery** | `71.6` | **`72.6`** | **`+1.0 pts`** |
| **Top 1k Ceiling (T1 Prime) — GPT-2 / Visual `logP`** | `-36.85 / -55.89` | **`-36.48 / -55.17`** | **`+0.37 / +0.72 nats`** |
| **Offline `neural_tables.bin` Size (gzip)** | `0.95 MB` | **`1.02 MB`** (`3.95 MB` raw) | `+70 KB` for `+40` scored adjs |

---

## Experiment 9: 6-Dataset + WordNet 26-Supersense + 4-Axis GPT-2 Concrete Noun Lexicon (`v0.3.4`)

**Motivation:** With Animals (`v0.3.1`), Verbs & Preps (`v0.3.2`), and Adjectives (`v0.3.3`) all 100% 10-year-old verified, auditing the remaining non-animal noun blocks (`N_FORCE`, `N_FOOD`, `N_OBJ`) revealed `109` pure non-concrete leaks in Tier 1 Prime (`nudge`, `bite`, `golf`, `hockey`, `lesion`, `clot`, `cognac`, `auntie`, `smirk`, `hemlock`, `current`, `present`) alongside `121+` trapped 10yo concrete nouns (`helicopter`, `motorcycle`, `telescope`, `wheelbarrow`, `cauliflower`, `wildflower`, `chocolate`, `farmhouse`, `riverbank`, `skyscraper`, `xylophone`) and iconic missing countable & storybook mass nouns (`cloud`, `storm`, `ocean`, `sea`, `sky`, `water`, `snow`, `rain`, `ice`, `sand`, `mud`, `honey`, `milk`, `bread`, `cheese`, `soup`, `butter`, `tea`).

**Implementation ([`pipeline/build_nouns_lexicon.py`](../pipeline/build_nouns_lexicon.py) → [`nouns_scored.tsv`](../data/generated/nouns_scored.tsv)):**
- Intersected all ~60k WordNet single-word nouns and 26 lexicographer supersenses with SUBTLEX-UK (`CBBC`/`CBeebies`), Kuperman AoA, Brysbaert 2019 Prevalence, Brysbaert 2014 Concreteness (`Conc.M >= 3.85`, `>= 4.25` for non-concrete primary senses), Lancaster Sensorimotor Norms, and a 4-axis offline GPT-2 noun prober.
- Preserved all `345` animals, `405` Prime adjectives, `280` Prime transitive verbs, `150` Prime intransitives, and `26` prepositions bit-for-bit; deduplicated homophones globally by merit score (`beach > beech`, `flower > flour`, `tea` unlocked by yielding golf `tee`).
- Expanded active Tier 1 Prime nouns from `2,081` → **`2,300`** (`345` Anim + `135` Force + `345` Food + `1,475` Concrete Objects, `100%` 10yo-verified, zero manual `PRIME_NOUN_EXCLUSIONS`), raising Tier 1 Prime-only capacity (`S >= 34`) to `112.24B` and tightening all 5 Tier 1 DP thresholds to **`S >= [36, 38, 40, 36, 36]`**!

| Benchmark Cohort & Metric (1,000 live-verified phrases each) | `v0.3-alpha` | `v0.3.3` (+Adjs) | **`v0.3.4` (All 5 Slots 100% 10yo)** | `v0.3-alpha → v0.3.4` Cumulative |
|---|---:|---:|---:|---:|
| **Control 1k (T1 Prime) — Mental Imagery** | `94.6` (`99.6%` vivid) | `95.2` (`99.9%` vivid) | **`95.1`** (`99.9%` vivid, **`100%`** Clash-Free!) | **`+0.5 pts`** |
| **Control 1k (T1 Prime) — GPT-2 `logP`** | `-50.68` | `-49.40` | **`-49.22`** (med `-49.26`) | **`+1.46 nats` (`4.3×` prob!)** |
| **Control 1k (T1 Prime) — Visual-Caption `logP`** | `-69.76` | `-68.26` | **`-68.18`** (visPPL `321.0`) | **`+1.58 nats` (`4.9×` prob!)** |
| **Urban Ctrl 1k (T2 Urban) — GPT-2 `logP`** | `-54.53` | `-54.08` | **`-54.07`** | **`+0.46 nats`** |
| **Rural Ctrl 1k (T3 Rural) — GPT-2 / Visual `logP`** | `-57.42 / -76.64` | `-57.21 / -76.09` | **`-56.92 / -75.96`** | **`+0.50 / +0.68 nats`** |
| **Bottom 1k Floor (T1 Prime) — GPT-2 `logP`** | `-61.23` | `-57.38` | **`-56.21`** (medPPL `756.7`!) | **`+5.02 nats` (`151×` prob!!)** |
| **Bottom 1k Floor (T1 Prime) — Visual-Caption `logP`** | `-82.67` | `-79.02` | **`-78.49`** (visPPL `353.2`!) | **`+4.18 nats` (`65×` prob!!)** |
| **Bottom 1k Floor (T1 Prime) — Structural Imagery / Clash-Free** | `70.5` | `72.6` (`83.7%`) | **`74.3` (`100.0%` Clash-Free!!)** | **`+3.8 pts` (`0` clashes!)** |
| **Top 1k Ceiling (T1 Prime) — GPT-2 / Visual `logP`** | `-36.15 / -55.03` | `-36.48 / -55.17` | **`-36.46 / -55.15`** | **`100.0/100` Imagery** |
| **Offline `neural_tables.bin` Size (gzip)** | `1.09 MB` | `1.02 MB` | **`1.01 MB`** (`3.95 MB` raw) | **`-7%` smaller** |
