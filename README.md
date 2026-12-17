# 4words

> **Status: Testnet `v0.2-alpha` (Pre-Genesis)** — Live at [**https://4words.app**](https://4words.app) (foundation site: [**https://4words.foundation**](https://4words.foundation)). Wordlists, neural tables, seed, and grid mappings are active prototypes and **will rotate** prior to the immutable `v1.0.0` Genesis Freeze.

**4words** is an open-source, 100% client-side offline, human-memorable 4-word geo-addressing protocol over a **4m × 4m global WGS84 grid**, optimized for **mental imagery, sentence-ness, memorability, and spoken clarity**.

Instead of What3Words' 40,000-word dictionary of disconnected words, `4words` maps every square to one of **4 strictly POS-disjoint, vivid English visual templates** with **zero cross-slot homophones** and **zero inanimate-doing-human-verb weirdness**:

```text
T1 (SVO-Adj)      : Noun1 + PastVerb + Adj + Noun2        e.g. cat.ate.large.tree  |  dinghy.blocked.lively.market
T2 (SVO-Adv)      : Noun1 + Adv(-ly) + PastVerb + Noun2   e.g. chicken.easily.picked.olive
T3 (Royal-Intr)   : Adj1 + Adj2 + Noun + IntrVerb         e.g. big.black.bear.fell  |  grand.quartz.dragon.vanished
T4 (Spatial-Prep) : Adj + Noun1 + Prep + Noun2            e.g. pink.container.over.dumbbell  |  pristine.valley.inside.hallway
```

Every 4m square in **Tier 1A · Populated & Visited Earth (`≤ 30 km` from settlements + urban polygons)** is filled via an exact **3-Bit Offline GPT-2 + Mental Imagery DP Packer** (`neural_tables.bin`, `~3.0 MB` gzipped) over **4,300 ultra-concrete nouns** (`avg Conc.M = 4.53/5.0`, `90.8%` vivid scenes, `99.9%` clash-free), while **Tier 1B · Rural Habited (`30–75 km`)** uses guardrailed concrete scenes and **Tier 2 · Wilderness & Oceans** maps to the exact disjoint complement.

---

## Quick Start

Requires **Node.js 22+** (zero external npm runtime dependencies).

```bash
# Run the full JavaScript test suite (41 tests: grid, 3-tier mask, Feistel, 4-template neural DP packer,
# overrides, Stage 5 speech parser, Mental Imagery + Speech Clarity + Top/Control/Bottom 1,000, failsafes, server)
npm test

# Run Mental Imagery, Speech Clarity & Top/Control/Bottom 1,000 sentence-quality suite only
npm run test:sentences

# Run Python word-filter & safety unit tests (5 tests)
python3 -m unittest discover -s pipeline -p "test_*.py"

# Start the local interactive map server on http://127.0.0.1:3456
npm start

# Build static production bundles (dist/codes & dist/foundation with SHA-256 cache busting)
npm run build

# Recompute full offline GPT-2 fluency + visual-caption benchmark (Top 1k / Control 1k / Bottom 1k)
npm run eval:sentences
```

Open `http://127.0.0.1:3456` (or [**https://4words.app**](https://4words.app)) to:
- Auto-locate your current 4m × 4m square on mobile or desktop with live GPS tracking.
- Search any place, postcode, street, `lat, lon`, dotted 4words address (`a.b.c.d` or pasted URL), or **natural spoken sentence** (`"the big black bear fell"` — optional `"the/a/an"` articles are stripped automatically).
- Share clean path URLs like `https://4words.app/grand.quartz.dragon.vanished` (no `#`).
- Zoom in (`z18+`) to view the razor-straight 4m × 4m grid overlay and test Stage 5 word-order repair, orthographic typo recovery, and **1-phoneme speech recovery** (e.g. `threw` ↔ `drew`).

---

## How It Works (5 Deterministic Stages)

```mermaid
flowchart LR
  LL["(lat, lon)"] --> S1["Stage 1: WGS84 4m Zoned Grid"]
  S1 --> GID["grid_id (uint48)"]
  GID --> S2["Stage 2: 3-Tier Mask (Populated / Rural / Wilderness)"]
  S2 --> S3["Stage 3: 8-Round SipHash Feistel"]
  S3 --> OV["Genesis Override?"]
  OV --> S4["Stage 4: 4-Template 3-Bit Neural + Imagery DP Packer"]
  S4 --> PH["4words Phrase"]
```

- **Exact 1-to-1 bijection**: `decode(encode(grid_id)) === grid_id` across all `31,932,662,014,442` 4m × 4m Earth cells (`N1 != N2` mathematically guaranteed).
- **3-Tier Geography (`tier_mask.bin`, `FWMK` v3, `687.5 KB` raw / `341 KB` gz)**:
  - **Tier 1 (Tier 1A · Populated & Visited `≤ 30 km` + Urban)**: `1,134,093,664,256` cells, `1,239,309,012,624` capacity (`+105.2B` surplus for zero-displacement Genesis pins).
  - **Tier 2 (Tier 1B · Rural Habited `30–75 km`)**: `2,553,118,100,480` cells, `2,708,615,655,339` capacity (`+155.5B` surplus).
  - **Tier 3 (Tier 2 · Wilderness & Oceans)**: `28,245,450,249,706` cells, `29,177,118,932,037` capacity (`+931.7B` headroom).
- **4-Template 3-Bit Neural + Mental Imagery DP (`neural_tables.bin`, `FWPK` v1, `6.14 MB` raw / `3.03 MB` gz)**:
  - Precomputed offline from local GPT-2 fluency + `"A painting of …"` visual-caption log-probs + Brysbaert concreteness/consensus + hard semantic guardrails.
  - Eliminates **`100%`** of inanimate-agentive clashes (`52.9% → 0.0%`), predicative-only adjective clashes (`11.5% → 0.0%`), non-NP verb clashes (`5.1% → 0.0%`), and global US+UK-RP cross-slot homophones (`7.7% → 0.0%`).
  - Lifts Tier 1A Control **Mental Imagery from `66.3 → 86.6/100`** (`35.2% → 90.8%` vivid scenes) and cuts GPT-2 median perplexity by **`-41.1%`** (`1,615.7 → 951.0`).
- **Speech-Resilient Stage 5 Parsing**:
  - Pairwise-disjoint 6-slot vocabulary (`Prep / Adv / Adj / Verb / VerbIntr / Noun`) yields unique template identification under arbitrary word-order scrambling, optional spoken article stripping (`the/a/an`), Damerau-Levenshtein-1 typo recovery, and **1-phoneme ARPAbet speech recovery** via `phonemes.tsv`.

---

## Documentation

- [AGENTS.md](./AGENTS.md) — Repo map, commands, and non-negotiable invariants for AI coding agents.
- [docs/SPEC.md](./docs/SPEC.md) — Living technical specification, exact formulas, 4-template blocks, and binary formats (`FWMK` v3, `FWPK` v1, `FWOV` v1).
- [docs/DECISIONS.md](./docs/DECISIONS.md) — Architecture Decision Records (`ADR-001` through `ADR-016`).
- [docs/EXPERIMENTS.md](./docs/EXPERIMENTS.md) — Controlled A/B benchmark log including `v0.1 → v0.2` Top-1,000 / Control-1,000 / Bottom-1,000 Mental Imagery, Speech Clarity, and GPT-2 Visual-Caption benchmarks.
- [docs/WORDLIST_POLICY.md](./docs/WORDLIST_POLICY.md) — 6-slot linguistic, global homophone, UK/US parity, mental-imagery, and safety curation rules + red-team workflow.
- [docs/DEPLOYMENT.md](./docs/DEPLOYMENT.md) — Cloudflare Pages deployment, content-hash cache busting, and keyless failsafe architecture.
- [CONTRIBUTING.md](./CONTRIBUTING.md) — Local workflow, AI-assisted PR guidelines, and roadmap to `v1.0.0`.

## Target Licence

- **Code**: Dual-licensed under MIT / Apache-2.0.
- **Wordlists, Tier Mask, Neural Tables & Specification**: CC0 / CC-BY-4.0.
