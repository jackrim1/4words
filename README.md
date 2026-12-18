# 4words

> **Status: Testnet `v0.3-alpha` (Pre-Genesis)** — Live at [**https://4words.app**](https://4words.app) (foundation site: [**https://4words.foundation**](https://4words.foundation)). Wordlists, neural tables, seed, and grid mappings are active prototypes and **will rotate** prior to the immutable `v1.0.0` Genesis Freeze.

**4words** is an open-source, 100% client-side offline, human-memorable 4-word geo-addressing protocol over a **4m × 4m global WGS84 grid**, optimized for **mental imagery, sentence-ness, memorability, and spoken clarity**.

Instead of What3Words' 40,000-word dictionary of disconnected words, `4words` maps every square to one of **5 adverb-free storybook English templates** over 5 strictly disjoint, globally homophone-free wordlists — with **zero `-ly` adverbs**, **zero inanimate verb subjects in Tier 1**, and **zero plural-only prepositions in Tier 1**:

```text
T1 (SVO-ObjAdj)  : Noun1 + PastVerb + Adj + Noun2     e.g. cat.ate.large.apple  |  scarlet.seal.captured.sushi
T2 (SubjAdj-SVO) : Adj + Noun1 + PastVerb + Noun2     e.g. little.cat.ate.banana  |  fancy.poodle.held.seahorse
T3 (Royal-Intr)  : Adj1 + Adj2 + Noun + IntrVerb      e.g. big.black.bear.fell  |  loud.crimson.beetle.wobbled
T4 (Spatial-L)   : Adj + Noun1 + Prep + Noun2         e.g. big.waterfall.into.dome  |  light.track.near.planter
T5 (Spatial-R)   : Noun1 + Prep + Adj + Noun2         e.g. beehive.under.white.mural  |  glacier.under.icy.whale
```

Every 4m square in **Tier 1 · Prime Populated (`67.7B` cells — 16.8× sharper than `v0.2`, only `1.2%` empty waste)** is carved at **2 km resolution** from **Kontur Population H3 r6** (fusing OpenStreetMap buildings/residential + GHSL + Meta HRSL + MS Buildings) + **Natural Earth 10m Urban** + **GeoNames `cities500`** with English-prevalence prioritization, and filled via a **4-Bit Chain-Rule GPT-2 + Mental Imagery DP Packer** (`neural_tables.bin`, `1.09 MB` gz) achieving **`94.6 / 100` Mental Imagery (`99.6%` vivid scenes)** and **`100.0%` clash-free** phrasing.

---

## Quick Start

Requires **Node.js 22+** (zero external npm runtime dependencies; Playwright is a dev-only browser test runner).

```bash
# Run the full JavaScript test suite (48 tests: grid, 4-tier 2 km mask, Feistel, 5-template 4-bit DP packer,
# overrides, Stage 5 speech parser, Mental Imagery + Speech Clarity + Top/Control/Bottom 1,000, directions, failsafes, server)
npm test

# Run Mental Imagery, Speech Clarity & Top/Control/Bottom 1,000 sentence-quality suite only
npm run test:sentences

# Run cross-viewport Playwright browser E2E suite (12 tests: Desktop, Mobile SE 375x667, Mobile Modern 412x915)
npm run test:e2e

# Run Python word-filter & safety unit tests (5 tests)
python3 -m unittest discover -s pipeline -p "test_*.py"

# Start the local interactive map server on http://127.0.0.1:3456
npm start

# Build static production bundles (dist/codes & dist/foundation with SHA-256 cache busting)
npm run build

# Run 1,000-random-per-tier spatial audit & full offline GPT-2 fluency + visual-caption benchmark
npm run eval:spatial
npm run eval:sentences
```

Open `http://127.0.0.1:3456` (or [**https://4words.app**](https://4words.app)) to:
- Auto-locate your current 4m × 4m square on mobile or desktop with live GPS tracking.
- Search any place, postcode, street, `lat, lon`, dotted 4words address (`a.b.c.d` or pasted URL), or **natural spoken sentence** (`"the big black bear fell"` — optional `"the/a/an"` articles are stripped automatically).
- Get keyless turn-by-turn **Directions** (Driving / Walking / Cycling via FOSSGIS OSM-DE + OSRM failover) with **1-click Open in Google Maps**.
- Jump across all 4 geographic tiers (`Random prime / urban / rural / wild`) and share clean path URLs like `https://4words.app/big.black.bear.fell` (no `#`).
- Zoom in (`z18+`) to view the razor-straight 4m × 4m grid overlay and test Stage 5 word-order repair, orthographic typo recovery, and **1-phoneme speech recovery** (e.g. `threw` ↔ `drew`).

---

## How It Works (5 Deterministic Stages)

```mermaid
flowchart LR
  LL["(lat, lon)"] --> S1["Stage 1: WGS84 4m Zoned Grid"]
  S1 --> GID["grid_id (uint48)"]
  GID --> S2["Stage 2: 4-Tier 2 km OSM-Kontur Mask"]
  S2 --> S3["Stage 3: 8-Round SipHash Feistel"]
  S3 --> OV["Genesis Override?"]
  OV --> S4["Stage 4: 5-Template 4-Bit Neural + Imagery DP Packer"]
  S4 --> PH["4words Phrase"]
```

- **Exact 1-to-1 bijection**: `decode(encode(grid_id)) === grid_id` across all `31,932,662,014,442` 4m × 4m Earth cells (`N1 != N2` mathematically guaranteed).
- **4-Tier Sharp 2 km Geography (`tier_mask.bin`, `FWMK` v4, `3.54 MB` raw / `1.43 MB` gz)**:
  - **Tier 1 · Prime Populated**: `67,699,212,288` cells (`67.7B`, `70.47B` capacity, `+2.77B` Genesis surplus) — `90.9%` populated, `1.2%` waste, `474.7/km²` median density, `79.7%` of Anglosphere population + global megacities.
  - **Tier 2 · Global Urban & Towns**: `587,746,770,944` cells (`587.8B`, `617.36B` capacity) — `83.9%` populated, `1.9%` waste, `55.5%` of world population.
  - **Tier 3 · Rural Habited**: `1,291,707,482,112` cells (`1.29T`, `1.44T` capacity) — rural countryside, farms, and parks (**97.9% of humanity lives in Tiers 1–3**).
  - **Tier 4 · Wilderness & Oceans**: `29,985,508,549,098` cells (`29.99T`, `53.50T` capacity) — oceans, deserts, ice sheets, and uninhabited steppes.
- **5-Template 4-Bit Storybook Neural + Mental Imagery DP (`neural_tables.bin`, `FWPK` v2, `3.85 MB` raw / `1.09 MB` gz)**:
  - Precomputed offline from local GPT-2 exact chain-rule fluency + `"A vivid illustration of …"` visual-caption log-probs + Brysbaert concreteness/consensus + strict semantic & animate-verb guardrails.
  - Strict 4-bit tier-gating (`Prime ∈ 9..15`, `T2 ∈ 2..3`, `T3 = 1`, `t1Thresh >= 34`) mathematically guarantees **`0.0%` inanimate verb subjects**, **`0.0%` plural-only prepositions**, **`0.0%` adverbs**, and **`0.0%` global US+UK-RP cross-slot homophones** in Tier 1.
  - Lifts Tier 1 Control **Mental Imagery to `94.6 / 100`** (`99.6%` vivid scenes), **Speech Clarity to `89.0 / 100`** (`1.68` avg syllables), and improves exact GPT-2 probability by **+5.71 nats (`302×`)** on Control 1k and **+13.33 nats (`615,000×`)** on the Bottom-1,000 floor vs `v0.2`!
- **Speech-Resilient Stage 5 Parsing**:
  - 5-slot disjoint vocabulary (`Prep / Adj / Verb / VerbIntr / Noun`) yields unambiguous transposition repair (via inversion-distance + Haversine tie-breaking), optional spoken article stripping (`the/a/an`), Damerau-Levenshtein-1 typo recovery, and **1-phoneme ARPAbet speech recovery** via `phonemes.tsv`.

---

## Documentation

- [AGENTS.md](./AGENTS.md) — Repo map, commands, and non-negotiable invariants for AI coding agents.
- [docs/SPEC.md](./docs/SPEC.md) — Living technical specification, exact formulas, 5-template blocks, and binary formats (`FWMK` v4, `FWPK` v2, `FWOV` v1).
- [docs/DECISIONS.md](./docs/DECISIONS.md) — Architecture Decision Records (`ADR-001` through `ADR-019`).
- [docs/EXPERIMENTS.md](./docs/EXPERIMENTS.md) — Controlled A/B benchmark log including `v0.1 → v0.2 → v0.3` spatial audits (1,000 random/tier) and Top/Control/Bottom-1,000 Mental Imagery, Speech Clarity, and GPT-2 Visual-Caption benchmarks.
- [docs/WORDLIST_POLICY.md](./docs/WORDLIST_POLICY.md) — Linguistic, global homophone, UK/US parity, mental-imagery, and safety curation rules + red-team workflow.
- [docs/DEPLOYMENT.md](./docs/DEPLOYMENT.md) — Cloudflare Pages deployment, content-hash cache busting, and keyless failsafe architecture.
- [CONTRIBUTING.md](./CONTRIBUTING.md) — Local workflow, AI-assisted PR guidelines, and roadmap to `v1.0.0`.

## Target Licence

- **Code**: Dual-licensed under MIT / Apache-2.0.
- **Wordlists, Tier Mask, Neural Tables & Specification**: CC0 / CC-BY-4.0.
