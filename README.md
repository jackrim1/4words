# 4words

> **Status: Testnet `v0.1-alpha` (Pre-Genesis)** — Live at [**https://4words.app**](https://4words.app) (foundation site: [**https://4words.foundation**](https://4words.foundation)). Wordlists, seed, and grid mappings are active prototypes and **will rotate** prior to the immutable `v1.0.0` Genesis Freeze.

**4words** is an open-source, 100% client-side offline, human-memorable 4-word geo-addressing protocol over a **4m × 4m global WGS84 grid**.

Instead of What3Words' 40,000-word dictionary of disconnected words, `4words` uses a syntactically locked, zero-clash 4-word mini-sentence:

```text
Singular Noun + Past Verb + Adjective + Singular Noun
e.g.  dog.ate.full.meal   |   cat.took.warm.bath   |   toad.found.safe.place
```

Every square in **Habited Earth (`≤ 75 km` from settlements — covering cities, towns, rural countryside, farms, beaches, and national parks)** is filled with the **Top `3.864 trillion` highest-scoring, semantically compatible phrases** via a **0-KB Top-Score Simplex + Typed Grammar** packer, while open oceans and extreme uninhabited wilderness (Antarctica, Sahara, deep Amazon, Siberia, central Outback) map to the exact disjoint complement.

---

## Quick Start

Requires **Node.js 22+** (zero external npm runtime dependencies).

```bash
# Run the full JavaScript test suite (35 tests: grid, mask, Feistel, 8,112-box Simplex packer, overrides, parser, failsafes, server)
npm test

# Run Python word-filter & safety unit tests (5 tests)
python3 -m unittest discover -s pipeline -p "test_*.py"

# Start the local interactive map server on http://127.0.0.1:3456
npm start

# Build static production bundles (dist/codes & dist/foundation with SHA-256 cache busting)
npm run build
```

Open `http://127.0.0.1:3456` (or [**https://4words.app**](https://4words.app)) to:
- Auto-locate your current 4m × 4m square on mobile or desktop with live GPS tracking.
- Search any place, postcode, street, `lat, lon`, or dot-separated 4words address (`a.b.c.d` or pasted URL).
- Share clean path URLs like `https://4words.app/anemone.sorted.short.drumstick` (no `#`).
- Zoom in (`z18+`) to view the razor-straight 4m × 4m grid overlay and test Stage 5 word-order repair & 1-character typo recovery.

---

## How It Works (5 Deterministic Stages)

```mermaid
flowchart LR
  LL["(lat, lon)"] --> S1["Stage 1: WGS84 4m Zoned Grid"]
  S1 --> GID["grid_id (uint48)"]
  GID --> S2["Stage 2: 2-Tier Mask (Habited <=75km / Non-inhabited)"]
  S2 --> S3["Stage 3: 8-Round SipHash Feistel"]
  S3 --> OV["Genesis Override?"]
  OV --> S4["Stage 4: 0-KB Top-Score Simplex + Typed Grammar Packer"]
  S4 --> PH["4words Phrase"]
```

- **Exact 1-to-1 bijection**: `decode(encode(grid_id)) === grid_id` across all `31,932,662,014,442` 4m × 4m Earth cells (`N1 != N2` mathematically guaranteed).
- **2-Tier Geography (`tier_mask.bin`, `388.1 KB`)**:
  - **Tier 1 · Habited (`≤ 75 km`)**: `3,684,358,589,440` cells, `3,863,539,638,880` capacity (`+179.2B` surplus for zero-displacement Genesis pins).
  - **Tier 2 · Non-inhabited**: `28,248,303,425,002` cells, `28,645,135,361,120` capacity (`+396.8B` headroom).
- **0-KB Typed Grammar + Top-Score Simplex**: Eliminates `100%` of mental-verb (`photo guessed`), mood-adj (`drowsy computer`), and food-adj (`crispy spoon`) clashes and prevents 4 borderline/long words from landing together in Habited — all in pure arithmetic with **0 KB** extra download (`468.0 KB` total raw offline payload).
- **Zero-Repetition & Resilient Parsing**: Pairwise disjoint `Adj / Verb / Noun` wordlists enable unambiguous transposition repair and slot-scoped Damerau-Levenshtein-1 typo recovery.

---

## Documentation

- [AGENTS.md](./AGENTS.md) — Repo map, commands, and non-negotiable invariants for AI coding agents.
- [docs/SPEC.md](./docs/SPEC.md) — Living technical specification, exact formulas, semantic blocks, and binary formats (`FWMK` v2, `FWOV` v1).
- [docs/DECISIONS.md](./docs/DECISIONS.md) — Architecture Decision Records (`ADR-001` through `ADR-012`).
- [docs/EXPERIMENTS.md](./docs/EXPERIMENTS.md) — Controlled A/B benchmark log against our 2,000-grid Control Group (scoring rounds, radius sweeps, Option A vs. GPT-2 Option B, Top-1,000 ranker, and 0-KB Top-Score Simplex).
- [docs/WORDLIST_POLICY.md](./docs/WORDLIST_POLICY.md) — Linguistic, phonetic, UK/US parity, semantic block, and safety curation rules + red-team workflow.
- [docs/DEPLOYMENT.md](./docs/DEPLOYMENT.md) — Cloudflare Pages deployment, content-hash cache busting, and keyless failsafe architecture.
- [CONTRIBUTING.md](./CONTRIBUTING.md) — Local workflow, AI-assisted PR guidelines, and roadmap to `v1.0.0`.

## Target Licence

- **Code**: Dual-licensed under MIT / Apache-2.0.
- **Wordlists, Tier Mask & Specification**: CC0 / CC-BY-4.0.
