# Contributing to `4words`

Welcome! `4words` is an early-stage (`v0.1-alpha` Testnet) open-source project building an offline-first, human-memorable 4-word geo-addressing protocol. Contributions from both human developers and thoughtful AI-assisted workflows are welcome.

---

## Local Setup

Requirements:
- **Node.js 22+** (runs the core engine, tests, and local map server with zero external npm dependencies)
- **Python 3.10+ with `numpy`** (only needed if rebuilding wordlists or `tier_mask.bin`)

```bash
npm test                                               # Run all 35 JS tests
python3 -m unittest discover -s pipeline -p "test_*.py" # Run Python wordlist filter unit tests
npm start                                              # Launch local map at http://127.0.0.1:3456
```

---

## High-Value Ways to Help Right Now

1. **Wordlist Red-Teaming (Highest Impact)**:
   - Explore [`4words.app`](https://4words.app) or the local map, click rural/coastal/city squares, and flag any word that is obscure, non-visual, ambiguous, human/medical/anatomical, or unintentionally awkward.
   - Follow the 5-step purge workflow in [docs/WORDLIST_POLICY.md](./docs/WORDLIST_POLICY.md).
2. **Golden Test Vectors & Cross-Language Ports**:
   - Help build `vectors/golden_vectors.json` (10,000 deterministic test cases) and port [`src/core/`](./src/core/) to Rust (`no_std` + `wasm-bindgen` + PyO3 + C-ABI) following [docs/SPEC.md](./docs/SPEC.md).
3. **Mask Accuracy & Coastline Edge Cases**:
   - Upgrade [`pipeline/build_mask.py`](./pipeline/build_mask.py) from Natural Earth 50m Land to Natural Earth 10m / OpenStreetMap coastlines while keeping total Habited (`≤ 75 km`) cells safely under `3.864T` and keeping `tier_mask.bin` lightweight.
4. **Map & Parser UX**:
   - Improve Stage 5 phonetic/fuzzy recovery (e.g., soundex/metaphone or CMUdict phonetic matching in [`src/core/parser.js`](./src/core/parser.js)) and enhance the mobile-native map explorer in [`public/`](./public/).

---

## Guidelines for AI-Assisted Contributions

AI coding tools are welcome here — in fact, [`AGENTS.md`](./AGENTS.md) is maintained specifically to help them work accurately in this repo. To keep review signal high:

- **Read [`AGENTS.md`](./AGENTS.md), [`docs/DECISIONS.md`](./docs/DECISIONS.md), and [`docs/EXPERIMENTS.md`](./docs/EXPERIMENTS.md) first** so you don't accidentally violate hard math invariants or repeat already-tested dead ends.
- **Understand and verify every line of your diff** before opening a PR.
- **Keep changes atomic and tested**: every bug fix, wordlist ban, or math change should ship with a passing test in [`tests/`](./tests/) or [`pipeline/test_word_filters.py`](./pipeline/test_word_filters.py), and benchmark wordlist/packing changes against the locked 2,000-grid Control Group (`data/eval/control_group.json`).
- **Do not add external runtime dependencies** to `src/core/` or `server.js` without discussing it first.

---

## Roadmap to `v1.0.0` (Genesis Freeze)

1. **Phase 0 (Current — Testnet `v0.1-alpha`, live on `4words.app`)**: Interactive mobile-native map, 4,096-row zoned grid, 2-tier Habited (`≤ 75 km`) / Non-inhabited mask, 0-KB Top-Score Simplex + Light Option A Typed Grammar packer, and community + LLM wordlist red-teaming.
2. **Phase 1 (Canonical Rust Core + WASM)**: Port `src/core/` to `no_std` Rust with `proptest` (10M+ bijection samples), `wasm-bindgen` browser SDK, Python/C-ABI bindings, and shared `golden_vectors.json`.
3. **Phase 2 (Public Testnet Audit)**: Public wordlist bug-bounty audit and full 100,000-phrase adversarial red-team sweep.
4. **Phase 3 (Bounded Genesis Auction)**: Optional pre-freeze word-slot & zero-displacement custom location pinning drawn from the `179.2B` Tier-1 Habited surplus pool.
5. **Phase 4 (`v1.0.0` Genesis Freeze)**: Commit public randomness beacon (`GENESIS_SEED`), freeze wordlists + `tier_mask.bin` + `genesis_overrides.bin`, and publish the canonical Genesis Root SHA-256 hash.

---

## Target Licence

- **Code**: Dual-licensed under MIT / Apache-2.0.
- **Wordlists, Tier Mask & Specification**: CC0 / CC-BY-4.0.
