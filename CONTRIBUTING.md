# Contributing to `4words`

Welcome! `4words` is an early-stage (`v0.2-alpha` Testnet) open-source project building an offline-first, human-memorable 4-word geo-addressing protocol. Contributions from both human developers and thoughtful AI-assisted workflows are welcome.

---

## Local Setup

Requirements:
- **Node.js 22+** (runs the core engine, tests, and local map server with zero external npm dependencies)
- **Python 3.10+ with `numpy`** (plus `torch` + `transformers` if rebuilding `neural_tables.bin` or running `npm run eval:sentences`)

```bash
npm test                                                # Run all 41 JS tests (incl. Mental Imagery & Top/Control/Bottom 1k)
npm run test:sentences                                  # Run Mental Imagery, Speech Clarity & Sentence Quality suite
python3 -m unittest discover -s pipeline -p "test_*.py" # Run Python wordlist filter unit tests
npm start                                               # Launch local map at http://127.0.0.1:3456
```

---

## High-Value Ways to Help Right Now

1. **Wordlist Red-Teaming (Highest Impact)**:
   - Explore [`4words.app`](https://4words.app) or the local map, click rural/coastal/city squares, and flag any word that is obscure, non-visual, ambiguous, human/medical/anatomical, or unintentionally awkward.
   - Follow the 5-step purge workflow in [docs/WORDLIST_POLICY.md](./docs/WORDLIST_POLICY.md).
2. **Golden Test Vectors & Cross-Language Ports**:
   - Help build `vectors/golden_vectors.json` (10,000 deterministic test cases) and port [`src/core/`](./src/core/) to Rust (`no_std` + `wasm-bindgen` + PyO3 + C-ABI) following [docs/SPEC.md](./docs/SPEC.md).
3. **Mask Accuracy & Coastline Edge Cases**:
   - Upgrade [`pipeline/build_mask.py`](./pipeline/build_mask.py) from Natural Earth 50m Land to Natural Earth 10m / OpenStreetMap coastlines while keeping Tier 1A (`≤ 30 km` + urban) safely under `1.239T` and Tier 1B (`30..75 km`) safely under `2.709T`.
4. **Map & Parser UX**:
   - Enhance the mobile-native map explorer in [`public/`](./public/) and expand Stage 5 phonetic/voice recovery in [`src/core/parser.js`](./src/core/parser.js).

---

## Guidelines for AI-Assisted Contributions

AI coding tools are welcome here — in fact, [`AGENTS.md`](./AGENTS.md) is maintained specifically to help them work accurately in this repo. To keep review signal high:

- **Read [`AGENTS.md`](./AGENTS.md), [`docs/DECISIONS.md`](./docs/DECISIONS.md), and [`docs/EXPERIMENTS.md`](./docs/EXPERIMENTS.md) first** so you don't accidentally violate hard math invariants or repeat already-tested dead ends.
- **Understand and verify every line of your diff** before opening a PR.
- **Keep changes atomic and tested**: every bug fix, wordlist ban, or math change should ship with a passing test in [`tests/`](./tests/) or [`pipeline/test_word_filters.py`](./pipeline/test_word_filters.py), and benchmark wordlist/packing changes against the locked Tier 1A/1B control groups (`data/eval/habited_control_1000.json`) and `v0.1` snapshot (`data/eval/baseline_v01_snapshot.json`).
- **Do not add external runtime dependencies** to `src/core/` or `server.js` without discussing it first.

---

## Roadmap to `v1.0.0` (Genesis Freeze)

1. **Phase 0 (Current — Testnet `v0.2-alpha`, live on `4words.app`)**: Interactive mobile-native map, 4,096-row zoned grid, 3-tier Populated (`≤ 30 km` + Urban) / Rural (`30–75 km`) / Wilderness mask (`FWMK` v3), 4-template POS-disjoint 3-bit Neural + Imagery DP packer (`FWPK` v1), Stage 5 spoken-article & 1-phoneme speech recovery, and quantitative Mental Imagery benchmarks.
2. **Phase 1 (Canonical Rust Core + WASM)**: Port `src/core/` to `no_std` Rust with `proptest` (10M+ bijection samples), `wasm-bindgen` browser SDK, Python/C-ABI bindings, and shared `golden_vectors.json`.
3. **Phase 2 (Public Testnet Audit)**: Public wordlist bug-bounty audit and full 100,000-phrase adversarial red-team sweep.
4. **Phase 3 (Bounded Genesis Auction)**: Optional pre-freeze word-slot & zero-displacement custom location pinning drawn from the `105.2B` Tier 1A Populated surplus pool.
5. **Phase 4 (`v1.0.0` Genesis Freeze)**: Commit public randomness beacon (`GENESIS_SEED`), freeze wordlists + `tier_mask.bin` + `neural_tables.bin` + `genesis_overrides.bin`, and publish the canonical Genesis Root SHA-256 hash.

---

## Target Licence

- **Code**: Dual-licensed under MIT / Apache-2.0.
- **Wordlists, Tier Mask & Specification**: CC0 / CC-BY-4.0.
