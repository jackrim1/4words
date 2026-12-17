import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { DEFAULT_GENESIS_SEED, FeistelPermuter } from '../src/core/feistel.js';
import { NeuralFourTemplatePacker } from '../src/core/packer.js';
import { GenesisOverrideTable } from '../src/core/overrides.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const GEN_DIR = path.resolve(__dirname, '../data/generated');

const packer = new NeuralFourTemplatePacker(fs.readFileSync(path.join(GEN_DIR, 'neural_tables.bin')));

function makeRng(seed = 0xabcdef01) {
  let s = seed | 0;
  return () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

test('exact 3-tier 4-template Neural DP capacities match FWPK header and cover all 31.93T Earth cells', () => {
  assert.equal(packer.version, 1);
  assert.ok(packer.tierCapacities[1] > 1_180_000_000_000n, `Tier 1A cap too low: ${packer.tierCapacities[1]}`);
  assert.ok(packer.tierCapacities[2] > 2_600_000_000_000n, `Tier 1B cap too low: ${packer.tierCapacities[2]}`);
  assert.ok(packer.tierCapacities[3] > 28_500_000_000_000n, `Tier 3 cap too low: ${packer.tierCapacities[3]}`);

  // Exact universe check across all 4 POS-disjoint templates
  const nn = BigInt(packer.nTotal) * BigInt(packer.nTotal - 1);
  const expectedTotal =
    BigInt(packer.aTotal) * BigInt(packer.vTotal) * nn +
    BigInt(packer.advCnt) * BigInt(packer.vTotal) * nn +
    BigInt(packer.aR1) * BigInt(packer.aTotal - packer.aR1) * BigInt(packer.nTotal) * BigInt(packer.viCnt) +
    BigInt(packer.aTotal) * BigInt(packer.prepCnt) * nn;

  assert.equal(packer.totalPhrases, expectedTotal);
  assert.equal(
    packer.tierCapacities[1] + packer.tierCapacities[2] + packer.tierCapacities[3],
    packer.totalPhrases
  );
});

test('all Tier 1, Tier 2, Tier 3-Core & 12 Tier 3-Outer segment boundaries round-trip bit-for-bit', () => {
  const points = [];
  for (const s of packer.t1Segs) if (s.size > 0n) points.push([1, s.start], [1, s.end - 1n], [1, s.start + s.size / 2n]);
  for (const s of packer.t2Segs) if (s.size > 0n) points.push([2, s.start], [2, s.end - 1n], [2, s.start + s.size / 2n]);
  for (const s of packer.t3CoreSegs) if (s.size > 0n) points.push([3, s.start], [3, s.end - 1n], [3, s.start + s.size / 2n]);
  for (const b of packer.outerBoxes) if (b.size > 0n) points.push([3, b.start], [3, b.end - 1n], [3, b.start + b.size / 2n]);

  for (const [tier, offset] of points) {
    const tup = packer.unpackTierOffset(tier, offset);
    if (tup.template !== 3) assert.notEqual(tup.n1, tup.n2, 'N1 == N2 violation!');
    const cls = packer.classifyTuple(tup);
    assert.equal(cls.tier, tier, `classifyTuple tier mismatch at ${tier}:${offset}`);
    const packed = packer.packTuple(tup);
    assert.equal(packed.tier, tier);
    assert.equal(packed.offset, offset);
    assert.equal(packed.phraseId, packer.tierOffsetToPhraseId(tier, offset));
    assert.deepEqual(packer.phraseIdToTierOffset(packed.phraseId), { tier, offset });
  }
});

test('30,000 random samples across all 3 tiers & 4 templates satisfy Feistel + DP bijection and guardrails', () => {
  const perm = new FeistelPermuter(DEFAULT_GENESIS_SEED, packer.tierCapacities);
  const rng = makeRng(0x1337c0de);

  for (const tier of [1, 2, 3]) {
    const cap = packer.tierCapacities[tier];
    for (let i = 0; i < 10_000; i++) {
      const hi = BigInt(Math.floor(rng() * 0x1000000));
      const lo = BigInt(Math.floor(rng() * 0x1000000));
      const idx = ((hi << 24n) | lo) % cap;

      const offset = perm.scramble(tier, idx);
      assert.ok(offset >= 0n && offset < cap);
      assert.equal(perm.unscramble(tier, offset), idx, `Feistel round-trip failed tier=${tier} idx=${idx}`);

      const tup = packer.unpackTierOffset(tier, offset);
      if (tup.template !== 3) assert.notEqual(tup.n1, tup.n2);
      if (tier === 1) {
        const cls = packer.classifyTuple(tup);
        assert.equal(cls.tier, 1);
        assert.ok(cls.scoreSum >= packer.t1aThresh[tup.template - 1]);
      }
      const back = packer.packTuple(tup);
      assert.equal(back.tier, tier);
      assert.equal(back.offset, offset);
      assert.equal(packer.unpackPhraseId(back.phraseId).offset, offset);
    }
  }
});

test('Feistel spatial avalanche: adjacent Tier 1A indices share 0 identical words >97% of the time', () => {
  const perm = new FeistelPermuter(DEFAULT_GENESIS_SEED, packer.tierCapacities);
  let zeroShared = 0;
  const N = 1500;
  const toTagSet = (t) => {
    if (t.template === 1) return new Set([`n:${t.n1}`, `v:${t.v}`, `a:${t.a}`, `n:${t.n2}`]);
    if (t.template === 2) return new Set([`n:${t.n1}`, `adv:${t.adv}`, `v:${t.v}`, `n:${t.n2}`]);
    if (t.template === 3) return new Set([`a:${t.a1}`, `a:${t.a2}`, `n:${t.n}`, `vi:${t.vi}`]);
    return new Set([`a:${t.a}`, `n:${t.n1}`, `p:${t.p}`, `n:${t.n2}`]);
  };
  for (let i = 0; i < N; i++) {
    const base = 100_000_000n + BigInt(i * 17);
    const s1 = toTagSet(packer.unpackTierOffset(1, perm.scramble(1, base)));
    const s2 = toTagSet(packer.unpackTierOffset(1, perm.scramble(1, base + 1n)));
    let shared = 0;
    for (const tok of s1) if (s2.has(tok)) shared++;
    if (shared === 0) zeroShared++;
  }
  const pct = (zeroShared / N) * 100;
  assert.ok(pct > 97.0, `Expected >97% zero-shared words between adjacent cells, got ${pct.toFixed(2)}%`);
});

test('GenesisOverrideTable supports Case A Surplus Pins, Case B Swaps, and uint48 binary round-trip', () => {
  const table = GenesisOverrideTable.fromOperations([
    {
      type: 'surplus',
      gridId: 12_345_678_901_234n,
      phraseId: 1_150_000_000_042n,
      origPhraseId: 123_456_789n,
    },
    {
      type: 'swap',
      gridIdA: 22_000_000_000_001n,
      origPhraseIdA: 55_555_555n,
      gridIdB: 30_000_000_000_999n,
      origPhraseIdB: 15_000_000_000_777n,
    },
  ]);

  const bytes = table.toBytes();
  assert.equal(bytes.byteLength, 58);

  const loaded = GenesisOverrideTable.fromBytes(bytes);
  assert.equal(loaded.size, 3);
  assert.equal(loaded.lookupByGridId(12_345_678_901_234n), 1_150_000_000_042n);
  assert.equal(loaded.lookupByPhraseId(1_150_000_000_042n), 12_345_678_901_234n);
  assert.equal(loaded.isRetired(123_456_789n), true);
  assert.equal(loaded.lookupByGridId(22_000_000_000_001n), 15_000_000_000_777n);
  assert.equal(loaded.lookupByGridId(30_000_000_000_999n), 55_555_555n);
});
