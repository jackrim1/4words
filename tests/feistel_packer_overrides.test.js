import test from 'node:test';
import assert from 'node:assert/strict';

import { FeistelPermuter, TIER_CAPACITY } from '../src/core/feistel.js';
import {
  BOX_H_SIZE,
  HABITED_BOXES,
  NON_HABITED_BOXES,
  TIER_1_SIZE,
  TIER_2_BASE,
  TIER_2_SIZE,
  TOTAL_PHRASES,
  isHabitedSimplexValid,
  packTuple,
  phraseIdToTierOffset,
  tierOffsetToPhraseId,
  unpackPhraseId,
  unpackTierOffset,
} from '../src/core/packer.js';
import { GenesisOverrideTable } from '../src/core/overrides.js';

function makeRng(seed = 0xabcdef01) {
  let s = seed | 0;
  return () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

test('exact 2-tier 0-KB Top-Score Simplex box capacities sum to 32.508675T phrases', () => {
  assert.equal(HABITED_BOXES.length + NON_HABITED_BOXES.length, 8112);
  assert.equal(BOX_H_SIZE, 3_863_539_638_880n);
  assert.equal(TIER_1_SIZE, 3_863_539_638_880n);
  assert.equal(TIER_2_BASE, 3_863_539_638_880n);
  assert.equal(TIER_2_SIZE, 28_645_135_361_120n);
  assert.equal(TOTAL_PHRASES, 32_508_675_000_000n);
  assert.equal(TIER_CAPACITY[1], TIER_1_SIZE);
  assert.equal(TIER_CAPACITY[2], TIER_2_SIZE);
});

test('all 8,112 disjoint Simplex box boundary transitions round-trip exactly', () => {
  const allBoxes = [
    ...HABITED_BOXES.map((b) => [1, b]),
    ...NON_HABITED_BOXES.map((b) => [2, b]),
  ];

  for (const [tier, box] of allBoxes) {
    for (const offset of [box.start, box.end - 1n]) {
      const tup = unpackTierOffset(tier, offset);
      assert.equal(tup.box, box.name);
      assert.notEqual(tup.n1, tup.n2, 'N1 == N2 violation!');
      if (tier === 1) {
        assert.ok(isHabitedSimplexValid(tup), `Tier 1 tuple violated Simplex: ${JSON.stringify(tup)}`);
      } else {
        assert.ok(!isHabitedSimplexValid(tup), `Tier 2 tuple leaked into Tier 1 Simplex: ${JSON.stringify(tup)}`);
      }
      const packed = packTuple(tup.a, tup.n1, tup.v, tup.n2);
      assert.equal(packed.tier, tier);
      assert.equal(packed.offset, offset);
      assert.equal(packed.box, box.name);
      assert.equal(packed.phraseId, tierOffsetToPhraseId(tier, offset));
      assert.deepEqual(phraseIdToTierOffset(packed.phraseId), { tier, offset });
    }
  }
});

test('50,000 random samples across Habited & Non-inhabited satisfy Feistel + Simplex bijection and N1 != N2', () => {
  const perm = new FeistelPermuter();
  const rng = makeRng(0x1337c0de);

  for (const tier of [1, 2]) {
    const cap = TIER_CAPACITY[tier];
    for (let i = 0; i < 25_000; i++) {
      const hi = BigInt(Math.floor(rng() * 0x1000000));
      const lo = BigInt(Math.floor(rng() * 0x1000000));
      const idx = ((hi << 24n) | lo) % cap;

      const offset = perm.scramble(tier, idx);
      assert.ok(offset >= 0n && offset < cap);
      assert.equal(perm.unscramble(tier, offset), idx, `Feistel round-trip failed tier=${tier} idx=${idx}`);

      const tup = unpackTierOffset(tier, offset);
      assert.notEqual(tup.n1, tup.n2);
      if (tier === 1) {
        assert.ok(isHabitedSimplexValid(tup), `Tier 1 Simplex clash: ${JSON.stringify(tup)}`);
      } else {
        assert.ok(!isHabitedSimplexValid(tup), `Tier 2 Simplex leak: ${JSON.stringify(tup)}`);
      }
      const back = packTuple(tup.a, tup.n1, tup.v, tup.n2);
      assert.equal(back.tier, tier);
      assert.equal(back.offset, offset);
      assert.equal(unpackPhraseId(back.phraseId).offset, offset);
    }
  }
});

test('Feistel spatial avalanche: adjacent Habited indices share 0 words >99% of the time', () => {
  const perm = new FeistelPermuter();
  let zeroShared = 0;
  const N = 2000;
  for (let i = 0; i < N; i++) {
    const base = 100_000_000n + BigInt(i * 17);
    const t1 = unpackTierOffset(1, perm.scramble(1, base));
    const t2 = unpackTierOffset(1, perm.scramble(1, base + 1n));
    const shared =
      (t1.a === t2.a ? 1 : 0) +
      (t1.n1 === t2.n1 ? 1 : 0) +
      (t1.v === t2.v ? 1 : 0) +
      (t1.n2 === t2.n2 ? 1 : 0);
    if (shared === 0) zeroShared++;
  }
  const pct = (zeroShared / N) * 100;
  assert.ok(pct > 99.0, `Expected >99% zero-shared words between adjacent cells, got ${pct.toFixed(2)}%`);
});

test('GenesisOverrideTable supports Case A Surplus Pins, Case B Non-inhabited Swaps, and uint48 binary round-trip', () => {
  const table = GenesisOverrideTable.fromOperations([
    {
      type: 'surplus',
      gridId: 12_345_678_901_234n,
      phraseId: 3_750_000_000_042n,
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
  assert.equal(loaded.lookupByGridId(12_345_678_901_234n), 3_750_000_000_042n);
  assert.equal(loaded.lookupByPhraseId(3_750_000_000_042n), 12_345_678_901_234n);
  assert.equal(loaded.isRetired(123_456_789n), true);
  assert.equal(loaded.lookupByGridId(22_000_000_000_001n), 15_000_000_000_777n);
  assert.equal(loaded.lookupByGridId(30_000_000_000_999n), 55_555_555n);
});
