import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { FourWordsCodec } from '../src/core/codec.js';
import { haversineMeters } from '../src/core/grid.js';
import { TierMask } from '../src/core/mask.js';
import { GenesisOverrideTable } from '../src/core/overrides.js';
import { isHabitedSimplexValid, packTuple } from '../src/core/packer.js';
import { isEditDistanceAtMost1, parsePhrase } from '../src/core/parser.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const GEN_DIR = path.resolve(__dirname, '../data/generated');

const adjs = fs.readFileSync(path.join(GEN_DIR, 'adj.txt'), 'utf8').trim().split('\n');
const nouns = fs.readFileSync(path.join(GEN_DIR, 'noun.txt'), 'utf8').trim().split('\n');
const verbs = fs.readFileSync(path.join(GEN_DIR, 'verb.txt'), 'utf8').trim().split('\n');
const mask = new TierMask(fs.readFileSync(path.join(GEN_DIR, 'tier_mask.bin')));

const codec = new FourWordsCodec({ adjs, nouns, verbs, mask });

test('real-world landmarks encode & decode with exact round-trip across Habited (T1) and Non-inhabited (T2)', () => {
  const landmarks = [
    ['Big Ben, London', 51.5007292, -0.1246254, 1],
    ['Eiffel Tower, Paris', 48.8583701, 2.2944813, 1],
    ['Times Square, NYC', 40.758, -73.9855, 1],
    ['Ben Nevis, Scotland', 56.7969, -5.0036, 1],
    ['Swiss Alps, Zermatt', 46.0207, 7.7491, 1],
    ['Sahara Desert', 23.0, 13.0, 2],
    ['Deep Amazon Rainforest', -4.5, -64.0, 2],
    ['Antarctica (South Pole)', -89.0, 0.0, 2],
    ['Australian Outback', -24.5, 130.0, 2],
    ['Mid-Atlantic Ocean', 30.0, -40.0, 2],
    ['Point Nemo, Pacific', -48.8767, -123.3933, 2],
  ];

  console.log('\n  [Sample Testnet v0.1-alpha Landmark Addresses (Habited <=75km vs. Non-inhabited)]');
  for (const [name, lat, lon, expectedTier] of landmarks) {
    const enc = codec.encode(lat, lon);
    assert.equal(enc.tier, expectedTier, `${name}: expected Tier ${expectedTier}, got ${enc.tier}`);
    assert.notEqual(enc.indices.n1, enc.indices.n2, 'N1 == N2 violation');

    if (expectedTier === 1) {
      assert.ok(isHabitedSimplexValid(enc.indices), `Habited phrase violated 0-KB Simplex: ${enc.phrase}`);
    } else {
      assert.ok(!isHabitedSimplexValid(enc.indices), `Non-inhabited phrase leaked into Habited Simplex: ${enc.phrase}`);
    }

    const dec = codec.decode(enc.phrase);
    assert.ok(dec, `Failed to decode ${enc.phrase}`);
    assert.equal(dec.gridId, enc.gridId);
    assert.equal(dec.phrase, enc.phrase);
    console.log(`    T${enc.tier} | ${name.padEnd(24)} -> ${enc.phrase}`);
  }
});

test('Genesis Override Case A (Surplus Pin) pins a custom phrase without displacing bystanders', () => {
  const bigBen = codec.encode(51.5007292, -0.1246254);

  // Pick a genuine Tier-1 surplus phrase (tierLocalIdx >= mask.tierTotals[1])
  let surplusPhraseId = null;
  for (let i = 0n; i < 1000n; i++) {
    const candidateIdx = mask.tierTotals[1] + 42n + i;
    const offset = codec.permuter.scramble(1, candidateIdx);
    const pid = offset; // Tier 1 base is 0n
    if (pid !== bigBen.phraseId) {
      surplusPhraseId = pid;
      break;
    }
  }
  assert.ok(surplusPhraseId !== null);

  const overrides = GenesisOverrideTable.fromOperations([
    {
      type: 'surplus',
      gridId: bigBen.gridId,
      phraseId: surplusPhraseId,
      origPhraseId: bigBen.phraseId,
    },
  ]);

  const pinnedCodec = new FourWordsCodec({ adjs, nouns, verbs, mask, overrides });
  const pinnedBigBen = pinnedCodec.encode(51.5007292, -0.1246254);
  assert.equal(pinnedBigBen.overridden, true);
  assert.equal(pinnedBigBen.phraseId, surplusPhraseId);
  assert.notEqual(pinnedBigBen.phrase, bigBen.phrase);

  // Decoding the custom pinned phrase returns Big Ben
  const decPinned = pinnedCodec.decode(pinnedBigBen.phrase);
  assert.equal(decPinned.gridId, bigBen.gridId);
  assert.equal(decPinned.overridden, true);

  // Original algorithmic phrase is retired (returns null)
  assert.equal(pinnedCodec.decode(bigBen.phrase), null);

  // Neighboring 4m square (4m away) is 100% untouched!
  const neighborBefore = codec.encode(51.5007292, -0.12456);
  const neighborAfter = pinnedCodec.encode(51.5007292, -0.12456);
  assert.equal(neighborAfter.phrase, neighborBefore.phrase);
});

test('Stage 5 parser repairs transposed words unambiguously using disjoint slot sets', () => {
  const london = codec.encode(51.5007292, -0.1246254);
  const [n1, verb, adj, n2] = london.words;

  // Scramble order: Adj, N1, N2, Verb with mixed punctuation delimiters
  const scrambled = `${adj.toUpperCase()}-${n1}.${n2}/${verb}`;
  const parsed = parsePhrase(codec, scrambled, { lat: 51.5, lon: -0.12 });

  assert.equal(parsed.status, 'repaired_transposition');
  assert.ok(parsed.primary);
  assert.equal(parsed.primary.phrase, london.phrase);
  assert.equal(parsed.primary.gridId, london.gridId);
});

test('Stage 5 parser recovers 1-character typos via Levenshtein-1 ranked by proximity', () => {
  assert.equal(isEditDistanceAtMost1('otter', 'oter'), true);
  assert.equal(isEditDistanceAtMost1('otter', 'otetr'), true);
  assert.equal(isEditDistanceAtMost1('otter', 'otters'), true);
  assert.equal(isEditDistanceAtMost1('otter', 'water'), false);

  const london = codec.encode(51.5007292, -0.1246254);
  const [n1, verb, adj, n2] = london.words;

  // Introduce a 1-char deletion typo in Verb (-ed)
  const typoVerb = verb.slice(0, 2) + verb.slice(3);
  assert.ok(!codec.verbIndex.has(typoVerb), `Typo "${typoVerb}" happened to be a valid verb`);

  const parsed = parsePhrase(codec, `${n1} ${typoVerb} ${adj} ${n2}`, { lat: 51.51, lon: -0.13 });
  assert.equal(parsed.status, 'repaired_fuzzy');
  assert.ok(parsed.primary);
  assert.equal(parsed.primary.phrase, london.phrase);
  assert.ok(parsed.primary.distanceM < 2000, `Expected <2km from focus, got ${parsed.primary.distanceM}m`);
});

test('single-word mutation jumps >1,000 km on median (typo separation)', () => {
  const distances = [];
  // Sample 100 Tier-1 addresses and mutate the adjective to (a + 1) % 600
  for (let i = 0; i < 100; i++) {
    const sample = codec.randomInTier(1);
    const { a, n1, v, n2 } = sample.indices;
    const mutated = codec.decodeTuple((a + 1) % 600, n1, v, n2);
    if (!mutated) continue; // landed in surplus pool (even better: fails loudly!)
    const d = haversineMeters(
      sample.bbox.centerLat,
      sample.bbox.centerLon,
      mutated.bbox.centerLat,
      mutated.bbox.centerLon
    );
    distances.push(d);
  }
  distances.sort((x, y) => x - y);
  const medianKm = distances[Math.floor(distances.length / 2)] / 1000;
  assert.ok(medianKm > 1000, `Expected median typo jump > 1000 km, got ${medianKm.toFixed(1)} km`);
});
