import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { FourWordsCodec } from '../src/core/codec.js';
import { haversineMeters } from '../src/core/grid.js';
import { TierMask } from '../src/core/mask.js';
import { GenesisOverrideTable } from '../src/core/overrides.js';
import { NeuralFourTemplatePacker } from '../src/core/packer.js';
import {
  isEditDistanceAtMost1,
  isPhonemeEditDistanceAtMost1,
  parsePhrase,
} from '../src/core/parser.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const GEN_DIR = path.resolve(__dirname, '../data/generated');

const readList = (name) => fs.readFileSync(path.join(GEN_DIR, name), 'utf8').trim().split('\n');
const preps = readList('prep.txt');
const advs = readList('adv.txt');
const adjs = readList('adj.txt');
const verbs = readList('verb.txt');
const verbsIntr = readList('verb_intr.txt');
const nouns = readList('noun.txt');
const phonemes = fs.readFileSync(path.join(GEN_DIR, 'phonemes.tsv'), 'utf8');
const mask = new TierMask(fs.readFileSync(path.join(GEN_DIR, 'tier_mask.bin')));
const packer = new NeuralFourTemplatePacker(fs.readFileSync(path.join(GEN_DIR, 'neural_tables.bin')));

const codec = new FourWordsCodec({ preps, advs, adjs, verbs, verbsIntr, nouns, mask, packer, phonemes });

test('real-world landmarks encode & decode with exact round-trip across all 3 tiers (Populated / Rural / Wilderness)', () => {
  const landmarks = [
    ['Big Ben, London', 51.5007292, -0.1246254, 1],
    ['Eiffel Tower, Paris', 48.8583701, 2.2944813, 1],
    ['Times Square, NYC', 40.758, -73.9855, 1],
    ['Shibuya, Tokyo', 35.6595, 139.7004, 1],
    ['Sydney Opera House', -33.8568, 151.2153, 1],
    ['Swiss Alps, Zermatt', 46.0207, 7.7491, 2],
    ['Lake District, UK', 54.4609, -3.0886, 2],
    ['Sahara Desert', 23.0, 13.0, 3],
    ['Deep Amazon Rainforest', -4.5, -64.0, 3],
    ['Antarctica (South Pole)', -89.0, 0.0, 3],
    ['Australian Outback', -24.5, 130.0, 3],
    ['Mid-Atlantic Ocean', 30.0, -40.0, 3],
    ['Point Nemo, Pacific', -48.8767, -123.3933, 3],
  ];

  console.log('\n  [Sample v0.2 Landmark Addresses (3-Tier C1 + 4-Template Neural DP)]');
  for (const [name, lat, lon, expectedTier] of landmarks) {
    const enc = codec.encode(lat, lon);
    assert.equal(enc.tier, expectedTier, `${name}: expected Tier ${expectedTier}, got ${enc.tier}`);
    if (enc.template !== 3) assert.notEqual(enc.indices.n1, enc.indices.n2, 'N1 == N2 violation');

    const cls = packer.classifyTuple(enc.indices);
    assert.equal(cls.tier, expectedTier);

    const dec = codec.decode(enc.phrase);
    assert.ok(dec, `Failed to decode ${enc.phrase}`);
    assert.equal(dec.gridId, enc.gridId);
    assert.equal(dec.phrase, enc.phrase);
    console.log(`    T${enc.tier} [${enc.templateName.padEnd(12)}] | ${name.padEnd(24)} -> ${enc.phrase}`);
  }
});

test('Genesis Override Case A (Surplus Pin) pins a custom phrase without displacing bystanders', () => {
  const bigBen = codec.encode(51.5007292, -0.1246254);

  let surplusPhraseId = null;
  for (let i = 0n; i < 1000n; i++) {
    const candidateIdx = mask.tierTotals[1] + 42n + i;
    const offset = codec.permuter.scramble(1, candidateIdx);
    const pid = offset;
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

  const pinnedCodec = new FourWordsCodec({ preps, advs, adjs, verbs, verbsIntr, nouns, mask, packer, phonemes, overrides });
  const pinnedBigBen = pinnedCodec.encode(51.5007292, -0.1246254);
  assert.equal(pinnedBigBen.overridden, true);
  assert.equal(pinnedBigBen.phraseId, surplusPhraseId);
  assert.notEqual(pinnedBigBen.phrase, bigBen.phrase);

  const decPinned = pinnedCodec.decode(pinnedBigBen.phrase);
  assert.equal(decPinned.gridId, bigBen.gridId);
  assert.equal(decPinned.overridden, true);

  assert.equal(pinnedCodec.decode(bigBen.phrase), null);

  const neighborBefore = codec.encode(51.5007292, -0.12456);
  const neighborAfter = pinnedCodec.encode(51.5007292, -0.12456);
  assert.equal(neighborAfter.phrase, neighborBefore.phrase);
});

test('Stage 5 parser repairs transposed words unambiguously across ALL 4 POS-disjoint templates', () => {
  // Find at least one mapped Tier 1A address for each of the 4 templates!
  const foundByTmpl = new Map();
  let tries = 0;
  while (foundByTmpl.size < 4 && tries < 4000) {
    tries++;
    const sample = codec.randomInTier(1);
    if (!foundByTmpl.has(sample.template)) {
      foundByTmpl.set(sample.template, sample);
    }
  }
  assert.equal(foundByTmpl.size, 4, 'Failed to sample all 4 templates in Tier 1A');

  for (const [tmpl, addr] of foundByTmpl.entries()) {
    const [w0, w1, w2, w3] = addr.words;
    const scrambled = `${w2.toUpperCase()}-${w0}.${w3}/${w1}`;
    const focus = { lat: addr.bbox.centerLat, lon: addr.bbox.centerLon };
    const parsed = parsePhrase(codec, scrambled, focus);
    assert.equal(parsed.status, 'repaired_transposition', `Template ${tmpl} transposition failed`);
    assert.ok(parsed.primary);
    assert.equal(parsed.primary.phrase, addr.phrase);
    assert.equal(parsed.primary.gridId, addr.gridId);
  }
});

test('Stage 5 parser strips optional spoken English articles ("the", "a", "an") cleanly', () => {
  const london = codec.encode(51.5007292, -0.1246254);
  const [w0, w1, w2, w3] = london.words;
  const spoken = `The ${w0} ${w1} a ${w2} ${w3}`;
  const parsed = parsePhrase(codec, spoken, { lat: 51.5, lon: -0.12 });
  assert.equal(parsed.status, 'repaired_spoken_articles');
  assert.ok(parsed.primary);
  assert.equal(parsed.primary.phrase, london.phrase);
  assert.equal(parsed.primary.gridId, london.gridId);
  assert.equal(parsed.primary.repairType, 'spoken_articles');
});

test('Stage 5 parser recovers 1-character typos AND 1-phoneme speech confusions (e.g. threw <-> drew)', () => {
  assert.equal(isEditDistanceAtMost1('otter', 'oter'), true);
  assert.equal(isEditDistanceAtMost1('otter', 'otetr'), true);
  assert.equal(isEditDistanceAtMost1('otter', 'otters'), true);
  assert.equal(isEditDistanceAtMost1('otter', 'water'), false);

  assert.equal(isPhonemeEditDistanceAtMost1(['TH', 'R', 'UW'], ['D', 'R', 'UW']), true);
  assert.equal(isPhonemeEditDistanceAtMost1(['F', 'L', 'UW'], ['B', 'L', 'UW']), true);
  assert.equal(isPhonemeEditDistanceAtMost1(['F', 'AA', 'K', 'S'], ['T', 'IY', 'P', 'AA', 'T']), false);

  // 1. Orthographic 1-char typo
  const london = codec.encode(51.5007292, -0.1246254);
  const words = [...london.words];
  // Corrupt the longest word with a guaranteed non-vocabulary 1-char deletion
  let bestPos = 0;
  for (let i = 1; i < 4; i++) {
    if (words[i].length > words[bestPos].length) bestPos = i;
  }
  const orig = words[bestPos];
  const typo = orig.slice(0, 2) + orig.slice(3);
  words[bestPos] = typo;
  const parsed = parsePhrase(codec, words.join(' '), { lat: 51.51, lon: -0.13 });
  assert.equal(parsed.status, 'repaired_fuzzy');
  assert.ok(parsed.primary);
  assert.equal(parsed.primary.phrase, london.phrase);
  assert.ok(parsed.primary.distanceM < 2000, `Expected <2km from focus, got ${parsed.primary.distanceM}m`);

  // 2. 1-phoneme speech confusion where orthographic distance >= 2 (e.g. threw <-> drew, or any verb pair in CMUdict!)
  const threwIdx = codec.verbIndex.get('threw');
  const drewIdx = codec.verbIndex.get('drew');
  if (threwIdx !== undefined && drewIdx !== undefined) {
    assert.equal(isEditDistanceAtMost1('threw', 'drew'), false, 'threw vs drew is edit distance 2 orthographically');
    assert.equal(
      isPhonemeEditDistanceAtMost1(codec.phonemes.get('threw'), codec.phonemes.get('drew')),
      true,
      'threw vs drew must be 1-phoneme apart'
    );
    // Find a valid mapped Tier 1A T1 phrase with verb='threw'
    let target = null;
    for (let n1 = 0; n1 < 120 && !target; n1++) {
      for (let n2 = 850; n2 < 950 && !target; n2++) {
        const d = codec.decodeTuple({ template: 1, n1, v: threwIdx, a: 0, n2 });
        if (d) target = d;
      }
    }
    assert.ok(target, 'Expected to find a mapped phrase using "threw"');
    const confused = `${target.words[0]} drew ${target.words[2]} ${target.words[3]}`;
    const focus = { lat: target.bbox.centerLat + 0.005, lon: target.bbox.centerLon + 0.005 };
    const recovered = parsePhrase(codec, confused, focus);
    const allCands = [recovered.primary, ...recovered.suggestions].filter(Boolean);
    assert.ok(
      allCands.some((c) => c.phrase === target.phrase),
      `Expected 1-phoneme speech recovery of "${target.phrase}" from "${confused}"`
    );
  }
});

test('single-word mutation jumps >1,000 km on median (typo separation)', () => {
  const distances = [];
  for (let i = 0; i < 100; i++) {
    const sample = codec.randomInTier(1);
    const idx = sample.indices;
    let mutatedTup;
    if (idx.template === 1) mutatedTup = { ...idx, a: (idx.a + 1) % packer.aHab };
    else if (idx.template === 2) mutatedTup = { ...idx, adv: (idx.adv + 1) % packer.advCnt };
    else if (idx.template === 3) mutatedTup = { ...idx, vi: (idx.vi + 1) % packer.viCnt };
    else mutatedTup = { ...idx, p: (idx.p + 1) % packer.prepCnt };

    const mutated = codec.decodeTuple(mutatedTup);
    if (!mutated) continue;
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
