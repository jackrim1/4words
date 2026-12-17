/**
 * Benchmark Control vs. Candidates A, B, C, D on the EXACT SAME 2,000 4m grid squares
 * (1,000 Land + 1,000 Ocean from data/eval/control_group.json).
 *
 * Computes:
 *   - Avg word length & avg phrase character length
 *   - % of phrases with ZERO long words (>=9 chars)
 *   - % of words with SUBTLEX >= 50 (everyday spoken words)
 *   - % of words with Percent_known >= 95%
 *   - % of words missing from Brysbaert 40k
 *   - Avg syllable count (from CMUdict)
 *   - Side-by-side phrase table on the EXACT SAME Land & Ocean 4m grid squares!
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { FourWordsCodec } from '../src/core/codec.js';
import { TierMask } from '../src/core/mask.js';
import { FeistelPermuter } from '../src/core/feistel.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');

const ctrl = JSON.parse(fs.readFileSync(path.join(ROOT, 'data/eval/control_group.json'), 'utf8'));
const mask = new TierMask(fs.readFileSync(path.join(ROOT, 'data/generated/tier_mask.bin')));

// Load Brysbaert for objective evaluation metrics
const brys = new Map();
for (const line of fs.readFileSync(path.join(ROOT, 'data/raw/brysbaert_concreteness.tsv'), 'utf8').split(/\r?\n/).slice(1)) {
  if (!line) continue;
  const cols = line.split('\t');
  if (cols[1] !== '0') continue;
  brys.set(cols[0].trim().toLowerCase(), {
    conc: Number(cols[2]),
    pk: Number(cols[6]),
    freq: Number(cols[7]),
    pos: cols[8],
  });
}

// Load CMUdict for exact syllable counts
const VOWELS = new Set(['AA','AE','AH','AO','AW','AY','EH','ER','EY','IH','IY','OW','OY','UH','UW']);
const sylMap = new Map();
for (const line of fs.readFileSync(path.join(ROOT, 'data/raw/cmudict.dict'), 'utf8').split(/\r?\n/)) {
  if (!line || line.startsWith(';;;')) continue;
  const parts = line.split('#')[0].trim().split(/\s+/);
  if (parts.length < 2) continue;
  const w = parts[0].replace(/\(\d+\)$/, '').toLowerCase();
  const s = parts.slice(1).reduce((acc, p) => acc + (VOWELS.has(p.replace(/[012]$/, '')) ? 1 : 0), 0);
  if (!sylMap.has(w) || s < sylMap.get(w)) sylMap.set(w, s);
}

function syllables(w) {
  if (sylMap.has(w)) return sylMap.get(w);
  const m = w.match(/[aeiouy]+/g);
  return m ? m.length : 1;
}

function lookupWord(w, isVerb) {
  const direct = brys.get(w);
  if (!isVerb) return direct || null;
  // For verbs, score by actual verb form or Dom_Pos == Verb stem (NOT noun stem!)
  if (direct && direct.pos === 'Verb') return direct;
  const stems = [];
  if (w.endsWith('ied')) stems.push(w.slice(0, -3) + 'y');
  else if (w.endsWith('ed')) {
    const b = w.slice(0, -2);
    stems.push(b, b + 'e');
    if (b.length >= 2 && b[b.length - 1] === b[b.length - 2]) stems.push(b.slice(0, -1));
  }
  const vStems = stems.map((s) => brys.get(s)).filter((d) => d && d.pos === 'Verb');
  if (vStems.length > 0) {
    vStems.sort((a, b) => b.freq - a.freq);
    return vStems[0];
  }
  return direct || null;
}

/**
 * Custom lightweight packer/encoder supporting arbitrary (A, V, N_land, N_total) for Candidate D
 * while keeping standard FourWordsCodec for 750x600x4700/8500 candidates!
 */
function buildEncoderFromDir(dir, meta) {
  const adjs = fs.readFileSync(path.join(dir, 'adj.txt'), 'utf8').trim().split('\n');
  const verbs = fs.readFileSync(path.join(dir, 'verb.txt'), 'utf8').trim().split('\n');
  const nouns = fs.readFileSync(path.join(dir, 'noun.txt'), 'utf8').trim().split('\n');

  if (adjs.length === 750 && verbs.length === 600 && meta.n_land === 4700 && nouns.length === 8500) {
    const codec = new FourWordsCodec({ adjs, nouns, verbs, mask });
    return (gridId) => codec.encodeGridId(gridId).words;
  }

  // Generalized 2-tier packer for rebalanced Candidate D (same Feistel seed/domain!)
  const A = BigInt(adjs.length);
  const V = BigInt(verbs.length);
  const NL = BigInt(meta.n_land);
  const NT = BigInt(nouns.length);
  const NO = NT - NL;
  const CAP_LAND = A * V * NL * (NL - 1n);
  const CAP_O1 = A * V * NO * (NT - 1n);
  const CAP_O2 = A * V * NL * NO;
  const CAP_OCEAN = CAP_O1 + CAP_O2;

  const perm = new FeistelPermuter();

  return (gridId, tier, tierIdx) => {
    if (tier === 1) {
      let x = perm.scramble(1, tierIdx) % CAP_LAND;
      const n2Raw = Number(x % (NL - 1n));
      x /= NL - 1n;
      const vIdx = Number(x % V);
      x /= V;
      const n1Idx = Number(x % NL);
      const aIdx = Number(x / NL);
      const n2Idx = n2Raw >= n1Idx ? n2Raw + 1 : n2Raw;
      return [nouns[n1Idx], verbs[vIdx], adjs[aIdx], nouns[n2Idx]];
    }
    let y = perm.scramble(2, tierIdx) % CAP_OCEAN;
    if (y < CAP_O1) {
      const n2Raw = Number(y % (NT - 1n));
      y /= NT - 1n;
      const vIdx = Number(y % V);
      y /= V;
      const n1Off = Number(y % NO);
      const aIdx = Number(y / NO);
      const n1Idx = meta.n_land + n1Off;
      const n2Idx = n2Raw >= n1Idx ? n2Raw + 1 : n2Raw;
      return [nouns[n1Idx], verbs[vIdx], adjs[aIdx], nouns[n2Idx]];
    }
    let z = y - CAP_O1;
    const n2Off = Number(z % NO);
    z /= NO;
    const vIdx = Number(z % V);
    z /= V;
    const n1Idx = Number(z % NL);
    const aIdx = Number(z / NL);
    return [nouns[n1Idx], verbs[vIdx], adjs[aIdx], nouns[meta.n_land + n2Off]];
  };
}

function evaluate(name, encodeWords) {
  const out = {};
  for (const group of ['land', 'ocean']) {
    const items = ctrl[group];
    const phrases = [];
    let wordLenSum = 0;
    let sylSum = 0;
    let phraseLenSum = 0;
    let noLongWordCount = 0;
    let pk95Sum = 0;
    let fq50Sum = 0;
    let notInBrysSum = 0;
    let trueVerbCount = 0;
    let nounConc4Count = 0;
    const totalWords = items.length * 4;

    for (const it of items) {
      const words = encodeWords(BigInt(it.gridId), it.tier, BigInt(it.rank));
      const phrase = words.join(' ');
      phrases.push(phrase);
      phraseLenSum += phrase.length;
      if (words.every((w) => w.length <= 8)) noLongWordCount++;

      words.forEach((w, idx) => {
        wordLenSum += w.length;
        sylSum += syllables(w);
        const isV = idx === 1;
        const d = lookupWord(w, isV);
        if (!d) {
          notInBrysSum++;
        } else {
          if (d.pk >= 0.95) pk95Sum++;
          if (d.freq >= 50) fq50Sum++;
          if (isV && d.pos === 'Verb') trueVerbCount++;
          if ((idx === 0 || idx === 3) && d.conc >= 4.0) nounConc4Count++;
        }
      });
    }

    out[group] = {
      avgWordLen: (wordLenSum / totalWords).toFixed(2),
      avgSyl: (sylSum / totalWords).toFixed(2),
      avgPhraseLen: (phraseLenSum / items.length).toFixed(1),
      pctNoLong9: ((noLongWordCount / items.length) * 100).toFixed(1),
      pctPk95: ((pk95Sum / totalWords) * 100).toFixed(1),
      pctFq50: ((fq50Sum / totalWords) * 100).toFixed(1),
      pctMissing: ((notInBrysSum / totalWords) * 100).toFixed(1),
      pctTrueVerb: ((trueVerbCount / items.length) * 100).toFixed(1),
      pctConcreteNoun: ((nounConc4Count / (items.length * 2)) * 100).toFixed(1),
      phrases,
    };
  }
  return { name, ...out };
}

const results = [];
// 0. Control (already in control_group.json)
results.push(
  evaluate('Control', (gridId) => {
    // Use current generated wordlists
    const item =
      ctrl.land.find((x) => BigInt(x.gridId) === gridId) ||
      ctrl.ocean.find((x) => BigInt(x.gridId) === gridId);
    return item.words;
  })
);

for (const name of ['A_stats', 'B_slotfit', 'C_slotfit_irreg', 'D_slotfit_rebal']) {
  const dir = path.join(ROOT, 'data/eval/experiments', name);
  const meta = JSON.parse(fs.readFileSync(path.join(dir, 'meta.json'), 'utf8'));
  const enc = buildEncoderFromDir(dir, meta);
  results.push(evaluate(name, enc));
}

for (const group of ['land', 'ocean']) {
  console.log(`\n================ ${group.toUpperCase()} (EXACT SAME 1,000 4m GRIDS) ================`);
  console.log(
    'Candidate       | AvgLen | AvgSyl | Phrase | <=8ch% | pk>=95 | fq>=50 | VerbPOS | Conc>=4 | NoBrys'
  );
  console.log(
    '----------------|--------|--------|--------|--------|--------|--------|---------|---------|-------'
  );
  for (const r of results) {
    const m = r[group];
    console.log(
      `${r.name.padEnd(15)} | ${m.avgWordLen.padStart(6)} | ${m.avgSyl.padStart(6)} | ${m.avgPhraseLen.padStart(6)} | ${(m.pctNoLong9 + '%').padStart(6)} | ${(m.pctPk95 + '%').padStart(6)} | ${(m.pctFq50 + '%').padStart(6)} | ${(m.pctTrueVerb + '%').padStart(7)} | ${(m.pctConcreteNoun + '%').padStart(7)} | ${(m.pctMissing + '%').padStart(6)}`
    );
  }
}

console.log('\n=== SIDE-BY-SIDE: FIRST 15 LAND 4m GRIDS (Control vs B_slotfit vs C_irreg vs D_rebal) ===');
for (let i = 0; i < 15; i++) {
  console.log(
    `Grid #${String(i + 1).padStart(2)} (${ctrl.land[i].lat.toFixed(3)}, ${ctrl.land[i].lon.toFixed(3)}):`
  );
  console.log(`   Control : ${results[0].land.phrases[i]}`);
  console.log(`   B_slot  : ${results[2].land.phrases[i]}`);
  console.log(`   C_irreg : ${results[3].land.phrases[i]}`);
  console.log(`   D_rebal : ${results[4].land.phrases[i]}`);
}

console.log('\n=== SIDE-BY-SIDE: FIRST 10 OCEAN 4m GRIDS (Control vs B_slotfit vs C_irreg) ===');
for (let i = 0; i < 10; i++) {
  console.log(`Ocean #${String(i + 1).padStart(2)}:`);
  console.log(`   Control : ${results[0].ocean.phrases[i]}`);
  console.log(`   B_slot  : ${results[2].ocean.phrases[i]}`);
  console.log(`   C_irreg : ${results[3].ocean.phrases[i]}`);
}
