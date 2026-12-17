/**
 * Build deterministic 1,000-grid Tier 1A (Populated & Visited <= 30 km + Urban)
 * AND 1,000-grid Tier 1B (Rural Habited 30..75 km) Control Groups.
 *
 * Uses locked 64-bit SplitMix64 PRNGs over exact Tier 1 and Tier 2 ranks so every
 * Mental Imagery, Speech Clarity & Sentence-ness benchmark is reproducible and
 * apples-to-apples comparable.
 *
 * Preserves legacy data/eval/control_group.json and data/eval/baseline_v01_snapshot.json untouched!
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { loadCodec } from '../server.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const EVAL_DIR = path.join(ROOT, 'data/eval');

function createSplitMix64(seed) {
  let state = BigInt(seed) & 0xffffffffffffffffn;
  const MASK64 = 0xffffffffffffffffn;
  return () => {
    state = (state + 0x9e3779b97f4a7c15n) & MASK64;
    let z = state;
    z = ((z ^ (z >> 30n)) * 0xbf58476d1ce4e5b9n) & MASK64;
    z = ((z ^ (z >> 27n)) * 0x94d049bb133111ebn) & MASK64;
    return (z ^ (z >> 31n)) & MASK64;
  };
}

function sampleTier(codec, tier, seed, count) {
  const nextU64 = createSplitMix64(seed);
  const total = codec.mask.tierTotals[tier];
  const seen = new Set();
  const rows = [];
  while (rows.length < count) {
    const rank = nextU64() % total;
    const key = rank.toString();
    if (seen.has(key)) continue;
    seen.add(key);

    const gridId = codec.mask.tierToGridId(tier, rank);
    const addr = codec.encodeGridId(gridId);
    rows.push({
      index: rows.length,
      tier,
      template: addr.template,
      templateName: addr.templateName,
      rank: key,
      gridId: gridId.toString(),
      lat: Number(addr.bbox.centerLat.toFixed(6)),
      lon: Number(addr.bbox.centerLon.toFixed(6)),
      phrase: addr.phrase,
      words: addr.words,
      indices: addr.indices,
      box: addr.box,
    });
  }
  return rows;
}

const SEED_T1A = 0x4841424954454431n; // "HABITED1"
const SEED_T1B = 0x4841424954454432n; // "HABITED2"
const COUNT = 1000;

const codec = loadCodec();
const habited = sampleTier(codec, 1, SEED_T1A, COUNT);
const rural = sampleTier(codec, 2, SEED_T1B, COUNT);

fs.mkdirSync(EVAL_DIR, { recursive: true });
fs.writeFileSync(
  path.join(EVAL_DIR, 'habited_control_1000.json'),
  JSON.stringify(
    {
      version: 'v0.2-habited-control-1000',
      createdAt: new Date().toISOString(),
      seeds: {
        tier1a: `0x${SEED_T1A.toString(16)}`,
        tier1b: `0x${SEED_T1B.toString(16)}`,
      },
      tierTotalCells: {
        1: codec.mask.tierTotals[1].toString(),
        2: codec.mask.tierTotals[2].toString(),
        3: codec.mask.tierTotals[3].toString(),
      },
      templates: ['SVO-Adj', 'SVO-Adv', 'Royal-Intr', 'Spatial-Prep'],
      count: habited.length,
      habited,
      rural,
    },
    null,
    2
  ) + '\n',
  'utf8'
);

fs.writeFileSync(
  path.join(EVAL_DIR, 'habited_control_1000.txt'),
  habited.map((x) => x.phrase).join('\n') + '\n',
  'utf8'
);

console.log(`Saved ${habited.length} Tier 1A (Populated) + ${rural.length} Tier 1B (Rural Habited) control grids to ${EVAL_DIR}`);
console.log('\nFirst 15 Tier 1A (Populated <=30km+Urban) control phrases:');
for (const x of habited.slice(0, 15)) {
  console.log(`  ${String(x.index + 1).padStart(2)}. [${x.templateName.padEnd(12)}] ${x.phrase.padEnd(36)} (${x.lat}, ${x.lon})`);
}
