/**
 * Build deterministic 1,000-grid Control Groups across ALL 3 Habited Tiers in v0.3:
 *   - Tier 1 (`Prime Populated`, 67.7B cells — sharp 2 km Anglosphere + global urban cores)
 *   - Tier 2 (`Global Urban & Towns`, 587.8B cells)
 *   - Tier 3 (`Rural Habited`, 1,291.7B cells)
 *
 * Uses locked 64-bit SplitMix64 PRNGs over exact Tier 1, 2, and 3 ranks so every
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

const SEED_T1 = 0x4841424954454431n; // "HABITED1" -> Tier 1 Prime Populated
const SEED_T2 = 0x4841424954454432n; // "HABITED2" -> Tier 2 Global Urban & Towns
const SEED_T3 = 0x4841424954454433n; // "HABITED3" -> Tier 3 Rural Habited
const COUNT = 1000;

const codec = loadCodec();
const habited = sampleTier(codec, 1, SEED_T1, COUNT);
const urban = sampleTier(codec, 2, SEED_T2, COUNT);
const rural = sampleTier(codec, 3, SEED_T3, COUNT);

fs.mkdirSync(EVAL_DIR, { recursive: true });
fs.writeFileSync(
  path.join(EVAL_DIR, 'habited_control_1000.json'),
  JSON.stringify(
    {
      version: 'v0.3-habited-control-1000',
      createdAt: new Date().toISOString(),
      seeds: {
        tier1Prime: `0x${SEED_T1.toString(16)}`,
        tier2Urban: `0x${SEED_T2.toString(16)}`,
        tier3Rural: `0x${SEED_T3.toString(16)}`,
      },
      tierTotalCells: {
        1: codec.mask.tierTotals[1].toString(),
        2: codec.mask.tierTotals[2].toString(),
        3: codec.mask.tierTotals[3].toString(),
        4: codec.mask.tierTotals[4].toString(),
      },
      templates: ['SVO-ObjAdj', 'SubjAdj-SVO', 'Royal-Intr', 'Spatial-L', 'Spatial-R'],
      count: habited.length,
      habited,
      urban,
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

console.log(
  `Saved ${habited.length} Tier 1 (Prime) + ${urban.length} Tier 2 (Global Urban) + ${rural.length} Tier 3 (Rural) control grids to ${EVAL_DIR}`
);
console.log('\nFirst 15 Tier 1 (Prime Populated) control phrases:');
for (const x of habited.slice(0, 15)) {
  console.log(`  ${String(x.index + 1).padStart(2)}. [${x.templateName.padEnd(11)}] ${x.phrase.padEnd(36)} (${x.lat}, ${x.lon})`);
}
