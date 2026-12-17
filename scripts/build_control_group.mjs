/**
 * Build deterministic Control Group:
 *   - 1,000 uniform random Land & Coast (Tier 1) 4-word addresses
 *   - 1,000 uniform random Open Ocean (Tier 2) 4-word addresses
 *
 * Uses a fixed deterministic PRNG seed (Mulberry32 / SplitMix64) over exact Tier ranks
 * so future scoring/curation experiments can be compared apples-to-apples against the
 * exact same geographic cells AND distribution!
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { loadCodec } from '../server.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const EVAL_DIR = path.join(ROOT, 'data/eval');

// Deterministic 64-bit SplitMix64 PRNG so the 2,000 control cells never change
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

const codec = loadCodec();
const nextU64 = createSplitMix64(0x4f5552574f524453n); // "OURWORDS"

function sampleTier(tier, count) {
  const total = codec.mask.tierTotals[tier];
  const samples = [];
  for (let i = 0; i < count; i++) {
    const rank = nextU64() % total;
    const gridId = codec.mask.tierToGridId(tier, rank);
    const addr = codec.encodeGridId(gridId);
    samples.push({
      index: i,
      tier,
      rank: rank.toString(),
      gridId: gridId.toString(),
      lat: Number(addr.bbox.centerLat.toFixed(6)),
      lon: Number(addr.bbox.centerLon.toFixed(6)),
      phrase: addr.phrase,
      words: addr.words, // [n1, verb, adj, n2]
    });
  }
  return samples;
}

const land = sampleTier(1, 1000);
const ocean = sampleTier(2, 1000);

fs.mkdirSync(EVAL_DIR, { recursive: true });
fs.writeFileSync(
  path.join(EVAL_DIR, 'control_group.json'),
  JSON.stringify(
    {
      version: 'v0.1-alpha-control',
      createdAt: new Date().toISOString(),
      seed: '0x4f5552574f524453',
      grammar: 'N1 + Verb(-ed) + Adj + N2',
      counts: { land: land.length, ocean: ocean.length },
      land,
      ocean,
    },
    null,
    2
  ) + '\n',
  'utf8'
);

fs.writeFileSync(
  path.join(EVAL_DIR, 'control_land_1000.txt'),
  land.map((x) => x.phrase).join('\n') + '\n',
  'utf8'
);
fs.writeFileSync(
  path.join(EVAL_DIR, 'control_ocean_1000.txt'),
  ocean.map((x) => x.phrase).join('\n') + '\n',
  'utf8'
);

console.log(`Saved 1,000 Land + 1,000 Ocean control phrases to ${EVAL_DIR}`);
console.log('\nFirst 15 Land control phrases:');
for (const x of land.slice(0, 15)) console.log(' ', x.phrase);
console.log('\nFirst 15 Ocean control phrases:');
for (const x of ocean.slice(0, 15)) console.log(' ', x.phrase);
