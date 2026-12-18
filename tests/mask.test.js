import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { getTotalCells, latLonToGridId } from '../src/core/grid.js';
import { TierMask } from '../src/core/mask.js';
import { NeuralStorybookPacker } from '../src/core/packer.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const GEN_DIR = path.resolve(__dirname, '../data/generated');

const mask = new TierMask(fs.readFileSync(path.join(GEN_DIR, 'tier_mask.bin')));
const packer = new NeuralStorybookPacker(fs.readFileSync(path.join(GEN_DIR, 'neural_tables.bin')));

test('4-tier sharp 2 km tier_mask.bin (FWMK v4) totals match exact WGS84 Earth cell count and fit inside Neural DP capacities', () => {
  const prime = mask.tierTotals[1];
  const urban = mask.tierTotals[2];
  const rural = mask.tierTotals[3];
  const wilderness = mask.tierTotals[4];

  assert.equal(mask.version, 4);
  assert.equal(mask.numTiers, 4);
  assert.equal(mask.tileSize, 512);
  assert.equal(prime + urban + rural + wilderness, getTotalCells());

  // Tier 1 Prime Populated is ultra-sharp (< 80B cells — >14x smaller than v0.2's 1,134B!)
  assert.ok(prime > 50_000_000_000n && prime < 80_000_000_000n, `Unexpected Tier 1 Prime count: ${prime}`);
  assert.ok(prime <= packer.tierCapacities[1], `Tier 1 Prime exceeded capacity: ${prime}`);
  assert.ok(urban > 0n && urban <= packer.tierCapacities[2], `Tier 2 Urban exceeded capacity: ${urban}`);
  assert.ok(rural > 0n && rural <= packer.tierCapacities[3], `Tier 3 Rural exceeded capacity: ${rural}`);
  assert.ok(wilderness > 0n && wilderness <= packer.tierCapacities[4], `Tier 4 Wilderness exceeded capacity: ${wilderness}`);
  // Confirm >= 1B surplus Tier 1 Prime phrases preserved for Genesis Pins
  assert.ok(packer.tierCapacities[1] - prime > 1_000_000_000n);
});

test('major Anglosphere & global cities classify into Tier 1 Prime; empty steppes/deserts/oceans cleanly in Tier 4', () => {
  const tier1Coords = [
    ['London (Big Ben)', 51.5007, -0.1246],
    ['Edinburgh (Castle)', 55.9486, -3.1999],
    ['New York (Times Square)', 40.758, -73.9855],
    ['San Francisco (Golden Gate)', 37.8199, -122.4783],
    ['Toronto (CN Tower)', 43.6426, -79.3871],
    ['Sydney (Opera House)', -33.8568, 151.2153],
    ['Dublin (Trinity)', 53.3438, -6.2546],
    ['Tokyo (Shibuya)', 35.6595, 139.7005],
    ['Paris (Eiffel Tower)', 48.8584, 2.2945],
    ['Amsterdam (Central)', 52.3791, 4.9003],
    ['Singapore (Marina Bay)', 1.2834, 103.8607],
  ];
  for (const [name, lat, lon] of tier1Coords) {
    assert.equal(mask.getTierAtLatLon(lat, lon), 1, `Expected Tier 1 (Prime Populated) for ${name}`);
  }

  const habitedCoords = [
    ['Bourton-on-the-Water, Cotswolds', 51.8842, -1.7568],
    ['Lake District (Keswick), UK', 54.6013, -3.1347],
    ['Cornwall (Truro), UK', 50.2632, -5.051],
    ['Swiss Alps (Zermatt)', 46.0207, 7.7491],
    ['Machu Picchu, Peru', -13.1631, -72.545],
    ['Hays, Kansas, USA', 38.8792, -99.3268],
  ];
  for (const [name, lat, lon] of habitedCoords) {
    const t = mask.getTierAtLatLon(lat, lon);
    assert.ok(t >= 1 && t <= 3, `Expected Habited Tier 1-3 for ${name}, got ${t}`);
  }

  const tier4Coords = [
    ['Mongolia Empty Steppe (v0.2 bug regression!)', 47.49853, 101.31074],
    ['Sahara Desert (center)', 23.0, 13.0],
    ['Deep Amazon Rainforest', -4.5, -64.0],
    ['Antarctica (South Pole)', -89.0, 0.0],
    ['Greenland Ice Sheet', 72.0, -40.0],
    ['Australian Outback (center)', -24.5, 130.0],
    ['Rub al Khali Desert', 20.0, 51.0],
    ['Northern Siberia Tundra', 70.5, 105.0],
    ['Mid-Atlantic Ocean', 30.0, -40.0],
    ['Point Nemo (South Pacific)', -48.8767, -123.3933],
    ['Indian Ocean', -20.0, 80.0],
  ];
  for (const [name, lat, lon] of tier4Coords) {
    assert.equal(mask.getTierAtLatLon(lat, lon), 4, `Expected Tier 4 (Wilderness/Ocean) for ${name}`);
  }
});

test('tier boundary indices (0 and total-1) round-trip exactly for all 4 tiers', () => {
  for (const tier of [1, 2, 3, 4]) {
    const last = mask.tierTotals[tier] - 1n;
    for (const idx of [0n, 1n, last - 1n, last]) {
      const gridId = mask.tierToGridId(tier, idx);
      const back = mask.gridIdToTier(gridId);
      assert.deepEqual(back, { tier, tierLocalIdx: idx }, `Boundary round-trip failed for tier=${tier}, idx=${idx}`);
    }
  }
});

test('1,000 pseudo-random global coordinates round-trip exactly through gridId <-> (tier, tierLocalIdx)', () => {
  let seed = 0xfeedface;
  const rand = () => {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };

  const seenTiers = new Set();
  for (let i = 0; i < 1000; i++) {
    const lat = rand() * 180.0 - 90.0;
    const lon = rand() * 360.0 - 180.0;
    const gridId = latLonToGridId(lat, lon);
    const { tier, tierLocalIdx } = mask.gridIdToTier(gridId);
    seenTiers.add(tier);
    const backGridId = mask.tierToGridId(tier, tierLocalIdx);
    assert.equal(backGridId, gridId, `Round-trip failed at i=${i} (${lat}, ${lon}) tier=${tier}`);
  }
  assert.ok(seenTiers.has(2) && seenTiers.has(3) && seenTiers.has(4), `Expected global sample to hit tiers 2-4, saw ${[...seenTiers]}`);
});
