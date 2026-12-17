import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { getTotalCells, latLonToGridId } from '../src/core/grid.js';
import { TierMask } from '../src/core/mask.js';
import { NeuralFourTemplatePacker } from '../src/core/packer.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const GEN_DIR = path.resolve(__dirname, '../data/generated');

const mask = new TierMask(fs.readFileSync(path.join(GEN_DIR, 'tier_mask.bin')));
const packer = new NeuralFourTemplatePacker(fs.readFileSync(path.join(GEN_DIR, 'neural_tables.bin')));

test('3-tier tier_mask.bin (FWMK v3) totals match exact WGS84 Earth cell count and fit inside Neural DP capacities', () => {
  const populated = mask.tierTotals[1];
  const rural = mask.tierTotals[2];
  const wilderness = mask.tierTotals[3];

  assert.equal(mask.version, 3);
  assert.equal(populated + rural + wilderness, getTotalCells());
  assert.ok(populated > 0n && populated <= packer.tierCapacities[1], `Tier 1 Populated exceeded capacity: ${populated}`);
  assert.ok(rural > 0n && rural <= packer.tierCapacities[2], `Tier 2 Rural exceeded capacity: ${rural}`);
  assert.ok(wilderness > 0n && wilderness <= packer.tierCapacities[3], `Tier 3 Wilderness exceeded capacity: ${wilderness}`);
  // Confirm >= 50B surplus Tier 1A phrases preserved for Genesis Pins
  assert.ok(packer.tierCapacities[1] - populated > 50_000_000_000n);
});

test('populated cities/towns/parks classify into Tier 1 (<=30km+Urban); rural habited into Tier 2 (30..75km); wilderness/oceans into Tier 3', () => {
  const tier1Coords = [
    ['London (Big Ben)', 51.5007, -0.1246],
    ['New York (Times Square)', 40.758, -73.9855],
    ['Tokyo (Shibuya)', 35.6595, 139.7005],
    ['Sydney (Opera House)', -33.8568, 151.2153],
    ['Paris (Eiffel Tower)', 48.8584, 2.2945],
    ['San Francisco (Golden Gate)', 37.8199, -122.4783],
  ];
  for (const [name, lat, lon] of tier1Coords) {
    assert.equal(mask.getTierAtLatLon(lat, lon), 1, `Expected Tier 1 (Populated) for ${name}`);
  }

  const tier2Coords = [
    ['Cornwall, UK', 50.266, -5.0527],
    ['Lake District, UK', 54.4609, -3.0886],
    ['Swiss Alps (Zermatt)', 46.0207, 7.7491],
    ['Machu Picchu, Peru', -13.1631, -72.545],
  ];
  for (const [name, lat, lon] of tier2Coords) {
    assert.equal(mask.getTierAtLatLon(lat, lon), 2, `Expected Tier 2 (Rural Habited) for ${name}`);
  }

  const tier1or2Coords = [
    ['Scottish Highlands (Ben Nevis)', 56.7969, -5.0036],
    ['Rural Kansas, USA', 38.5, -99.5],
  ];
  for (const [name, lat, lon] of tier1or2Coords) {
    const t = mask.getTierAtLatLon(lat, lon);
    assert.ok(t === 1 || t === 2, `Expected Habited Tier 1 or 2 for ${name}, got ${t}`);
  }

  const tier3Coords = [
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
  for (const [name, lat, lon] of tier3Coords) {
    assert.equal(mask.getTierAtLatLon(lat, lon), 3, `Expected Tier 3 (Wilderness/Ocean) for ${name}`);
  }
});

test('tier boundary indices (0 and total-1) round-trip exactly for all 3 tiers', () => {
  for (const tier of [1, 2, 3]) {
    const last = mask.tierTotals[tier] - 1n;
    for (const idx of [0n, 1n, last - 1n, last]) {
      const gridId = mask.tierToGridId(tier, idx);
      const back = mask.gridIdToTier(gridId);
      assert.deepEqual(back, { tier, tierLocalIdx: idx }, `Boundary round-trip failed for tier=${tier}, idx=${idx}`);
    }
  }
});

test('500 pseudo-random global coordinates round-trip exactly through gridId <-> (tier, tierLocalIdx)', () => {
  let seed = 0xfeedface;
  const rand = () => {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };

  const seenTiers = new Set();
  for (let i = 0; i < 500; i++) {
    const lat = rand() * 180.0 - 90.0;
    const lon = rand() * 360.0 - 180.0;
    const gridId = latLonToGridId(lat, lon);
    const { tier, tierLocalIdx } = mask.gridIdToTier(gridId);
    seenTiers.add(tier);
    const backGridId = mask.tierToGridId(tier, tierLocalIdx);
    assert.equal(backGridId, gridId, `Round-trip failed at i=${i} (${lat}, ${lon}) tier=${tier}`);
  }
  assert.deepEqual([...seenTiers].sort(), [1, 2, 3], 'Expected random sample to hit all 3 tiers');
});
