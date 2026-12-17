import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { getTotalCells, latLonToGridId } from '../src/core/grid.js';
import { TierMask } from '../src/core/mask.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const MASK_PATH = path.resolve(__dirname, '../data/generated/tier_mask.bin');

const mask = new TierMask(fs.readFileSync(MASK_PATH));

test('2-tier tier_mask.bin totals match exact WGS84 Earth cell count and Habited/Non-inhabited capacities', () => {
  const habited = mask.tierTotals[1];
  const nonInhabited = mask.tierTotals[2];

  assert.equal(habited + nonInhabited, getTotalCells());
  assert.ok(habited > 0n && habited <= 3_795_862_500_000n, `Habited exceeded capacity: ${habited}`);
  assert.ok(nonInhabited > 0n && nonInhabited <= 28_712_812_500_000n, `Non-inhabited exceeded capacity: ${nonInhabited}`);
  // Confirm >= 100B surplus Habited phrases preserved for Genesis Pins
  assert.ok(3_795_862_500_000n - habited > 100_000_000_000n);
});

test('populated cities, towns, countryside & parks classify into Tier 1 (Habited); extreme wilderness & oceans into Tier 2 (Non-inhabited)', () => {
  const habitedCoords = [
    ['London (Big Ben)', 51.5007, -0.1246],
    ['New York (Times Square)', 40.758, -73.9855],
    ['Tokyo (Shibuya)', 35.6595, 139.7005],
    ['Sydney (Opera House)', -33.8568, 151.2153],
    ['Paris (Eiffel Tower)', 48.8584, 2.2945],
    ['Scottish Highlands (Ben Nevis)', 56.7969, -5.0036],
    ['Lake District, UK', 54.4609, -3.0886],
    ['Cornwall, UK', 50.266, -5.0527],
    ['Swiss Alps (Zermatt)', 46.0207, 7.7491],
    ['Rural Kansas, USA', 38.5, -99.5],
  ];
  for (const [name, lat, lon] of habitedCoords) {
    assert.equal(mask.getTierAtLatLon(lat, lon), 1, `Expected Tier 1 (Habited) for ${name}`);
  }

  const nonInhabitedCoords = [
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
  for (const [name, lat, lon] of nonInhabitedCoords) {
    assert.equal(mask.getTierAtLatLon(lat, lon), 2, `Expected Tier 2 (Non-inhabited) for ${name}`);
  }
});

test('tier boundary indices (0 and total-1) round-trip exactly for Habited and Non-inhabited', () => {
  for (const tier of [1, 2]) {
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
  assert.deepEqual([...seenTiers].sort(), [1, 2], 'Expected random sample to hit both Habited and Non-inhabited');
});
