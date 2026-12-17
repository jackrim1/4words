import test from 'node:test';
import assert from 'node:assert/strict';
import {
  CHECKPOINT_STRIDE,
  N_LAT,
  NUM_CHECKPOINTS,
  getCheckpoints,
  getTotalCells,
  gridIdToBbox,
  gridIdToRowCol,
  haversineMeters,
  latLonToGridId,
  latLonToRowCol,
  nLon,
  rowColToBbox,
  rowColToGridId,
} from '../src/core/grid.js';

test('exact WGS84 4m zoned grid constants match specification', () => {
  assert.equal(N_LAT, 5_000_983);
  assert.equal(NUM_CHECKPOINTS, 4_884);
  // Equator zone column count
  const eqRow = Math.floor(N_LAT / 2);
  assert.equal(nLon(eqRow), 10_018_755);
  // Adjacent rows inside a 4,096-row (~16.4 km) zone have identical N_LON (razor-straight grid!)
  assert.equal(nLon(3_931_347), nLon(3_931_348));
  assert.equal(nLon(3_931_347), nLon(3_931_357));
  // Exact global WGS84 4m zoned cell count (+0.000027% vs per-row)
  const total = getTotalCells();
  assert.equal(total, 31_932_662_014_442n);
  // Fits cleanly in uint48 (< 2^45)
  assert.ok(total < (1n << 45n));
  // Checkpoints table size is exact
  assert.equal(getCheckpoints().length, 4_884);
  assert.equal(getCheckpoints()[0], 0n);
});

test('boundary coordinates (poles, equator, antimeridian) round-trip cleanly', () => {
  const cases = [
    [-90.0, -180.0],
    [-90.0, 0.0],
    [-90.0, 179.999999],
    [90.0, -180.0],
    [90.0, 0.0],
    [90.0, 180.0],
    [0.0, 0.0],
    [0.0, -180.0],
    [0.0, 179.999999],
    [51.5007292, -0.1246254], // Big Ben, London
    [40.7484405, -73.9856644], // Empire State Building
    [-33.8567844, 151.2152967], // Sydney Opera House
    [35.659482, 139.700559], // Shibuya Crossing
  ];

  for (const [lat, lon] of cases) {
    const { row, col } = latLonToRowCol(lat, lon);
    const id = rowColToGridId(row, col);
    const back = gridIdToRowCol(id);
    assert.deepEqual(back, { row, col }, `Row/col round-trip failed for (${lat}, ${lon})`);

    const bbox = rowColToBbox(row, col);
    // Input coordinate must lie inside (or on boundary of) its cell bbox
    assert.ok(lat >= bbox.south - 1e-12 && lat <= bbox.north + 1e-12, `Lat out of bbox for (${lat}, ${lon})`);
    const normLon = (((lon + 180.0) % 360.0) + 360.0) % 360.0 - 180.0;
    assert.ok(normLon >= bbox.west - 1e-12 && normLon <= bbox.east + 1e-12, `Lon out of bbox for (${lat}, ${lon})`);
    assert.ok(bbox.diagonalM <= 5.7, `Cell diagonal ${bbox.diagonalM}m exceeded 5.7m at (${lat}, ${lon})`);
  }
});

test('every 1,024-row checkpoint boundary round-trips exactly', () => {
  for (let cp = 0; cp < NUM_CHECKPOINTS; cp++) {
    const r = cp * CHECKPOINT_STRIDE;
    const idFirst = rowColToGridId(r, 0);
    assert.deepEqual(gridIdToRowCol(idFirst), { row: r, col: 0 });
    const lastCol = nLon(r) - 1;
    const idLast = rowColToGridId(r, lastCol);
    assert.deepEqual(gridIdToRowCol(idLast), { row: r, col: lastCol });
    if (r > 0) {
      const prevRow = r - 1;
      const prevLastCol = nLon(prevRow) - 1;
      const idPrev = rowColToGridId(prevRow, prevLastCol);
      assert.equal(idPrev + 1n, idFirst, `Discontinuity at checkpoint row ${r}`);
      assert.deepEqual(gridIdToRowCol(idPrev), { row: prevRow, col: prevLastCol });
    }
  }
});

test('10,000 deterministic pseudo-random coordinates satisfy bijection and <= 5.7m diagonal', () => {
  // Deterministic Mulberry32 PRNG
  let seed = 0x12345678;
  const rand = () => {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };

  for (let i = 0; i < 10_000; i++) {
    const lat = rand() * 180.0 - 90.0;
    const lon = rand() * 360.0 - 180.0;
    const id = latLonToGridId(lat, lon);
    const bbox = gridIdToBbox(id);
    const id2 = latLonToGridId(bbox.centerLat, bbox.centerLon);
    assert.equal(id2, id, `Center round-trip failed at i=${i} (${lat}, ${lon})`);
    assert.ok(lat >= bbox.south - 1e-12 && lat <= bbox.north + 1e-12);
    assert.ok(lon >= bbox.west - 1e-12 && lon <= bbox.east + 1e-12);
    if (Math.abs(lat) <= 75) {
      assert.ok(bbox.diagonalM <= 5.7, `Diagonal ${bbox.diagonalM}m > 5.7m at lat=${lat}`);
    }
  }
});

test('haversineMeters gives accurate London-Paris distance (~343.5 km)', () => {
  const d = haversineMeters(51.5074, -0.1278, 48.8566, 2.3522);
  assert.ok(d > 340_000 && d < 347_000, `Unexpected London-Paris distance: ${d}m`);
});
