/**
 * Stage 1: Deterministic WGS84 4m x 4m Latitude-Band Grid
 * Exact implementation of Section 2.1 & Section 4 (Stage 1) of the specification.
 * Works identically in Node.js and modern browsers (pure ES module, zero deps).
 */

export const WGS84_A = 6378137.0;
export const WGS84_B = 6356752.314245;
export const WGS84_E2 = 1.0 - (WGS84_B * WGS84_B) / (WGS84_A * WGS84_A);
export const CELL_SIZE_M = 4.0;
export const MERIDIONAL_POLE_TO_POLE_M = 20003931.46;

export const N_LAT = Math.ceil(MERIDIONAL_POLE_TO_POLE_M / CELL_SIZE_M); // 5,000,983
export const DELTA_LAT_DEG = 180.0 / N_LAT;
export const DELTA_LAT_RAD = Math.PI / N_LAT;

export const CHECKPOINT_STRIDE = 1024;
export const NUM_CHECKPOINTS = Math.ceil(N_LAT / CHECKPOINT_STRIDE); // 4,884

// Hold N_LON constant across 4,096-row (~16.4 km) latitude zones so zoomed-in
// city/street maps form a crisp, razor-straight 4m x 4m square grid (+0.00003% total cells).
export const ZONE_ROWS = 4096;

/**
 * Midpoint latitude of the 4,096-row zone containing `row`, and row midpoint latitude.
 */
export function rowMidpointLatRad(row) {
  return -Math.PI / 2 + (row + 0.5) * DELTA_LAT_RAD;
}

export function zoneMidpointLatRad(row) {
  const zStart = Math.floor(row / ZONE_ROWS) * ZONE_ROWS;
  const zEnd = Math.min(N_LAT, zStart + ZONE_ROWS);
  return -Math.PI / 2 + ((zStart + zEnd) * 0.5) * DELTA_LAT_RAD;
}

export function parallelCircumferenceM(phiRad) {
  const sinPhi = Math.sin(phiRad);
  const cosPhi = Math.cos(phiRad);
  const nu = WGS84_A / Math.sqrt(1.0 - WGS84_E2 * sinPhi * sinPhi);
  return 2.0 * Math.PI * nu * cosPhi;
}

export function nLon(row) {
  if (row < 0 || row >= N_LAT) {
    throw new RangeError(`row out of bounds: ${row}`);
  }
  const phi = zoneMidpointLatRad(row);
  const c = parallelCircumferenceM(phi);
  return Math.max(1, Math.ceil(c / CELL_SIZE_M));
}

// Lazy-initialized 4,884-entry BigUint64Array checkpoint table (~39 KB) + total cell count
let _checkpoints = null;
let _totalCells = null;

function ensureCheckpoints() {
  if (_checkpoints !== null) return;
  const checkpoints = new BigUint64Array(NUM_CHECKPOINTS);
  let acc = 0n;
  for (let r = 0; r < N_LAT; r++) {
    if ((r & (CHECKPOINT_STRIDE - 1)) === 0) {
      checkpoints[r >>> 10] = acc;
    }
    acc += BigInt(nLon(r));
  }
  _checkpoints = checkpoints;
  _totalCells = acc;
}

export function getCheckpoints() {
  ensureCheckpoints();
  return _checkpoints;
}

export function getTotalCells() {
  ensureCheckpoints();
  return _totalCells;
}

/**
 * Compute exact BigInt row_offset(row) by summing <= 1,023 rows from the nearest checkpoint.
 */
export function rowOffset(row) {
  if (row < 0 || row >= N_LAT) {
    throw new RangeError(`row out of bounds: ${row}`);
  }
  ensureCheckpoints();
  const cpIdx = row >>> 10;
  const startRow = cpIdx << 10;
  let offset = _checkpoints[cpIdx];
  for (let r = startRow; r < row; r++) {
    offset += BigInt(nLon(r));
  }
  return offset;
}

/**
 * Convert (lat, lon) in WGS84 degrees -> { row, col }.
 */
export function latLonToRowCol(lat, lon) {
  if (!Number.isFinite(lat) || !Number.isFinite(lon)) {
    throw new RangeError(`Invalid coordinates: (${lat}, ${lon})`);
  }
  let row = Math.floor((lat + 90.0) / DELTA_LAT_DEG);
  if (row < 0) row = 0;
  else if (row >= N_LAT) row = N_LAT - 1;

  const cols = nLon(row);
  let lonShift = ((lon + 180.0) % 360.0 + 360.0) % 360.0;
  if (lonShift >= 360.0) lonShift = 0.0;
  let col = Math.floor(lonShift / (360.0 / cols));
  if (col < 0) col = 0;
  else if (col >= cols) col = cols - 1;

  return { row, col };
}

/**
 * Convert (row, col) -> uint64/BigInt grid_id.
 */
export function rowColToGridId(row, col) {
  const cols = nLon(row);
  if (col < 0 || col >= cols) {
    throw new RangeError(`col ${col} out of bounds for row ${row} (nLon=${cols})`);
  }
  return rowOffset(row) + BigInt(col);
}

/**
 * Convert (lat, lon) -> BigInt grid_id.
 */
export function latLonToGridId(lat, lon) {
  const { row, col } = latLonToRowCol(lat, lon);
  return rowColToGridId(row, col);
}

/**
 * Invert BigInt grid_id -> { row, col } using binary search over 4,884 checkpoints
 * followed by a linear scan across <= 1,023 rows.
 */
export function gridIdToRowCol(gridId) {
  const id = typeof gridId === 'bigint' ? gridId : BigInt(gridId);
  ensureCheckpoints();
  if (id < 0n || id >= _totalCells) {
    throw new RangeError(`grid_id out of bounds: ${id}`);
  }

  // Binary search largest checkpoint <= id
  let lo = 0;
  let hi = NUM_CHECKPOINTS - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >>> 1;
    if (_checkpoints[mid] <= id) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }

  let row = lo << 10;
  let offset = _checkpoints[lo];
  while (row < N_LAT) {
    const cols = BigInt(nLon(row));
    if (id < offset + cols) {
      return { row, col: Number(id - offset) };
    }
    offset += cols;
    row++;
  }
  throw new Error(`Unreachable grid_id decode failure for ${id}`);
}

/**
 * Return geographic bounding box and center for a (row, col) cell.
 */
export function rowColToBbox(row, col) {
  const cols = nLon(row);
  if (col < 0 || col >= cols) {
    throw new RangeError(`col ${col} out of bounds for row ${row} (nLon=${cols})`);
  }
  const south = -90.0 + row * DELTA_LAT_DEG;
  const north = row === N_LAT - 1 ? 90.0 : -90.0 + (row + 1) * DELTA_LAT_DEG;
  const lonStep = 360.0 / cols;
  const west = -180.0 + col * lonStep;
  const east = col === cols - 1 ? 180.0 : -180.0 + (col + 1) * lonStep;
  const centerLat = (south + north) * 0.5;
  const centerLon = (west + east) * 0.5;
  const heightM = MERIDIONAL_POLE_TO_POLE_M / N_LAT;
  const widthM = parallelCircumferenceM(rowMidpointLatRad(row)) / cols;
  const diagonalM = Math.hypot(widthM, heightM);

  return {
    row,
    col,
    south,
    north,
    west,
    east,
    centerLat,
    centerLon,
    widthM,
    heightM,
    diagonalM,
  };
}

export function gridIdToBbox(gridId) {
  const { row, col } = gridIdToRowCol(gridId);
  return rowColToBbox(row, col);
}

/**
 * Haversine distance in meters between two WGS84 coordinates (mean Earth radius 6,371,008.8 m).
 */
export function haversineMeters(lat1, lon1, lat2, lon2) {
  const R = 6371008.8;
  const toRad = Math.PI / 180.0;
  const dLat = (lat2 - lat1) * toRad;
  const dLon = (lon2 - lon1) * toRad;
  const a =
    Math.sin(dLat * 0.5) ** 2 +
    Math.cos(lat1 * toRad) * Math.cos(lat2 * toRad) * Math.sin(dLon * 0.5) ** 2;
  return 2 * R * Math.asin(Math.min(1.0, Math.sqrt(a)));
}
