/**
 * Stage 2: 3-Tier Coarse Spatial Tier Mask Reader (`FWMK` v3: grid_id <-> (tier, tier_local_idx))
 * Pure ES module (zero dependencies) — works identically in Node.js and modern browsers.
 *
 * 3-Tier Architecture (C1):
 *   tier = 1: Tier 1A · Populated & Visited Earth (<= 30 km + Urban, RLE code 2)
 *   tier = 2: Tier 1B · Rural Habited (30..75 km, RLE code 1)
 *   tier = 3: Tier 2  · Wilderness & Oceans       (RLE code 0)
 *
 * Because ZONE_ROWS (4096) is a multiple of TILE_SIZE (1024), nLon(r) is constant across
 * every 1,024-row band, making rank/select O(runs in band) with zero per-row loops!
 */

import {
  N_LAT,
  gridIdToRowCol,
  latLonToRowCol,
  nLon,
  rowColToGridId,
} from './grid.js';

const MAGIC = 0x4b4d5746; // "FWMK" little-endian
const CODE_TO_TIER_V3 = [3, 2, 1]; // code 0 -> Tier 3, code 1 -> Tier 2, code 2 -> Tier 1
const TIER_TO_CODE_V3 = [0, 2, 1, 0]; // index by tier 1, 2, 3

export class TierMask {
  constructor(buffer) {
    const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
    const aligned = new ArrayBuffer(bytes.byteLength);
    new Uint8Array(aligned).set(bytes);
    const dv = new DataView(aligned);

    const magic = dv.getUint32(0, true);
    if (magic !== MAGIC) {
      throw new Error(`Invalid tier_mask.bin magic: 0x${magic.toString(16)}`);
    }
    this.version = dv.getUint32(4, true);
    if (this.version !== 3) {
      throw new Error(`Expected tier_mask.bin v3 (3-tier C1 mask), got v${this.version}`);
    }
    this.tileSize = dv.getUint32(8, true);
    this.nBands = dv.getUint32(12, true);
    this.totalRuns = dv.getUint32(16, true);
    this.numTiers = dv.getUint32(20, true) || 3;

    if (this.tileSize !== 1024 || this.numTiers !== 3) {
      throw new Error(`Unsupported mask params: tileSize=${this.tileSize}, numTiers=${this.numTiers}`);
    }

    let offset = 24;
    const cumLen = (this.nBands + 1) * 3;
    this.cumCounts = new BigUint64Array(aligned, offset, cumLen);
    offset += cumLen * 8;

    const offLen = this.nBands + 1;
    this.runOffsets = new Uint32Array(aligned, offset, offLen);
    offset += offLen * 4;

    this.runs = new Uint16Array(aligned, offset, this.totalRuns);

    this.tierTotals = {
      1: this.cumCounts[this.nBands * 3 + 0],
      2: this.cumCounts[this.nBands * 3 + 1],
      3: this.cumCounts[this.nBands * 3 + 2],
    };
  }

  getTierAtRowCol(row, col) {
    const band = row >>> 10;
    const targetTile = col >>> 10;
    const start = this.runOffsets[band];
    const end = this.runOffsets[band + 1];

    let tilePos = 0;
    for (let i = start; i < end; i++) {
      const word = this.runs[i];
      const len = word & 0x3fff;
      if (targetTile < tilePos + len) {
        return CODE_TO_TIER_V3[word >>> 14];
      }
      tilePos += len;
    }
    throw new RangeError(`Tile ${targetTile} out of range for band ${band}`);
  }

  getTierAtLatLon(lat, lon) {
    const { row, col } = latLonToRowCol(lat, lon);
    return this.getTierAtRowCol(row, col);
  }

  _bandIntervalsForCode(band, targetCode) {
    const start = this.runOffsets[band];
    const end = this.runOffsets[band + 1];
    const intervals = [];
    let tilePos = 0;
    for (let i = start; i < end; i++) {
      const word = this.runs[i];
      const code = word >>> 14;
      const len = word & 0x3fff;
      if (code === targetCode) {
        intervals.push(tilePos << 10, (tilePos + len) << 10);
      }
      tilePos += len;
    }
    return intervals;
  }

  /**
   * Exact O(runs) forward mapping: BigInt gridId -> { tier: 1|2|3, tierLocalIdx: BigInt }.
   */
  gridIdToTier(gridId) {
    const { row, col } = gridIdToRowCol(gridId);
    const band = row >>> 10;
    const tier = this.getTierAtRowCol(row, col);
    const targetCode = TIER_TO_CODE_V3[tier];
    const intervals = this._bandIntervalsForCode(band, targetCode);

    const cols = nLon(row);
    let perRowCount = 0;
    let beforeColCount = 0;
    for (let j = 0; j < intervals.length; j += 2) {
      const s = intervals[j];
      const e = intervals[j + 1];
      if (s < cols) {
        perRowCount += (e < cols ? e : cols) - s;
      }
      if (s < col) {
        beforeColCount += (e < col ? e : col) - s;
      }
    }

    const r0 = band << 10;
    const inBand = BigInt(row - r0) * BigInt(perRowCount) + BigInt(beforeColCount);
    const base = this.cumCounts[band * 3 + (tier - 1)];
    return { tier, tierLocalIdx: base + inBand };
  }

  /**
   * Exact O(log bands + runs) reverse mapping: (tier: 1|2|3, tierLocalIdx: BigInt) -> BigInt gridId.
   */
  tierToGridId(tier, tierLocalIdx) {
    if (tier !== 1 && tier !== 2 && tier !== 3) {
      throw new RangeError(`Invalid tier: ${tier} (expected 1=Populated, 2=Rural Habited, or 3=Wilderness/Ocean)`);
    }
    const idx = typeof tierLocalIdx === 'bigint' ? tierLocalIdx : BigInt(tierLocalIdx);
    const total = this.tierTotals[tier];
    if (idx < 0n || idx >= total) {
      throw new RangeError(`tierLocalIdx ${idx} out of range for Tier ${tier} (total=${total})`);
    }

    const slot = tier - 1;
    let lo = 0;
    let hi = this.nBands - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >>> 1;
      if (this.cumCounts[mid * 3 + slot] <= idx) {
        lo = mid;
      } else {
        hi = mid - 1;
      }
    }

    const band = lo;
    const r0 = band << 10;
    const cols = nLon(r0);
    const targetCode = TIER_TO_CODE_V3[tier];
    const intervals = this._bandIntervalsForCode(band, targetCode);

    let perRowCount = 0;
    for (let j = 0; j < intervals.length; j += 2) {
      const s = intervals[j];
      if (s >= cols) break;
      const e = intervals[j + 1];
      perRowCount += (e < cols ? e : cols) - s;
    }

    const inBand = Number(idx - this.cumCounts[band * 3 + slot]);
    const rowOffsetInBand = Math.floor(inBand / perRowCount);
    let remCol = inBand - rowOffsetInBand * perRowCount;
    const row = r0 + rowOffsetInBand;

    if (row >= N_LAT) {
      throw new Error(`Decoded row ${row} out of bounds for tier=${tier}, idx=${idx}`);
    }

    for (let j = 0; j < intervals.length; j += 2) {
      const s = intervals[j];
      if (s >= cols) break;
      const e = intervals[j + 1];
      const len = (e < cols ? e : cols) - s;
      if (remCol < len) {
        return rowColToGridId(row, s + remCol);
      }
      remCol -= len;
    }

    throw new Error(`Unreachable tierToGridId failure for tier=${tier}, idx=${idx}`);
  }
}
