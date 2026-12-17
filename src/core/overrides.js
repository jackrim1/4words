/**
 * Section 5.2: Zero-Displacement Genesis Override Table
 * Binary-searchable (grid_id, phrase_id) uint48 pairs (12 bytes/entry) supporting:
 *   - Case A (Surplus Pool Pin): G -> P_surplus, retiring G's original algorithmic phrase P_orig
 *   - Case B (Ocean Swap): symmetric 2-way swap G <-> G_sea so no bystander is displaced
 */

const UINT48_MAX = (1n << 48n) - 1n;

function writeUint48LE(view, offset, val) {
  if (val < 0n || val > UINT48_MAX) throw new RangeError(`uint48 out of range: ${val}`);
  const lo = Number(val & 0xffffffffn);
  const hi = Number((val >> 32n) & 0xffffn);
  view.setUint32(offset, lo, true);
  view.setUint16(offset + 4, hi, true);
}

function readUint48LE(view, offset) {
  const lo = BigInt(view.getUint32(offset, true));
  const hi = BigInt(view.getUint16(offset + 4, true));
  return lo | (hi << 32n);
}

function binarySearchByKey(arr, targetKey) {
  let lo = 0;
  let hi = arr.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >>> 1;
    const k = arr[mid].key;
    if (k === targetKey) return arr[mid].val;
    if (k < targetKey) lo = mid + 1;
    else hi = mid - 1;
  }
  return null;
}

export class GenesisOverrideTable {
  /**
   * @param {Array<{gridId: bigint, phraseId: bigint}>} entries
   * @param {Iterable<bigint>} retiredPhraseIds
   */
  constructor(entries = [], retiredPhraseIds = []) {
    // Sorted by gridId for O(log K) forward lookup
    this.byGridId = entries
      .map((e) => ({ key: BigInt(e.gridId), val: BigInt(e.phraseId) }))
      .sort((a, b) => (a.key < b.key ? -1 : a.key > b.key ? 1 : 0));

    // Sorted by phraseId for O(log K) reverse lookup
    this.byPhraseId = entries
      .map((e) => ({ key: BigInt(e.phraseId), val: BigInt(e.gridId) }))
      .sort((a, b) => (a.key < b.key ? -1 : a.key > b.key ? 1 : 0));

    // Sorted retired algorithmic phraseIds (Case A surplus pins where P_orig is unmapped)
    this.retired = [...new Set([...retiredPhraseIds].map((x) => BigInt(x)))].sort((a, b) =>
      a < b ? -1 : a > b ? 1 : 0
    );

    // Validate uniqueness
    for (let i = 1; i < this.byGridId.length; i++) {
      if (this.byGridId[i].key === this.byGridId[i - 1].key) {
        throw new Error(`Duplicate override gridId: ${this.byGridId[i].key}`);
      }
    }
    for (let i = 1; i < this.byPhraseId.length; i++) {
      if (this.byPhraseId[i].key === this.byPhraseId[i - 1].key) {
        throw new Error(`Duplicate override phraseId: ${this.byPhraseId[i].key}`);
      }
    }
  }

  get size() {
    return this.byGridId.length;
  }

  /** Forward lookup: gridId -> overridden phraseId | null */
  lookupByGridId(gridId) {
    if (this.byGridId.length === 0) return null;
    return binarySearchByKey(this.byGridId, BigInt(gridId));
  }

  /** Reverse lookup: phraseId -> overridden gridId | null */
  lookupByPhraseId(phraseId) {
    if (this.byPhraseId.length === 0) return null;
    return binarySearchByKey(this.byPhraseId, BigInt(phraseId));
  }

  /** Check whether an algorithmic phraseId was retired by a Case A Surplus Pool pin */
  isRetired(phraseId) {
    if (this.retired.length === 0) return false;
    const target = BigInt(phraseId);
    let lo = 0;
    let hi = this.retired.length - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >>> 1;
      const v = this.retired[mid];
      if (v === target) return true;
      if (v < target) lo = mid + 1;
      else hi = mid - 1;
    }
    return false;
  }

  /**
   * Build an override table from high-level Case A (Surplus Pin) and Case B (Ocean Swap) records.
   * Each pin: { type: 'surplus', gridId, phraseId, origPhraseId }
   * Each swap: { type: 'swap', gridIdA, origPhraseIdA, gridIdB, origPhraseIdB }
   */
  static fromOperations(ops) {
    const entries = [];
    const retired = [];
    for (const op of ops) {
      if (op.type === 'surplus') {
        entries.push({ gridId: op.gridId, phraseId: op.phraseId });
        if (op.origPhraseId !== undefined) retired.push(op.origPhraseId);
      } else if (op.type === 'swap') {
        entries.push({ gridId: op.gridIdA, phraseId: op.origPhraseIdB });
        entries.push({ gridId: op.gridIdB, phraseId: op.origPhraseIdA });
      } else {
        throw new Error(`Unknown override operation type: ${op.type}`);
      }
    }
    return new GenesisOverrideTable(entries, retired);
  }

  /**
   * Compact binary format:
   *   magic "FWOV" (4B) + version uint32 (4B) + nEntries uint32 (4B) + nRetired uint32 (4B)
   *   + nEntries * (uint48 gridId + uint48 phraseId = 12 bytes)
   *   + nRetired * (uint48 retiredPhraseId = 6 bytes)
   */
  toBytes() {
    const headerBytes = 16;
    const totalBytes = headerBytes + this.byGridId.length * 12 + this.retired.length * 6;
    const buf = new ArrayBuffer(totalBytes);
    const dv = new DataView(buf);
    dv.setUint32(0, 0x564f5746, true); // "FWOV"
    dv.setUint32(4, 1, true);
    dv.setUint32(8, this.byGridId.length, true);
    dv.setUint32(12, this.retired.length, true);

    let off = headerBytes;
    for (const e of this.byGridId) {
      writeUint48LE(dv, off, e.key);
      writeUint48LE(dv, off + 6, e.val);
      off += 12;
    }
    for (const r of this.retired) {
      writeUint48LE(dv, off, r);
      off += 6;
    }
    return new Uint8Array(buf);
  }

  static fromBytes(buffer) {
    const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const magic = dv.getUint32(0, true);
    if (magic !== 0x564f5746) throw new Error(`Invalid override magic: 0x${magic.toString(16)}`);
    const nEntries = dv.getUint32(8, true);
    const nRetired = dv.getUint32(12, true);

    const entries = [];
    let off = 16;
    for (let i = 0; i < nEntries; i++) {
      const gridId = readUint48LE(dv, off);
      const phraseId = readUint48LE(dv, off + 6);
      entries.push({ gridId, phraseId });
      off += 12;
    }
    const retired = [];
    for (let i = 0; i < nRetired; i++) {
      retired.push(readUint48LE(dv, off));
      off += 6;
    }
    return new GenesisOverrideTable(entries, retired);
  }
}
