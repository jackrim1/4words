/**
 * Stage 4: Exact 3-Tier, 4-Template (Strictly POS-Disjoint) 3-Bit Neural + Mental Imagery DP Packer
 *
 * Loads precomputed `FWPK` v1 nibble-packed 3-bit pair-score tables (`data/generated/neural_tables.bin`)
 * and implements an exact, gap-free, zero-repetition (N1 != N2), O(log N) deterministic bijection
 * across ALL 38.88 trillion phrases spanning 4 strictly POS-disjoint English templates:
 *
 *   Template 1 (SVO-Adj)     : N1 + V_tr + Adj + N2          (e.g. fox.found.warm.cabin)
 *   Template 2 (SVO-Adv)     : N1 + Adv(-ly) + V_tr + N2     (e.g. otter.neatly.built.raft)
 *   Template 3 (Royal-Intr)  : Adj1 + Adj2 + N + V_intr      (e.g. warm.amber.candle.glowed)
 *   Template 4 (Spatial-Prep): Adj + N1 + Prep + N2          (e.g. copper.teapot.under.bridge)
 *
 * Tiers (3-Tier C1 Geography):
 *   Tier 1: Populated & Visited Earth (<= 30 km + Urban) -> Top 3-Bit Neural + Imagery DP (N < 3,800)
 *   Tier 2: Rural & Outer Habited     (30..75 km)        -> Guardrailed 4-Template Concrete Space (N < 4,800)
 *   Tier 3: Wilderness & Oceans                          -> Exact disjoint complement across all 4 templates
 *
 * Pure ES module (ZERO external dependencies; runs identically in Node.js 22+ and modern browsers).
 */

const MAGIC = 0x4b505746; // "FWPK" little-endian

function unpackNibbles(bytes, byteOffset, count) {
  const out = new Uint8Array(count);
  let bi = byteOffset;
  let i = 0;
  while (i + 1 < count) {
    const b = bytes[bi++];
    out[i++] = b & 0x0f;
    out[i++] = b >>> 4;
  }
  if (i < count) {
    out[i] = bytes[bi] & 0x0f;
  }
  const consumedBytes = (count + 1) >>> 1;
  return { arr: out, nextOffset: byteOffset + consumedBytes };
}

function bsearchUint16(arr, target) {
  let lo = 0;
  let hi = arr.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >>> 1;
    const v = arr[mid];
    if (v === target) return mid;
    if (v < target) lo = mid + 1;
    else hi = mid - 1;
  }
  return -1;
}

function bsearchBigIntPrefix(cumArr, off) {
  // cumArr has length M + 1, non-decreasing, cumArr[0] = 0n, off < cumArr[M]
  // Return largest i in [0..M-1] with cumArr[i] <= off
  let lo = 0;
  let hi = cumArr.length - 2;
  while (lo < hi) {
    const mid = (lo + hi + 1) >>> 1;
    if (cumArr[mid] <= off) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

function selectWithSkip(arr, k, skipPos) {
  return skipPos >= 0 && k >= skipPos ? arr[k + 1] : arr[k];
}

function rankWithSkip(arr, val, skipPos) {
  const pos = bsearchUint16(arr, val);
  if (pos < 0) throw new Error(`Value ${val} not found in sorted bucket`);
  return skipPos >= 0 && pos > skipPos ? pos - 1 : pos;
}

/**
 * Build exact 4D rectangular box with optional N1 != N2 exclusion (for Tier 3 Outer complement).
 * Tuple order inside box: (d0 in [a0,a1), d1 in [b0,b1), n1 in [n10,n11), n2 in [n20,n21)).
 */
function makeOuterBox(name, template, d00, d01, d10, d11, n10, n11, n20, n21, enforceDistinctN) {
  const d0Cnt = BigInt(d01 - d00);
  const d1Cnt = BigInt(d11 - d10);
  const n1Cnt = BigInt(n11 - n10);
  const n2Cnt = BigInt(n21 - n20);

  let hasOv = false;
  let ov0 = 0;
  let ov1 = 0;
  let prePairs = n1Cnt * n2Cnt;
  let ovPairs = 0n;
  let postPairs = 0n;

  if (enforceDistinctN) {
    ov0 = Math.max(n10, n20);
    ov1 = Math.min(n11, n21);
    hasOv = ov1 > ov0;
    const preCnt = hasOv ? BigInt(ov0 - n10) : n1Cnt;
    const ovCnt = hasOv ? BigInt(ov1 - ov0) : 0n;
    const postCnt = hasOv ? BigInt(n11 - ov1) : 0n;
    prePairs = preCnt * n2Cnt;
    ovPairs = ovCnt * (n2Cnt - 1n);
    postPairs = postCnt * n2Cnt;
  }
  const nnPairs = prePairs + ovPairs + postPairs;
  const size = d0Cnt * d1Cnt * nnPairs;

  return {
    name,
    template,
    d00, d01, d10, d11, n10, n11, n20, n21,
    d0Cnt, d1Cnt, n1Cnt, n2Cnt,
    enforceDistinctN, hasOv, ov0, ov1,
    prePairs, ovPairs, nnPairs,
    size,
    start: 0n,
    end: 0n,
  };
}

function packOuterBox(box, d0, d1, n1, n2) {
  let nnIdx;
  if (!box.enforceDistinctN || !box.hasOv || n1 < box.ov0) {
    nnIdx = BigInt(n1 - box.n10) * box.n2Cnt + BigInt(n2 - box.n20);
  } else if (n1 < box.ov1) {
    const adjN2 = n2 > n1 ? n2 - 1 : n2;
    nnIdx = box.prePairs + BigInt(n1 - box.ov0) * (box.n2Cnt - 1n) + BigInt(adjN2 - box.n20);
  } else {
    nnIdx = box.prePairs + box.ovPairs + BigInt(n1 - box.ov1) * box.n2Cnt + BigInt(n2 - box.n20);
  }
  return (BigInt(d0 - box.d00) * box.d1Cnt + BigInt(d1 - box.d10)) * box.nnPairs + nnIdx;
}

function unpackOuterBox(box, localOff) {
  const nnIdx = localOff % box.nnPairs;
  const q = localOff / box.nnPairs;
  const d1 = box.d10 + Number(q % box.d1Cnt);
  const d0 = box.d00 + Number(q / box.d1Cnt);

  let n1;
  let n2;
  if (!box.enforceDistinctN || nnIdx < box.prePairs) {
    n1 = box.n10 + Number(nnIdx / box.n2Cnt);
    n2 = box.n20 + Number(nnIdx % box.n2Cnt);
  } else if (nnIdx < box.prePairs + box.ovPairs) {
    const r = nnIdx - box.prePairs;
    const n2m1 = box.n2Cnt - 1n;
    n1 = box.ov0 + Number(r / n2m1);
    const rawN2 = box.n20 + Number(r % n2m1);
    n2 = rawN2 >= n1 ? rawN2 + 1 : rawN2;
  } else {
    const r = nnIdx - box.prePairs - box.ovPairs;
    n1 = box.ov1 + Number(r / box.n2Cnt);
    n2 = box.n20 + Number(r % box.n2Cnt);
  }
  return { d0, d1, n1, n2 };
}

export class NeuralFourTemplatePacker {
  constructor(buffer) {
    const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
    const aligned = new ArrayBuffer(bytes.byteLength);
    new Uint8Array(aligned).set(bytes);
    const dv = new DataView(aligned);

    const magic = dv.getUint32(0, true);
    if (magic !== MAGIC) {
      throw new Error(`Invalid neural_tables.bin magic: 0x${magic.toString(16)}`);
    }
    this.version = dv.getUint32(4, true);
    if (this.version !== 1) {
      throw new Error(`Unsupported FWPK version: ${this.version}`);
    }

    this.nT1A = dv.getUint32(8, true);
    this.nT1B = dv.getUint32(12, true);
    this.nTotal = dv.getUint32(16, true);
    this.aR1 = dv.getUint32(20, true);
    this.aHab = dv.getUint32(24, true);
    this.aTotal = dv.getUint32(28, true);
    this.vPhys = dv.getUint32(32, true);
    this.vHab = dv.getUint32(36, true);
    this.vTotal = dv.getUint32(40, true);
    this.advCnt = dv.getUint32(44, true);
    this.viCnt = dv.getUint32(48, true);
    this.prepCnt = dv.getUint32(52, true);

    this.t1aThresh = [
      dv.getUint8(56),
      dv.getUint8(57),
      dv.getUint8(58),
      dv.getUint8(59),
    ];
    this.t1bThresh = [
      dv.getUint8(60),
      dv.getUint8(61),
      dv.getUint8(62),
      dv.getUint8(63),
    ];

    const headerTierCaps = {
      1: dv.getBigUint64(64, true),
      2: dv.getBigUint64(72, true),
      3: dv.getBigUint64(80, true),
    };
    const headerTmplT1 = [
      dv.getBigUint64(88, true),
      dv.getBigUint64(96, true),
      dv.getBigUint64(104, true),
      dv.getBigUint64(112, true),
    ];
    const headerTmplT2 = [
      dv.getBigUint64(120, true),
      dv.getBigUint64(128, true),
      dv.getBigUint64(136, true),
      dv.getBigUint64(144, true),
    ];

    // Unpack all 7 nibble-packed 3-bit pair matrices
    let off = 156;
    const u1 = unpackNibbles(bytes, off, this.nT1B * this.vHab);
    this.qNv = u1.arr; off = u1.nextOffset;
    const u2 = unpackNibbles(bytes, off, this.vHab * this.nT1B);
    this.qVn = u2.arr; off = u2.nextOffset;
    const u3 = unpackNibbles(bytes, off, this.aHab * this.nT1B);
    this.qAn = u3.arr; off = u3.nextOffset;
    const u4 = unpackNibbles(bytes, off, this.advCnt * this.vHab);
    this.qAdvV = u4.arr; off = u4.nextOffset;
    const u5 = unpackNibbles(bytes, off, this.nT1B * this.viCnt);
    this.qNvi = u5.arr; off = u5.nextOffset;
    const u6 = unpackNibbles(bytes, off, this.nT1B * this.prepCnt);
    this.qN1p = u6.arr; off = u6.nextOffset;
    const u7 = unpackNibbles(bytes, off, this.prepCnt * this.nT1B);
    this.qPn2 = u7.arr; off = u7.nextOffset;

    this._buildBuckets();
    this._buildDpIndexes();
    this._buildTier3OuterBoxes();
    this._finalizeSegments(headerTierCaps, headerTmplT1, headerTmplT2);
  }

  _buildBuckets() {
    const { nT1A, nT1B, vHab, aR1, aHab, advCnt, viCnt, prepCnt } = this;

    // Helper: build 8 sorted Uint16Array score buckets for a column/row slice
    const buildByCol = (mat, rows, cols, rStart, rEnd) => {
      const result = new Array(cols);
      const counts = new Int32Array(8);
      for (let c = 0; c < cols; c++) {
        counts.fill(0);
        for (let r = rStart; r < rEnd; r++) {
          counts[mat[r * cols + c]]++;
        }
        const buckets = new Array(8);
        for (let s = 0; s < 8; s++) buckets[s] = new Uint16Array(counts[s]);
        counts.fill(0);
        for (let r = rStart; r < rEnd; r++) {
          const s = mat[r * cols + c];
          buckets[s][counts[s]++] = r;
        }
        result[c] = buckets;
      }
      return result;
    };

    const buildByRow = (mat, rows, cols, cStart, cEnd) => {
      const result = new Array(rows);
      const counts = new Int32Array(8);
      for (let r = 0; r < rows; r++) {
        counts.fill(0);
        const base = r * cols;
        for (let c = cStart; c < cEnd; c++) {
          counts[mat[base + c]]++;
        }
        const buckets = new Array(8);
        for (let s = 0; s < 8; s++) buckets[s] = new Uint16Array(counts[s]);
        counts.fill(0);
        for (let c = cStart; c < cEnd; c++) {
          const s = mat[base + c];
          buckets[s][counts[s]++] = c;
        }
        result[r] = buckets;
      }
      return result;
    };

    // n1 buckets by verb v (split into A=[0..nT1A), B=[nT1A..nT1B), Full=[0..nT1B))
    this.n1ByVA = buildByCol(this.qNv, nT1B, vHab, 0, nT1A);
    this.n1ByVB = buildByCol(this.qNv, nT1B, vHab, nT1A, nT1B);
    this.n1ByVFull = buildByCol(this.qNv, nT1B, vHab, 0, nT1B);

    // adj buckets by noun n: Full [0..aHab), R1 [0..aR1), R2 [aR1..aHab)
    this.aByN = buildByCol(this.qAn, aHab, nT1B, 0, aHab);
    this.a1ByN = buildByCol(this.qAn, aHab, nT1B, 0, aR1);
    this.a2ByN = buildByCol(this.qAn, aHab, nT1B, aR1, aHab);

    // adv buckets by verb v
    this.advByV = buildByCol(this.qAdvV, advCnt, vHab, 0, advCnt);

    // vi buckets by noun n
    this.viByN = buildByRow(this.qNvi, nT1B, viCnt, 0, viCnt);

    // n2 buckets by prep p (split into A=[0..nT1A), B=[nT1A..nT1B), Full=[0..nT1B))
    this.n2ByPA = buildByRow(this.qPn2, prepCnt, nT1B, 0, nT1A);
    this.n2ByPB = buildByRow(this.qPn2, prepCnt, nT1B, nT1A, nT1B);
    this.n2ByPFull = buildByRow(this.qPn2, prepCnt, nT1B, 0, nT1B);

    // Precompute flat typed suffix/prefix count tables for O(1) cell counts (~8x faster init & pack/unpack!)
    this.aSuf = new Int32Array(nT1B * 9);
    this.aPre = new Int32Array(nT1B * 9);
    this.aCnt0 = new Int32Array(nT1B);
    for (let n = 0; n < nT1B; n++) {
      const b = this.aByN[n];
      this.aCnt0[n] = b[0].length;
      const base = n * 9;
      let suf = 0;
      for (let s = 7; s >= 1; s--) {
        suf += b[s].length;
        this.aSuf[base + s] = suf;
      }
      this.aSuf[base + 0] = suf;
      let pre = 0;
      for (let s = 1; s <= 7; s++) {
        pre += b[s].length;
        this.aPre[base + s] = pre;
      }
      this.aPre[base + 8] = pre;
    }

    this.n1ALen = new Int32Array(vHab * 8);
    this.n1BPos = new Int32Array(vHab);
    this.n1FPos = new Int32Array(vHab);
    this.n1FLen0 = new Int32Array(vHab);
    for (let v = 0; v < vHab; v++) {
      const ba = this.n1ByVA[v];
      const bb = this.n1ByVB[v];
      const bf = this.n1ByVFull[v];
      const base = v * 8;
      let bPos = 0, fPos = 0;
      for (let s = 1; s <= 7; s++) {
        this.n1ALen[base + s] = ba[s].length;
        bPos += bb[s].length;
        fPos += bf[s].length;
      }
      this.n1BPos[v] = bPos;
      this.n1FPos[v] = fPos;
      this.n1FLen0[v] = bf[0].length;
    }

    this.advSuf = new Int32Array(vHab * 9);
    this.advPre = new Int32Array(vHab * 9);
    this.advCnt0 = new Int32Array(vHab);
    for (let v = 0; v < vHab; v++) {
      const b = this.advByV[v];
      this.advCnt0[v] = b[0].length;
      const base = v * 9;
      let suf = 0;
      for (let s = 7; s >= 1; s--) {
        suf += b[s].length;
        this.advSuf[base + s] = suf;
      }
      this.advSuf[base + 0] = suf;
      let pre = 0;
      for (let s = 1; s <= 7; s++) {
        pre += b[s].length;
        this.advPre[base + s] = pre;
      }
      this.advPre[base + 8] = pre;
    }

    this.n2ASuf = new Int32Array(prepCnt * 9);
    this.n2APre = new Int32Array(prepCnt * 9);
    this.n2BPos = new Int32Array(prepCnt);
    this.n2FPos = new Int32Array(prepCnt);
    this.n2FCnt0 = new Int32Array(prepCnt);
    for (let p = 0; p < prepCnt; p++) {
      const ba = this.n2ByPA[p];
      const bb = this.n2ByPB[p];
      const bf = this.n2ByPFull[p];
      const base = p * 9;
      let suf = 0, pre = 0, bPos = 0, fPos = 0;
      for (let s = 7; s >= 1; s--) {
        suf += ba[s].length;
        this.n2ASuf[base + s] = suf;
      }
      this.n2ASuf[base + 0] = suf;
      for (let s = 1; s <= 7; s++) {
        pre += ba[s].length;
        this.n2APre[base + s] = pre;
        bPos += bb[s].length;
        fPos += bf[s].length;
      }
      this.n2APre[base + 8] = pre;
      this.n2BPos[p] = bPos;
      this.n2FPos[p] = fPos;
      this.n2FCnt0[p] = bf[0].length;
    }
  }

  // ---- Per-(v, n2) exact cell count helpers for Template 1 ----
  _t1CellCountT1(v, n2) {
    const s2 = this.qVn[v * this.nT1B + n2];
    if (s2 === 0) return 0;
    const thS2 = this.t1aThresh[0] - s2;
    const n1Base = v * 8;
    const aBase = n2 * 9;
    const selfS1 = this.qNv[n2 * this.vHab + v];
    const n1ALen = this.n1ALen;
    const aSuf = this.aSuf;
    let tot = 0;
    for (let s1 = 1; s1 <= 7; s1++) {
      const n1Cnt = n1ALen[n1Base + s1] - (selfS1 === s1 ? 1 : 0);
      if (n1Cnt === 0) continue;
      const minS3 = thS2 - s1;
      if (minS3 <= 7) tot += n1Cnt * aSuf[aBase + (minS3 <= 1 ? 1 : minS3)];
    }
    return tot;
  }

  _t1CellCountT2(v, n2) {
    const s2 = this.qVn[v * this.nT1B + n2];
    if (s2 === 0) return 0;
    const aBase = n2 * 9;
    const aPosTotal = this.aPre[aBase + 7];
    if (aPosTotal === 0) return 0;

    if (n2 < this.nT1A) {
      const thM1S2 = this.t1aThresh[0] - 1 - s2;
      const n1Base = v * 8;
      const selfS1 = this.qNv[n2 * this.vHab + v];
      const n1ALen = this.n1ALen;
      const aPre = this.aPre;
      let tot = this.n1BPos[v] * aPosTotal;
      for (let s1 = 1; s1 <= 7; s1++) {
        const maxS3 = thM1S2 - s1;
        if (maxS3 < 1) break;
        const n1Cnt = n1ALen[n1Base + s1] - (selfS1 === s1 ? 1 : 0);
        if (n1Cnt !== 0) tot += n1Cnt * aPre[aBase + (maxS3 >= 7 ? 7 : maxS3)];
      }
      return tot;
    } else {
      const selfS1 = this.qNv[n2 * this.vHab + v];
      const n1Pos = this.n1FPos[v] - (selfS1 > 0 ? 1 : 0);
      return n1Pos * aPosTotal;
    }
  }

  _t1CellCountT3Core(v, n2) {
    const s2 = this.qVn[v * this.nT1B + n2];
    if (s2 === 0) return (this.nT1B - 1) * this.aHab;
    const selfS1 = this.qNv[n2 * this.vHab + v];
    const zeroN1 = this.n1FLen0[v] - (selfS1 === 0 ? 1 : 0);
    const posN1 = this.n1FPos[v] - (selfS1 > 0 ? 1 : 0);
    return zeroN1 * this.aHab + posN1 * this.aCnt0[n2];
  }

  // ---- Per-(v, n2) exact cell count helpers for Template 2 ----
  _t2CellCountT1(v, n2) {
    const s2 = this.qVn[v * this.nT1B + n2];
    if (s2 === 0) return 0;
    const thS2 = this.t1aThresh[1] - s2;
    const n1Base = v * 8;
    const advBase = v * 9;
    const selfS1 = this.qNv[n2 * this.vHab + v];
    const n1ALen = this.n1ALen;
    const advSuf = this.advSuf;
    let tot = 0;
    for (let s1 = 1; s1 <= 7; s1++) {
      const n1Cnt = n1ALen[n1Base + s1] - (selfS1 === s1 ? 1 : 0);
      if (n1Cnt === 0) continue;
      const minS3 = thS2 - s1;
      if (minS3 <= 7) tot += n1Cnt * advSuf[advBase + (minS3 <= 1 ? 1 : minS3)];
    }
    return tot;
  }

  _t2CellCountT2(v, n2) {
    const s2 = this.qVn[v * this.nT1B + n2];
    if (s2 === 0) return 0;
    const advBase = v * 9;
    const advPosTotal = this.advPre[advBase + 7];
    if (advPosTotal === 0) return 0;

    if (n2 < this.nT1A) {
      const thM1S2 = this.t1aThresh[1] - 1 - s2;
      const n1Base = v * 8;
      const selfS1 = this.qNv[n2 * this.vHab + v];
      const n1ALen = this.n1ALen;
      const advPre = this.advPre;
      let tot = this.n1BPos[v] * advPosTotal;
      for (let s1 = 1; s1 <= 7; s1++) {
        const maxS3 = thM1S2 - s1;
        if (maxS3 < 1) break;
        const n1Cnt = n1ALen[n1Base + s1] - (selfS1 === s1 ? 1 : 0);
        if (n1Cnt !== 0) tot += n1Cnt * advPre[advBase + (maxS3 >= 7 ? 7 : maxS3)];
      }
      return tot;
    } else {
      const selfS1 = this.qNv[n2 * this.vHab + v];
      const n1Pos = this.n1FPos[v] - (selfS1 > 0 ? 1 : 0);
      return n1Pos * advPosTotal;
    }
  }

  _t2CellCountT3Core(v, n2) {
    const s2 = this.qVn[v * this.nT1B + n2];
    if (s2 === 0) return (this.nT1B - 1) * this.advCnt;
    const selfS1 = this.qNv[n2 * this.vHab + v];
    const zeroN1 = this.n1FLen0[v] - (selfS1 === 0 ? 1 : 0);
    const posN1 = this.n1FPos[v] - (selfS1 > 0 ? 1 : 0);
    return zeroN1 * this.advCnt + posN1 * this.advCnt0[v];
  }

  // ---- Per-n exact count helpers for Template 3 (Royal Order Adj1 + Adj2 + N + V_intr) ----
  _t3CellCountT1(n) {
    const th = this.t1aThresh[2];
    const b1 = this.a1ByN[n];
    const b2 = this.a2ByN[n];
    const b3 = this.viByN[n];
    let tot = 0;
    for (let s1 = 1; s1 <= 7; s1++) {
      const c1 = b1[s1].length;
      if (c1 === 0) continue;
      for (let s2 = 1; s2 <= 7; s2++) {
        const c2 = b2[s2].length;
        if (c2 === 0) continue;
        const minS3 = Math.max(1, th - s1 - s2);
        let c3 = 0;
        for (let s3 = minS3; s3 <= 7; s3++) c3 += b3[s3].length;
        tot += c1 * c2 * c3;
      }
    }
    return tot;
  }

  _t3CellCountT2(n) {
    const b1 = this.a1ByN[n];
    const b2 = this.a2ByN[n];
    const b3 = this.viByN[n];
    if (n < this.nT1A) {
      const th = this.t1aThresh[2];
      let tot = 0;
      for (let s1 = 1; s1 <= 7; s1++) {
        const c1 = b1[s1].length;
        if (c1 === 0) continue;
        for (let s2 = 1; s2 <= 7; s2++) {
          const c2 = b2[s2].length;
          if (c2 === 0) continue;
          const maxS3 = Math.min(7, th - 1 - s1 - s2);
          let c3 = 0;
          for (let s3 = 1; s3 <= maxS3; s3++) c3 += b3[s3].length;
          tot += c1 * c2 * c3;
        }
      }
      return tot;
    } else {
      let c1 = 0, c2 = 0, c3 = 0;
      for (let s = 1; s <= 7; s++) {
        c1 += b1[s].length;
        c2 += b2[s].length;
        c3 += b3[s].length;
      }
      return c1 * c2 * c3;
    }
  }

  _t3CellCountT3Core(n) {
    const b1 = this.a1ByN[n];
    const b2 = this.a2ByN[n];
    const b3 = this.viByN[n];
    const total = this.aR1 * (this.aHab - this.aR1) * this.viCnt;
    let c1 = 0, c2 = 0, c3 = 0;
    for (let s = 1; s <= 7; s++) {
      c1 += b1[s].length;
      c2 += b2[s].length;
      c3 += b3[s].length;
    }
    return total - c1 * c2 * c3;
  }

  // ---- Per-(p, n1) exact count helpers for Template 4 (Adj + N1 + Prep + N2) ----
  _t4CellCountT1(p, n1) {
    const s2 = this.qN1p[n1 * this.prepCnt + p];
    if (s2 === 0) return 0;
    const thS2 = this.t1aThresh[3] - s2;
    const aB = this.aByN[n1];
    const pBase = p * 9;
    const n2ASuf = this.n2ASuf;
    const selfS3 = this.qPn2[p * this.nT1B + n1];
    let tot = 0;
    for (let s1 = 1; s1 <= 7; s1++) {
      const aCnt = aB[s1].length;
      if (aCnt === 0) continue;
      const minS3 = thS2 - s1;
      if (minS3 <= 7) {
        const effMin = minS3 <= 1 ? 1 : minS3;
        const n2Cnt = n2ASuf[pBase + effMin] - (selfS3 >= effMin ? 1 : 0);
        tot += aCnt * n2Cnt;
      }
    }
    return tot;
  }

  _t4CellCountT2(p, n1) {
    const s2 = this.qN1p[n1 * this.prepCnt + p];
    if (s2 === 0) return 0;
    const aPosTotal = this.aPre[n1 * 9 + 7];
    if (aPosTotal === 0) return 0;
    const selfS3 = this.qPn2[p * this.nT1B + n1];

    if (n1 < this.nT1A) {
      const thM1S2 = this.t1aThresh[3] - 1 - s2;
      const aB = this.aByN[n1];
      const pBase = p * 9;
      const n2APre = this.n2APre;
      let tot = aPosTotal * this.n2BPos[p];
      for (let s1 = 1; s1 <= 7; s1++) {
        const maxS3 = thM1S2 - s1;
        if (maxS3 < 1) break;
        const aCnt = aB[s1].length;
        if (aCnt === 0) continue;
        const effMax = maxS3 >= 7 ? 7 : maxS3;
        const n2Cnt = n2APre[pBase + effMax] - (selfS3 >= 1 && selfS3 <= effMax ? 1 : 0);
        tot += aCnt * n2Cnt;
      }
      return tot;
    } else {
      const n2Pos = this.n2FPos[p] - (selfS3 > 0 ? 1 : 0);
      return aPosTotal * n2Pos;
    }
  }

  _t4CellCountT3Core(p, n1) {
    const s2 = this.qN1p[n1 * this.prepCnt + p];
    if (s2 === 0) return this.aHab * (this.nT1B - 1);
    const aZero = this.aCnt0[n1];
    const aPos = this.aPre[n1 * 9 + 7];
    const selfS3 = this.qPn2[p * this.nT1B + n1];
    const n2Zero = this.n2FCnt0[p] - (selfS3 === 0 ? 1 : 0);
    return aZero * (this.nT1B - 1) + aPos * n2Zero;
  }

  _buildDpIndexes() {
    const { vHab, nT1A, nT1B, prepCnt } = this;

    // Template 1 cumulative per-verb sums
    this.t1CumV_T1 = new BigUint64Array(vHab + 1);
    this.t1CumV_T2 = new BigUint64Array(vHab + 1);
    this.t1CumV_T3C = new BigUint64Array(vHab + 1);
    for (let v = 0; v < vHab; v++) {
      let c1 = 0n, c2 = 0n, c3 = 0n;
      for (let n2 = 0; n2 < nT1A; n2++) c1 += BigInt(this._t1CellCountT1(v, n2));
      for (let n2 = 0; n2 < nT1B; n2++) {
        c2 += BigInt(this._t1CellCountT2(v, n2));
        c3 += BigInt(this._t1CellCountT3Core(v, n2));
      }
      this.t1CumV_T1[v + 1] = this.t1CumV_T1[v] + c1;
      this.t1CumV_T2[v + 1] = this.t1CumV_T2[v] + c2;
      this.t1CumV_T3C[v + 1] = this.t1CumV_T3C[v] + c3;
    }

    // Template 2 cumulative per-verb sums
    this.t2CumV_T1 = new BigUint64Array(vHab + 1);
    this.t2CumV_T2 = new BigUint64Array(vHab + 1);
    this.t2CumV_T3C = new BigUint64Array(vHab + 1);
    for (let v = 0; v < vHab; v++) {
      let c1 = 0n, c2 = 0n, c3 = 0n;
      for (let n2 = 0; n2 < nT1A; n2++) c1 += BigInt(this._t2CellCountT1(v, n2));
      for (let n2 = 0; n2 < nT1B; n2++) {
        c2 += BigInt(this._t2CellCountT2(v, n2));
        c3 += BigInt(this._t2CellCountT3Core(v, n2));
      }
      this.t2CumV_T1[v + 1] = this.t2CumV_T1[v] + c1;
      this.t2CumV_T2[v + 1] = this.t2CumV_T2[v] + c2;
      this.t2CumV_T3C[v + 1] = this.t2CumV_T3C[v] + c3;
    }

    // Template 3 cumulative per-noun sums
    this.t3CumN_T1 = new BigUint64Array(nT1A + 1);
    this.t3CumN_T2 = new BigUint64Array(nT1B + 1);
    this.t3CumN_T3C = new BigUint64Array(nT1B + 1);
    for (let n = 0; n < nT1A; n++) {
      this.t3CumN_T1[n + 1] = this.t3CumN_T1[n] + BigInt(this._t3CellCountT1(n));
    }
    for (let n = 0; n < nT1B; n++) {
      this.t3CumN_T2[n + 1] = this.t3CumN_T2[n] + BigInt(this._t3CellCountT2(n));
      this.t3CumN_T3C[n + 1] = this.t3CumN_T3C[n] + BigInt(this._t3CellCountT3Core(n));
    }

    // Template 4 cumulative per-prep sums
    this.t4CumP_T1 = new BigUint64Array(prepCnt + 1);
    this.t4CumP_T2 = new BigUint64Array(prepCnt + 1);
    this.t4CumP_T3C = new BigUint64Array(prepCnt + 1);
    for (let p = 0; p < prepCnt; p++) {
      let c1 = 0n, c2 = 0n, c3 = 0n;
      for (let n1 = 0; n1 < nT1A; n1++) c1 += BigInt(this._t4CellCountT1(p, n1));
      for (let n1 = 0; n1 < nT1B; n1++) {
        c2 += BigInt(this._t4CellCountT2(p, n1));
        c3 += BigInt(this._t4CellCountT3Core(p, n1));
      }
      this.t4CumP_T1[p + 1] = this.t4CumP_T1[p] + c1;
      this.t4CumP_T2[p + 1] = this.t4CumP_T2[p] + c2;
      this.t4CumP_T3C[p + 1] = this.t4CumP_T3C[p] + c3;
    }
  }

  _buildTier3OuterBoxes() {
    const { nT1B, nTotal, aR1, aHab, aTotal, vHab, vTotal, advCnt, viCnt, prepCnt } = this;
    this.outerBoxes = [
      // Template 1 outer complement (d0=a, d1=v, n1, n2, distinct N)
      makeOuterBox('T1_O1_tailA', 1, aHab, aTotal, 0, vTotal, 0, nTotal, 0, nTotal, true),
      makeOuterBox('T1_O2_tailV', 1, 0, aHab, vHab, vTotal, 0, nTotal, 0, nTotal, true),
      makeOuterBox('T1_O3_deepN1', 1, 0, aHab, 0, vHab, nT1B, nTotal, 0, nTotal, true),
      makeOuterBox('T1_O4_deepN2', 1, 0, aHab, 0, vHab, 0, nT1B, nT1B, nTotal, true),
      // Template 2 outer complement (d0=adv, d1=v, n1, n2, distinct N)
      makeOuterBox('T2_O1_tailV', 2, 0, advCnt, vHab, vTotal, 0, nTotal, 0, nTotal, true),
      makeOuterBox('T2_O2_deepN1', 2, 0, advCnt, 0, vHab, nT1B, nTotal, 0, nTotal, true),
      makeOuterBox('T2_O3_deepN2', 2, 0, advCnt, 0, vHab, 0, nT1B, nT1B, nTotal, true),
      // Template 3 outer complement (d0=a1, d1=a2, n1=n, n2=vi, distinctN=false)
      makeOuterBox('T3_O1_tailA2', 3, 0, aR1, aHab, aTotal, 0, nTotal, 0, viCnt, false),
      makeOuterBox('T3_O2_deepN', 3, 0, aR1, aR1, aHab, nT1B, nTotal, 0, viCnt, false),
      // Template 4 outer complement (d0=a, d1=p, n1, n2, distinct N)
      makeOuterBox('T4_O1_tailA', 4, aHab, aTotal, 0, prepCnt, 0, nTotal, 0, nTotal, true),
      makeOuterBox('T4_O2_deepN1', 4, 0, aHab, 0, prepCnt, nT1B, nTotal, 0, nTotal, true),
      makeOuterBox('T4_O3_deepN2', 4, 0, aHab, 0, prepCnt, 0, nT1B, nT1B, nTotal, true),
    ];
  }

  _finalizeSegments(headerTierCaps, headerTmplT1, headerTmplT2) {
    const t1Sizes = [
      this.t1CumV_T1[this.vHab],
      this.t2CumV_T1[this.vHab],
      this.t3CumN_T1[this.nT1A],
      this.t4CumP_T1[this.prepCnt],
    ];
    const t2Sizes = [
      this.t1CumV_T2[this.vHab],
      this.t2CumV_T2[this.vHab],
      this.t3CumN_T2[this.nT1B],
      this.t4CumP_T2[this.prepCnt],
    ];

    // Strict bit-for-bit verification against Python FWPK header!
    for (let i = 0; i < 4; i++) {
      if (t1Sizes[i] !== headerTmplT1[i]) {
        throw new Error(`Tier 1 T${i + 1} cap mismatch: JS=${t1Sizes[i]} vs FWPK=${headerTmplT1[i]}`);
      }
      if (t2Sizes[i] !== headerTmplT2[i]) {
        throw new Error(`Tier 2 T${i + 1} cap mismatch: JS=${t2Sizes[i]} vs FWPK=${headerTmplT2[i]}`);
      }
    }

    // Tier 1 segments: [T1, T2, T3, T4]
    this.t1Segs = [];
    let c = 0n;
    for (let i = 0; i < 4; i++) {
      this.t1Segs.push({ template: i + 1, start: c, end: c + t1Sizes[i], size: t1Sizes[i] });
      c += t1Sizes[i];
    }
    this.tier1Size = c;

    // Tier 2 segments: [T1, T2, T3, T4]
    this.t2Segs = [];
    c = 0n;
    for (let i = 0; i < 4; i++) {
      this.t2Segs.push({ template: i + 1, start: c, end: c + t2Sizes[i], size: t2Sizes[i] });
      c += t2Sizes[i];
    }
    this.tier2Size = c;

    // Tier 3 segments: [T1_Core, T2_Core, T3_Core, T4_Core, ...12 OuterBoxes]
    this.t3CoreSegs = [];
    const t3CoreSizes = [
      this.t1CumV_T3C[this.vHab],
      this.t2CumV_T3C[this.vHab],
      this.t3CumN_T3C[this.nT1B],
      this.t4CumP_T3C[this.prepCnt],
    ];
    c = 0n;
    for (let i = 0; i < 4; i++) {
      this.t3CoreSegs.push({ template: i + 1, start: c, end: c + t3CoreSizes[i], size: t3CoreSizes[i] });
      c += t3CoreSizes[i];
    }
    for (const box of this.outerBoxes) {
      box.start = c;
      c += box.size;
      box.end = c;
    }
    this.tier3Size = c;

    if (this.tier1Size !== headerTierCaps[1] || this.tier2Size !== headerTierCaps[2] || this.tier3Size !== headerTierCaps[3]) {
      throw new Error(
        `Tier capacity mismatch JS=[${this.tier1Size},${this.tier2Size},${this.tier3Size}] vs FWPK=[${headerTierCaps[1]},${headerTierCaps[2]},${headerTierCaps[3]}]`
      );
    }

    this.tierCapacities = { 1: this.tier1Size, 2: this.tier2Size, 3: this.tier3Size };
    this.tierBases = { 1: 0n, 2: this.tier1Size, 3: this.tier1Size + this.tier2Size };
    this.totalPhrases = this.tier1Size + this.tier2Size + this.tier3Size;
  }

  tierOffsetToPhraseId(tier, offset) {
    const off = typeof offset === 'bigint' ? offset : BigInt(offset);
    const cap = this.tierCapacities[tier];
    if (cap === undefined) throw new RangeError(`Invalid tier: ${tier}`);
    if (off < 0n || off >= cap) throw new RangeError(`Tier ${tier} offset out of bounds: ${off}`);
    return this.tierBases[tier] + off;
  }

  phraseIdToTierOffset(phraseId) {
    const pid = typeof phraseId === 'bigint' ? phraseId : BigInt(phraseId);
    if (pid < 0n || pid >= this.totalPhrases) throw new RangeError(`phraseId out of bounds: ${pid}`);
    if (pid < this.tierBases[2]) return { tier: 1, offset: pid };
    if (pid < this.tierBases[3]) return { tier: 2, offset: pid - this.tierBases[2] };
    return { tier: 3, offset: pid - this.tierBases[3] };
  }

  /**
   * Classify any valid 4-template tuple -> { tier: 1|2|3, scoreSum: number }.
   */
  classifyTuple(tup) {
    const { template } = tup;
    if (template === 1) {
      const { n1, v, a, n2 } = tup;
      if (n1 === n2) throw new RangeError('n1 === n2');
      if (n1 < this.nT1B && n2 < this.nT1B && v < this.vHab && a < this.aHab) {
        const s1 = this.qNv[n1 * this.vHab + v];
        const s2 = this.qVn[v * this.nT1B + n2];
        const s3 = this.qAn[a * this.nT1B + n2];
        if (s1 > 0 && s2 > 0 && s3 > 0) {
          const sum = s1 + s2 + s3;
          if (n1 < this.nT1A && n2 < this.nT1A && sum >= this.t1aThresh[0]) {
            return { tier: 1, scoreSum: sum, s1, s2, s3 };
          }
          return { tier: 2, scoreSum: sum, s1, s2, s3 };
        }
        return { tier: 3, scoreSum: 0, s1, s2, s3, inCore: true };
      }
      return { tier: 3, scoreSum: 0, inCore: false };
    }
    if (template === 2) {
      const { n1, adv, v, n2 } = tup;
      if (n1 === n2) throw new RangeError('n1 === n2');
      if (n1 < this.nT1B && n2 < this.nT1B && v < this.vHab) {
        const s1 = this.qNv[n1 * this.vHab + v];
        const s2 = this.qVn[v * this.nT1B + n2];
        const s3 = this.qAdvV[adv * this.vHab + v];
        if (s1 > 0 && s2 > 0 && s3 > 0) {
          const sum = s1 + s2 + s3;
          if (n1 < this.nT1A && n2 < this.nT1A && sum >= this.t1aThresh[1]) {
            return { tier: 1, scoreSum: sum, s1, s2, s3 };
          }
          return { tier: 2, scoreSum: sum, s1, s2, s3 };
        }
        return { tier: 3, scoreSum: 0, s1, s2, s3, inCore: true };
      }
      return { tier: 3, scoreSum: 0, inCore: false };
    }
    if (template === 3) {
      const { a1, a2, n, vi } = tup;
      if (a1 < this.aR1 && a2 >= this.aR1 && a2 < this.aHab && n < this.nT1B) {
        const s1 = this.qAn[a1 * this.nT1B + n];
        const s2 = this.qAn[a2 * this.nT1B + n];
        const s3 = this.qNvi[n * this.viCnt + vi];
        if (s1 > 0 && s2 > 0 && s3 > 0) {
          const sum = s1 + s2 + s3;
          if (n < this.nT1A && sum >= this.t1aThresh[2]) {
            return { tier: 1, scoreSum: sum, s1, s2, s3 };
          }
          return { tier: 2, scoreSum: sum, s1, s2, s3 };
        }
        return { tier: 3, scoreSum: 0, s1, s2, s3, inCore: true };
      }
      return { tier: 3, scoreSum: 0, inCore: false };
    }
    if (template === 4) {
      const { a, n1, p, n2 } = tup;
      if (n1 === n2) throw new RangeError('n1 === n2');
      if (a < this.aHab && n1 < this.nT1B && n2 < this.nT1B) {
        const s1 = this.qAn[a * this.nT1B + n1];
        const s2 = this.qN1p[n1 * this.prepCnt + p];
        const s3 = this.qPn2[p * this.nT1B + n2];
        if (s1 > 0 && s2 > 0 && s3 > 0) {
          const sum = s1 + s2 + s3;
          if (n1 < this.nT1A && n2 < this.nT1A && sum >= this.t1aThresh[3]) {
            return { tier: 1, scoreSum: sum, s1, s2, s3 };
          }
          return { tier: 2, scoreSum: sum, s1, s2, s3 };
        }
        return { tier: 3, scoreSum: 0, s1, s2, s3, inCore: true };
      }
      return { tier: 3, scoreSum: 0, inCore: false };
    }
    throw new RangeError(`Unknown template: ${template}`);
  }

  // =========================================================================
  // UNPACK: (tier, tierOffset) -> tuple
  // =========================================================================
  unpackTierOffset(tier, tierOffset) {
    const off = typeof tierOffset === 'bigint' ? tierOffset : BigInt(tierOffset);
    const cap = this.tierCapacities[tier];
    if (cap === undefined || off < 0n || off >= cap) {
      throw new RangeError(`Offset ${off} out of range for Tier ${tier}`);
    }

    if (tier === 1) {
      for (const seg of this.t1Segs) {
        if (off < seg.end) {
          const local = off - seg.start;
          if (seg.template === 1) return this._unpackT1_T1(local);
          if (seg.template === 2) return this._unpackT2_T1(local);
          if (seg.template === 3) return this._unpackT3_T1(local);
          return this._unpackT4_T1(local);
        }
      }
    } else if (tier === 2) {
      for (const seg of this.t2Segs) {
        if (off < seg.end) {
          const local = off - seg.start;
          if (seg.template === 1) return this._unpackT1_T2(local);
          if (seg.template === 2) return this._unpackT2_T2(local);
          if (seg.template === 3) return this._unpackT3_T2(local);
          return this._unpackT4_T2(local);
        }
      }
    } else {
      for (const seg of this.t3CoreSegs) {
        if (off < seg.end) {
          const local = off - seg.start;
          if (seg.template === 1) return this._unpackT1_T3Core(local);
          if (seg.template === 2) return this._unpackT2_T3Core(local);
          if (seg.template === 3) return this._unpackT3_T3Core(local);
          return this._unpackT4_T3Core(local);
        }
      }
      for (const box of this.outerBoxes) {
        if (off < box.end) {
          const { d0, d1, n1, n2 } = unpackOuterBox(box, off - box.start);
          if (box.template === 1) return { template: 1, n1, v: d1, a: d0, n2, box: box.name };
          if (box.template === 2) return { template: 2, n1, adv: d0, v: d1, n2, box: box.name };
          if (box.template === 3) return { template: 3, a1: d0, a2: d1, n: n1, vi: n2, box: box.name };
          return { template: 4, a: d0, n1, p: d1, n2, box: box.name };
        }
      }
    }
    throw new Error(`Unreachable unpackTierOffset(${tier}, ${off})`);
  }

  unpackPhraseId(phraseId) {
    const { tier, offset } = this.phraseIdToTierOffset(phraseId);
    return { ...this.unpackTierOffset(tier, offset), tier, offset, phraseId: BigInt(phraseId) };
  }

  // ---- Template 1 Unpackers ----
  _unpackT1_T1(off) {
    const v = bsearchBigIntPrefix(this.t1CumV_T1, off);
    let rem = Number(off - this.t1CumV_T1[v]);
    let n2 = 0;
    for (; n2 < this.nT1A; n2++) {
      const cnt = this._t1CellCountT1(v, n2);
      if (rem < cnt) break;
      rem -= cnt;
    }
    const s2 = this.qVn[v * this.nT1B + n2];
    const th = this.t1aThresh[0];
    const n1B = this.n1ByVA[v];
    const aB = this.aByN[n2];
    const selfS1 = this.qNv[n2 * this.vHab + v];
    for (let s1 = 1; s1 <= 7; s1++) {
      const arr1 = n1B[s1];
      const hasSelf = selfS1 === s1;
      const n1Cnt = arr1.length - (hasSelf ? 1 : 0);
      if (n1Cnt === 0) continue;
      const minS3 = Math.max(1, th - s1 - s2);
      for (let s3 = minS3; s3 <= 7; s3++) {
        const arr3 = aB[s3];
        const cell = n1Cnt * arr3.length;
        if (rem < cell) {
          const skipPos = hasSelf ? bsearchUint16(arr1, n2) : -1;
          const n1 = selectWithSkip(arr1, Math.floor(rem / arr3.length), skipPos);
          const a = arr3[rem % arr3.length];
          return { template: 1, n1, v, a, n2, box: 'T1_H1A' };
        }
        rem -= cell;
      }
    }
    throw new Error('Unreachable _unpackT1_T1');
  }

  _unpackT1_T2(off) {
    const v = bsearchBigIntPrefix(this.t1CumV_T2, off);
    let rem = Number(off - this.t1CumV_T2[v]);
    let n2 = 0;
    for (; n2 < this.nT1B; n2++) {
      const cnt = this._t1CellCountT2(v, n2);
      if (rem < cnt) break;
      rem -= cnt;
    }
    const s2 = this.qVn[v * this.nT1B + n2];
    const aB = this.aByN[n2];
    const selfS1 = this.qNv[n2 * this.vHab + v];

    if (n2 < this.nT1A) {
      const th = this.t1aThresh[0];
      const n1A = this.n1ByVA[v];
      for (let s1 = 1; s1 <= 7; s1++) {
        const arr1 = n1A[s1];
        const hasSelf = selfS1 === s1;
        const n1Cnt = arr1.length - (hasSelf ? 1 : 0);
        if (n1Cnt === 0) continue;
        const maxS3 = Math.min(7, th - 1 - s1 - s2);
        for (let s3 = 1; s3 <= maxS3; s3++) {
          const arr3 = aB[s3];
          const cell = n1Cnt * arr3.length;
          if (rem < cell) {
            const skipPos = hasSelf ? bsearchUint16(arr1, n2) : -1;
            const n1 = selectWithSkip(arr1, Math.floor(rem / arr3.length), skipPos);
            const a = arr3[rem % arr3.length];
            return { template: 1, n1, v, a, n2, box: 'T1_H1B' };
          }
          rem -= cell;
        }
      }
      const n1B = this.n1ByVB[v];
      for (let s1 = 1; s1 <= 7; s1++) {
        const arr1 = n1B[s1];
        if (arr1.length === 0) continue;
        for (let s3 = 1; s3 <= 7; s3++) {
          const arr3 = aB[s3];
          const cell = arr1.length * arr3.length;
          if (rem < cell) {
            const n1 = arr1[Math.floor(rem / arr3.length)];
            const a = arr3[rem % arr3.length];
            return { template: 1, n1, v, a, n2, box: 'T1_H1B' };
          }
          rem -= cell;
        }
      }
    } else {
      const n1F = this.n1ByVFull[v];
      for (let s1 = 1; s1 <= 7; s1++) {
        const arr1 = n1F[s1];
        const hasSelf = selfS1 === s1;
        const n1Cnt = arr1.length - (hasSelf ? 1 : 0);
        if (n1Cnt === 0) continue;
        for (let s3 = 1; s3 <= 7; s3++) {
          const arr3 = aB[s3];
          const cell = n1Cnt * arr3.length;
          if (rem < cell) {
            const skipPos = hasSelf ? bsearchUint16(arr1, n2) : -1;
            const n1 = selectWithSkip(arr1, Math.floor(rem / arr3.length), skipPos);
            const a = arr3[rem % arr3.length];
            return { template: 1, n1, v, a, n2, box: 'T1_H1B' };
          }
          rem -= cell;
        }
      }
    }
    throw new Error('Unreachable _unpackT1_T2');
  }

  _unpackT1_T3Core(off) {
    const v = bsearchBigIntPrefix(this.t1CumV_T3C, off);
    let rem = Number(off - this.t1CumV_T3C[v]);
    let n2 = 0;
    for (; n2 < this.nT1B; n2++) {
      const cnt = this._t1CellCountT3Core(v, n2);
      if (rem < cnt) break;
      rem -= cnt;
    }
    const s2 = this.qVn[v * this.nT1B + n2];
    if (s2 === 0) {
      const a = rem % this.aHab;
      const rawN1 = Math.floor(rem / this.aHab);
      const n1 = rawN1 >= n2 ? rawN1 + 1 : rawN1;
      return { template: 1, n1, v, a, n2, box: 'T1_T3C' };
    }
    const n1F = this.n1ByVFull[v];
    const aB = this.aByN[n2];
    const selfS1 = this.qNv[n2 * this.vHab + v];
    for (let s1 = 0; s1 <= 7; s1++) {
      const arr1 = n1F[s1];
      const hasSelf = selfS1 === s1;
      const n1Cnt = arr1.length - (hasSelf ? 1 : 0);
      if (n1Cnt === 0) continue;
      const s3Lim = s1 === 0 ? 7 : 0;
      for (let s3 = 0; s3 <= s3Lim; s3++) {
        const arr3 = aB[s3];
        const cell = n1Cnt * arr3.length;
        if (rem < cell) {
          const skipPos = hasSelf ? bsearchUint16(arr1, n2) : -1;
          const n1 = selectWithSkip(arr1, Math.floor(rem / arr3.length), skipPos);
          const a = arr3[rem % arr3.length];
          return { template: 1, n1, v, a, n2, box: 'T1_T3C' };
        }
        rem -= cell;
      }
    }
    throw new Error('Unreachable _unpackT1_T3Core');
  }

  // ---- Template 2 Unpackers (N1 + Adv + V_tr + N2) ----
  _unpackT2_T1(off) {
    const v = bsearchBigIntPrefix(this.t2CumV_T1, off);
    let rem = Number(off - this.t2CumV_T1[v]);
    let n2 = 0;
    for (; n2 < this.nT1A; n2++) {
      const cnt = this._t2CellCountT1(v, n2);
      if (rem < cnt) break;
      rem -= cnt;
    }
    const s2 = this.qVn[v * this.nT1B + n2];
    const th = this.t1aThresh[1];
    const n1B = this.n1ByVA[v];
    const advB = this.advByV[v];
    const selfS1 = this.qNv[n2 * this.vHab + v];
    for (let s1 = 1; s1 <= 7; s1++) {
      const arr1 = n1B[s1];
      const hasSelf = selfS1 === s1;
      const n1Cnt = arr1.length - (hasSelf ? 1 : 0);
      if (n1Cnt === 0) continue;
      const minS3 = Math.max(1, th - s1 - s2);
      for (let s3 = minS3; s3 <= 7; s3++) {
        const arr3 = advB[s3];
        const cell = n1Cnt * arr3.length;
        if (rem < cell) {
          const skipPos = hasSelf ? bsearchUint16(arr1, n2) : -1;
          const n1 = selectWithSkip(arr1, Math.floor(rem / arr3.length), skipPos);
          const adv = arr3[rem % arr3.length];
          return { template: 2, n1, adv, v, n2, box: 'T2_H1A' };
        }
        rem -= cell;
      }
    }
    throw new Error('Unreachable _unpackT2_T1');
  }

  _unpackT2_T2(off) {
    const v = bsearchBigIntPrefix(this.t2CumV_T2, off);
    let rem = Number(off - this.t2CumV_T2[v]);
    let n2 = 0;
    for (; n2 < this.nT1B; n2++) {
      const cnt = this._t2CellCountT2(v, n2);
      if (rem < cnt) break;
      rem -= cnt;
    }
    const s2 = this.qVn[v * this.nT1B + n2];
    const advB = this.advByV[v];
    const selfS1 = this.qNv[n2 * this.vHab + v];

    if (n2 < this.nT1A) {
      const th = this.t1aThresh[1];
      const n1A = this.n1ByVA[v];
      for (let s1 = 1; s1 <= 7; s1++) {
        const arr1 = n1A[s1];
        const hasSelf = selfS1 === s1;
        const n1Cnt = arr1.length - (hasSelf ? 1 : 0);
        if (n1Cnt === 0) continue;
        const maxS3 = Math.min(7, th - 1 - s1 - s2);
        for (let s3 = 1; s3 <= maxS3; s3++) {
          const arr3 = advB[s3];
          const cell = n1Cnt * arr3.length;
          if (rem < cell) {
            const skipPos = hasSelf ? bsearchUint16(arr1, n2) : -1;
            const n1 = selectWithSkip(arr1, Math.floor(rem / arr3.length), skipPos);
            const adv = arr3[rem % arr3.length];
            return { template: 2, n1, adv, v, n2, box: 'T2_H1B' };
          }
          rem -= cell;
        }
      }
      const n1B = this.n1ByVB[v];
      for (let s1 = 1; s1 <= 7; s1++) {
        const arr1 = n1B[s1];
        if (arr1.length === 0) continue;
        for (let s3 = 1; s3 <= 7; s3++) {
          const arr3 = advB[s3];
          const cell = arr1.length * arr3.length;
          if (rem < cell) {
            const n1 = arr1[Math.floor(rem / arr3.length)];
            const adv = arr3[rem % arr3.length];
            return { template: 2, n1, adv, v, n2, box: 'T2_H1B' };
          }
          rem -= cell;
        }
      }
    } else {
      const n1F = this.n1ByVFull[v];
      for (let s1 = 1; s1 <= 7; s1++) {
        const arr1 = n1F[s1];
        const hasSelf = selfS1 === s1;
        const n1Cnt = arr1.length - (hasSelf ? 1 : 0);
        if (n1Cnt === 0) continue;
        for (let s3 = 1; s3 <= 7; s3++) {
          const arr3 = advB[s3];
          const cell = n1Cnt * arr3.length;
          if (rem < cell) {
            const skipPos = hasSelf ? bsearchUint16(arr1, n2) : -1;
            const n1 = selectWithSkip(arr1, Math.floor(rem / arr3.length), skipPos);
            const adv = arr3[rem % arr3.length];
            return { template: 2, n1, adv, v, n2, box: 'T2_H1B' };
          }
          rem -= cell;
        }
      }
    }
    throw new Error('Unreachable _unpackT2_T2');
  }

  _unpackT2_T3Core(off) {
    const v = bsearchBigIntPrefix(this.t2CumV_T3C, off);
    let rem = Number(off - this.t2CumV_T3C[v]);
    let n2 = 0;
    for (; n2 < this.nT1B; n2++) {
      const cnt = this._t2CellCountT3Core(v, n2);
      if (rem < cnt) break;
      rem -= cnt;
    }
    const s2 = this.qVn[v * this.nT1B + n2];
    if (s2 === 0) {
      const adv = rem % this.advCnt;
      const rawN1 = Math.floor(rem / this.advCnt);
      const n1 = rawN1 >= n2 ? rawN1 + 1 : rawN1;
      return { template: 2, n1, adv, v, n2, box: 'T2_T3C' };
    }
    const n1F = this.n1ByVFull[v];
    const advB = this.advByV[v];
    const selfS1 = this.qNv[n2 * this.vHab + v];
    for (let s1 = 0; s1 <= 7; s1++) {
      const arr1 = n1F[s1];
      const hasSelf = selfS1 === s1;
      const n1Cnt = arr1.length - (hasSelf ? 1 : 0);
      if (n1Cnt === 0) continue;
      const s3Lim = s1 === 0 ? 7 : 0;
      for (let s3 = 0; s3 <= s3Lim; s3++) {
        const arr3 = advB[s3];
        const cell = n1Cnt * arr3.length;
        if (rem < cell) {
          const skipPos = hasSelf ? bsearchUint16(arr1, n2) : -1;
          const n1 = selectWithSkip(arr1, Math.floor(rem / arr3.length), skipPos);
          const adv = arr3[rem % arr3.length];
          return { template: 2, n1, adv, v, n2, box: 'T2_T3C' };
        }
        rem -= cell;
      }
    }
    throw new Error('Unreachable _unpackT2_T3Core');
  }

  // ---- Template 3 Unpackers (Adj1 + Adj2 + N + V_intr) ----
  _unpackT3_T1(off) {
    const n = bsearchBigIntPrefix(this.t3CumN_T1, off);
    let rem = Number(off - this.t3CumN_T1[n]);
    const th = this.t1aThresh[2];
    const b1 = this.a1ByN[n];
    const b2 = this.a2ByN[n];
    const b3 = this.viByN[n];
    for (let s1 = 1; s1 <= 7; s1++) {
      const arr1 = b1[s1];
      if (arr1.length === 0) continue;
      for (let s2 = 1; s2 <= 7; s2++) {
        const arr2 = b2[s2];
        if (arr2.length === 0) continue;
        const minS3 = Math.max(1, th - s1 - s2);
        for (let s3 = minS3; s3 <= 7; s3++) {
          const arr3 = b3[s3];
          const cell = arr1.length * arr2.length * arr3.length;
          if (rem < cell) {
            const vi = arr3[rem % arr3.length];
            const q = Math.floor(rem / arr3.length);
            const a2 = arr2[q % arr2.length];
            const a1 = arr1[Math.floor(q / arr2.length)];
            return { template: 3, a1, a2, n, vi, box: 'T3_H1A' };
          }
          rem -= cell;
        }
      }
    }
    throw new Error('Unreachable _unpackT3_T1');
  }

  _unpackT3_T2(off) {
    const n = bsearchBigIntPrefix(this.t3CumN_T2, off);
    let rem = Number(off - this.t3CumN_T2[n]);
    const b1 = this.a1ByN[n];
    const b2 = this.a2ByN[n];
    const b3 = this.viByN[n];
    const th = this.t1aThresh[2];
    for (let s1 = 1; s1 <= 7; s1++) {
      const arr1 = b1[s1];
      if (arr1.length === 0) continue;
      for (let s2 = 1; s2 <= 7; s2++) {
        const arr2 = b2[s2];
        if (arr2.length === 0) continue;
        const maxS3 = n < this.nT1A ? Math.min(7, th - 1 - s1 - s2) : 7;
        for (let s3 = 1; s3 <= maxS3; s3++) {
          const arr3 = b3[s3];
          const cell = arr1.length * arr2.length * arr3.length;
          if (rem < cell) {
            const vi = arr3[rem % arr3.length];
            const q = Math.floor(rem / arr3.length);
            const a2 = arr2[q % arr2.length];
            const a1 = arr1[Math.floor(q / arr2.length)];
            return { template: 3, a1, a2, n, vi, box: 'T3_H1B' };
          }
          rem -= cell;
        }
      }
    }
    throw new Error('Unreachable _unpackT3_T2');
  }

  _unpackT3_T3Core(off) {
    const n = bsearchBigIntPrefix(this.t3CumN_T3C, off);
    let rem = Number(off - this.t3CumN_T3C[n]);
    const b1 = this.a1ByN[n];
    const b2 = this.a2ByN[n];
    const b3 = this.viByN[n];
    for (let s1 = 0; s1 <= 7; s1++) {
      const arr1 = b1[s1];
      if (arr1.length === 0) continue;
      for (let s2 = 0; s2 <= 7; s2++) {
        const arr2 = b2[s2];
        if (arr2.length === 0) continue;
        const s3Lim = (s1 === 0 || s2 === 0) ? 7 : 0;
        for (let s3 = 0; s3 <= s3Lim; s3++) {
          const arr3 = b3[s3];
          const cell = arr1.length * arr2.length * arr3.length;
          if (rem < cell) {
            const vi = arr3[rem % arr3.length];
            const q = Math.floor(rem / arr3.length);
            const a2 = arr2[q % arr2.length];
            const a1 = arr1[Math.floor(q / arr2.length)];
            return { template: 3, a1, a2, n, vi, box: 'T3_T3C' };
          }
          rem -= cell;
        }
      }
    }
    throw new Error('Unreachable _unpackT3_T3Core');
  }

  // ---- Template 4 Unpackers (Adj + N1 + Prep + N2) ----
  _unpackT4_T1(off) {
    const p = bsearchBigIntPrefix(this.t4CumP_T1, off);
    let rem = Number(off - this.t4CumP_T1[p]);
    let n1 = 0;
    for (; n1 < this.nT1A; n1++) {
      const cnt = this._t4CellCountT1(p, n1);
      if (rem < cnt) break;
      rem -= cnt;
    }
    const s2 = this.qN1p[n1 * this.prepCnt + p];
    const th = this.t1aThresh[3];
    const aB = this.aByN[n1];
    const n2B = this.n2ByPA[p];
    const selfS3 = this.qPn2[p * this.nT1B + n1];
    for (let s1 = 1; s1 <= 7; s1++) {
      const arr1 = aB[s1];
      if (arr1.length === 0) continue;
      const minS3 = Math.max(1, th - s1 - s2);
      for (let s3 = minS3; s3 <= 7; s3++) {
        const arr3 = n2B[s3];
        const hasSelf = selfS3 === s3;
        const n2Cnt = arr3.length - (hasSelf ? 1 : 0);
        const cell = arr1.length * n2Cnt;
        if (rem < cell) {
          const a = arr1[Math.floor(rem / n2Cnt)];
          const skipPos = hasSelf ? bsearchUint16(arr3, n1) : -1;
          const n2 = selectWithSkip(arr3, rem % n2Cnt, skipPos);
          return { template: 4, a, n1, p, n2, box: 'T4_H1A' };
        }
        rem -= cell;
      }
    }
    throw new Error('Unreachable _unpackT4_T1');
  }

  _unpackT4_T2(off) {
    const p = bsearchBigIntPrefix(this.t4CumP_T2, off);
    let rem = Number(off - this.t4CumP_T2[p]);
    let n1 = 0;
    for (; n1 < this.nT1B; n1++) {
      const cnt = this._t4CellCountT2(p, n1);
      if (rem < cnt) break;
      rem -= cnt;
    }
    const s2 = this.qN1p[n1 * this.prepCnt + p];
    const aB = this.aByN[n1];
    const selfS3 = this.qPn2[p * this.nT1B + n1];

    if (n1 < this.nT1A) {
      const th = this.t1aThresh[3];
      const n2A = this.n2ByPA[p];
      for (let s1 = 1; s1 <= 7; s1++) {
        const arr1 = aB[s1];
        if (arr1.length === 0) continue;
        const maxS3 = Math.min(7, th - 1 - s1 - s2);
        for (let s3 = 1; s3 <= maxS3; s3++) {
          const arr3 = n2A[s3];
          const hasSelf = selfS3 === s3;
          const n2Cnt = arr3.length - (hasSelf ? 1 : 0);
          const cell = arr1.length * n2Cnt;
          if (rem < cell) {
            const a = arr1[Math.floor(rem / n2Cnt)];
            const skipPos = hasSelf ? bsearchUint16(arr3, n1) : -1;
            const n2 = selectWithSkip(arr3, rem % n2Cnt, skipPos);
            return { template: 4, a, n1, p, n2, box: 'T4_H1B' };
          }
          rem -= cell;
        }
      }
      const n2B = this.n2ByPB[p];
      for (let s1 = 1; s1 <= 7; s1++) {
        const arr1 = aB[s1];
        if (arr1.length === 0) continue;
        for (let s3 = 1; s3 <= 7; s3++) {
          const arr3 = n2B[s3];
          const cell = arr1.length * arr3.length;
          if (rem < cell) {
            const a = arr1[Math.floor(rem / arr3.length)];
            const n2 = arr3[rem % arr3.length];
            return { template: 4, a, n1, p, n2, box: 'T4_H1B' };
          }
          rem -= cell;
        }
      }
    } else {
      const n2F = this.n2ByPFull[p];
      for (let s1 = 1; s1 <= 7; s1++) {
        const arr1 = aB[s1];
        if (arr1.length === 0) continue;
        for (let s3 = 1; s3 <= 7; s3++) {
          const arr3 = n2F[s3];
          const hasSelf = selfS3 === s3;
          const n2Cnt = arr3.length - (hasSelf ? 1 : 0);
          const cell = arr1.length * n2Cnt;
          if (rem < cell) {
            const a = arr1[Math.floor(rem / n2Cnt)];
            const skipPos = hasSelf ? bsearchUint16(arr3, n1) : -1;
            const n2 = selectWithSkip(arr3, rem % n2Cnt, skipPos);
            return { template: 4, a, n1, p, n2, box: 'T4_H1B' };
          }
          rem -= cell;
        }
      }
    }
    throw new Error('Unreachable _unpackT4_T2');
  }

  _unpackT4_T3Core(off) {
    const p = bsearchBigIntPrefix(this.t4CumP_T3C, off);
    let rem = Number(off - this.t4CumP_T3C[p]);
    let n1 = 0;
    for (; n1 < this.nT1B; n1++) {
      const cnt = this._t4CellCountT3Core(p, n1);
      if (rem < cnt) break;
      rem -= cnt;
    }
    const s2 = this.qN1p[n1 * this.prepCnt + p];
    if (s2 === 0) {
      const n2m1 = this.nT1B - 1;
      const a = Math.floor(rem / n2m1);
      const rawN2 = rem % n2m1;
      const n2 = rawN2 >= n1 ? rawN2 + 1 : rawN2;
      return { template: 4, a, n1, p, n2, box: 'T4_T3C' };
    }
    const aB = this.aByN[n1];
    const n2F = this.n2ByPFull[p];
    const selfS3 = this.qPn2[p * this.nT1B + n1];
    for (let s1 = 0; s1 <= 7; s1++) {
      const arr1 = aB[s1];
      if (arr1.length === 0) continue;
      const s3Lim = s1 === 0 ? 7 : 0;
      for (let s3 = 0; s3 <= s3Lim; s3++) {
        const arr3 = n2F[s3];
        const hasSelf = selfS3 === s3;
        const n2Cnt = arr3.length - (hasSelf ? 1 : 0);
        const cell = arr1.length * n2Cnt;
        if (rem < cell) {
          const a = arr1[Math.floor(rem / n2Cnt)];
          const skipPos = hasSelf ? bsearchUint16(arr3, n1) : -1;
          const n2 = selectWithSkip(arr3, rem % n2Cnt, skipPos);
          return { template: 4, a, n1, p, n2, box: 'T4_T3C' };
        }
        rem -= cell;
      }
    }
    throw new Error('Unreachable _unpackT4_T3Core');
  }

  // =========================================================================
  // PACK: tuple -> { tier, offset, phraseId, box, template }
  // =========================================================================
  packTuple(tup) {
    const cls = this.classifyTuple(tup);
    const { tier } = cls;
    const { template } = tup;
    let offset;
    let box;

    if (tier === 1) {
      const seg = this.t1Segs[template - 1];
      if (template === 1) { offset = seg.start + this._packT1_T1(tup, cls); box = 'T1_H1A'; }
      else if (template === 2) { offset = seg.start + this._packT2_T1(tup, cls); box = 'T2_H1A'; }
      else if (template === 3) { offset = seg.start + this._packT3_T1(tup, cls); box = 'T3_H1A'; }
      else { offset = seg.start + this._packT4_T1(tup, cls); box = 'T4_H1A'; }
    } else if (tier === 2) {
      const seg = this.t2Segs[template - 1];
      if (template === 1) { offset = seg.start + this._packT1_T2(tup, cls); box = 'T1_H1B'; }
      else if (template === 2) { offset = seg.start + this._packT2_T2(tup, cls); box = 'T2_H1B'; }
      else if (template === 3) { offset = seg.start + this._packT3_T2(tup, cls); box = 'T3_H1B'; }
      else { offset = seg.start + this._packT4_T2(tup, cls); box = 'T4_H1B'; }
    } else if (cls.inCore) {
      const seg = this.t3CoreSegs[template - 1];
      if (template === 1) { offset = seg.start + this._packT1_T3Core(tup, cls); box = 'T1_T3C'; }
      else if (template === 2) { offset = seg.start + this._packT2_T3Core(tup, cls); box = 'T2_T3C'; }
      else if (template === 3) { offset = seg.start + this._packT3_T3Core(tup, cls); box = 'T3_T3C'; }
      else { offset = seg.start + this._packT4_T3Core(tup, cls); box = 'T4_T3C'; }
    } else {
      const res = this._packOuter(tup);
      offset = res.offset;
      box = res.box;
    }

    const phraseId = this.tierBases[tier] + offset;
    return { tier, offset, phraseId, box, template };
  }

  _packOuter(tup) {
    let d0, d1, n1, n2;
    if (tup.template === 1) { d0 = tup.a; d1 = tup.v; n1 = tup.n1; n2 = tup.n2; }
    else if (tup.template === 2) { d0 = tup.adv; d1 = tup.v; n1 = tup.n1; n2 = tup.n2; }
    else if (tup.template === 3) { d0 = tup.a1; d1 = tup.a2; n1 = tup.n; n2 = tup.vi; }
    else { d0 = tup.a; d1 = tup.p; n1 = tup.n1; n2 = tup.n2; }

    for (const box of this.outerBoxes) {
      if (
        box.template === tup.template &&
        d0 >= box.d00 && d0 < box.d01 &&
        d1 >= box.d10 && d1 < box.d11 &&
        n1 >= box.n10 && n1 < box.n11 &&
        n2 >= box.n20 && n2 < box.n21
      ) {
        return { offset: box.start + packOuterBox(box, d0, d1, n1, n2), box: box.name };
      }
    }
    throw new Error(`Outer box not found for tuple: ${JSON.stringify(tup)}`);
  }

  // ---- Template 1 Packers ----
  _packT1_T1({ n1, v, a, n2 }, { s1: ts1, s2, s3: ts3 }) {
    let off = this.t1CumV_T1[v];
    let add = 0;
    for (let j = 0; j < n2; j++) add += this._t1CellCountT1(v, j);
    const th = this.t1aThresh[0];
    const n1B = this.n1ByVA[v];
    const aB = this.aByN[n2];
    const selfS1 = this.qNv[n2 * this.vHab + v];
    for (let s1 = 1; s1 <= 7; s1++) {
      const arr1 = n1B[s1];
      const hasSelf = selfS1 === s1;
      const n1Cnt = arr1.length - (hasSelf ? 1 : 0);
      if (n1Cnt === 0) continue;
      const minS3 = Math.max(1, th - s1 - s2);
      for (let s3 = minS3; s3 <= 7; s3++) {
        const arr3 = aB[s3];
        if (s1 === ts1 && s3 === ts3) {
          const skipPos = hasSelf ? bsearchUint16(arr1, n2) : -1;
          const r1 = rankWithSkip(arr1, n1, skipPos);
          const r3 = bsearchUint16(arr3, a);
          return off + BigInt(add + r1 * arr3.length + r3);
        }
        add += n1Cnt * arr3.length;
      }
    }
    throw new Error('Unreachable _packT1_T1');
  }

  _packT1_T2({ n1, v, a, n2 }, { s1: ts1, s2, s3: ts3 }) {
    let off = this.t1CumV_T2[v];
    let add = 0;
    for (let j = 0; j < n2; j++) add += this._t1CellCountT2(v, j);
    const aB = this.aByN[n2];
    const selfS1 = this.qNv[n2 * this.vHab + v];

    if (n2 < this.nT1A) {
      const th = this.t1aThresh[0];
      const n1A = this.n1ByVA[v];
      for (let s1 = 1; s1 <= 7; s1++) {
        const arr1 = n1A[s1];
        const hasSelf = selfS1 === s1;
        const n1Cnt = arr1.length - (hasSelf ? 1 : 0);
        if (n1Cnt === 0) continue;
        const maxS3 = Math.min(7, th - 1 - s1 - s2);
        for (let s3 = 1; s3 <= maxS3; s3++) {
          const arr3 = aB[s3];
          if (n1 < this.nT1A && s1 === ts1 && s3 === ts3) {
            const skipPos = hasSelf ? bsearchUint16(arr1, n2) : -1;
            const r1 = rankWithSkip(arr1, n1, skipPos);
            const r3 = bsearchUint16(arr3, a);
            return off + BigInt(add + r1 * arr3.length + r3);
          }
          add += n1Cnt * arr3.length;
        }
      }
      const n1B = this.n1ByVB[v];
      for (let s1 = 1; s1 <= 7; s1++) {
        const arr1 = n1B[s1];
        if (arr1.length === 0) continue;
        for (let s3 = 1; s3 <= 7; s3++) {
          const arr3 = aB[s3];
          if (s1 === ts1 && s3 === ts3) {
            const r1 = bsearchUint16(arr1, n1);
            const r3 = bsearchUint16(arr3, a);
            return off + BigInt(add + r1 * arr3.length + r3);
          }
          add += arr1.length * arr3.length;
        }
      }
    } else {
      const n1F = this.n1ByVFull[v];
      for (let s1 = 1; s1 <= 7; s1++) {
        const arr1 = n1F[s1];
        const hasSelf = selfS1 === s1;
        const n1Cnt = arr1.length - (hasSelf ? 1 : 0);
        if (n1Cnt === 0) continue;
        for (let s3 = 1; s3 <= 7; s3++) {
          const arr3 = aB[s3];
          if (s1 === ts1 && s3 === ts3) {
            const skipPos = hasSelf ? bsearchUint16(arr1, n2) : -1;
            const r1 = rankWithSkip(arr1, n1, skipPos);
            const r3 = bsearchUint16(arr3, a);
            return off + BigInt(add + r1 * arr3.length + r3);
          }
          add += n1Cnt * arr3.length;
        }
      }
    }
    throw new Error('Unreachable _packT1_T2');
  }

  _packT1_T3Core({ n1, v, a, n2 }, { s1: ts1, s2, s3: ts3 }) {
    let off = this.t1CumV_T3C[v];
    let add = 0;
    for (let j = 0; j < n2; j++) add += this._t1CellCountT3Core(v, j);
    if (s2 === 0) {
      const rawN1 = n1 > n2 ? n1 - 1 : n1;
      return off + BigInt(add + rawN1 * this.aHab + a);
    }
    const n1F = this.n1ByVFull[v];
    const aB = this.aByN[n2];
    const selfS1 = this.qNv[n2 * this.vHab + v];
    for (let s1 = 0; s1 <= 7; s1++) {
      const arr1 = n1F[s1];
      const hasSelf = selfS1 === s1;
      const n1Cnt = arr1.length - (hasSelf ? 1 : 0);
      if (n1Cnt === 0) continue;
      const s3Lim = s1 === 0 ? 7 : 0;
      for (let s3 = 0; s3 <= s3Lim; s3++) {
        const arr3 = aB[s3];
        if (s1 === ts1 && s3 === ts3) {
          const skipPos = hasSelf ? bsearchUint16(arr1, n2) : -1;
          const r1 = rankWithSkip(arr1, n1, skipPos);
          const r3 = bsearchUint16(arr3, a);
          return off + BigInt(add + r1 * arr3.length + r3);
        }
        add += n1Cnt * arr3.length;
      }
    }
    throw new Error('Unreachable _packT1_T3Core');
  }

  // ---- Template 2 Packers ----
  _packT2_T1({ n1, adv, v, n2 }, { s1: ts1, s2, s3: ts3 }) {
    let off = this.t2CumV_T1[v];
    let add = 0;
    for (let j = 0; j < n2; j++) add += this._t2CellCountT1(v, j);
    const th = this.t1aThresh[1];
    const n1B = this.n1ByVA[v];
    const advB = this.advByV[v];
    const selfS1 = this.qNv[n2 * this.vHab + v];
    for (let s1 = 1; s1 <= 7; s1++) {
      const arr1 = n1B[s1];
      const hasSelf = selfS1 === s1;
      const n1Cnt = arr1.length - (hasSelf ? 1 : 0);
      if (n1Cnt === 0) continue;
      const minS3 = Math.max(1, th - s1 - s2);
      for (let s3 = minS3; s3 <= 7; s3++) {
        const arr3 = advB[s3];
        if (s1 === ts1 && s3 === ts3) {
          const skipPos = hasSelf ? bsearchUint16(arr1, n2) : -1;
          const r1 = rankWithSkip(arr1, n1, skipPos);
          const r3 = bsearchUint16(arr3, adv);
          return off + BigInt(add + r1 * arr3.length + r3);
        }
        add += n1Cnt * arr3.length;
      }
    }
    throw new Error('Unreachable _packT2_T1');
  }

  _packT2_T2({ n1, adv, v, n2 }, { s1: ts1, s2, s3: ts3 }) {
    let off = this.t2CumV_T2[v];
    let add = 0;
    for (let j = 0; j < n2; j++) add += this._t2CellCountT2(v, j);
    const advB = this.advByV[v];
    const selfS1 = this.qNv[n2 * this.vHab + v];

    if (n2 < this.nT1A) {
      const th = this.t1aThresh[1];
      const n1A = this.n1ByVA[v];
      for (let s1 = 1; s1 <= 7; s1++) {
        const arr1 = n1A[s1];
        const hasSelf = selfS1 === s1;
        const n1Cnt = arr1.length - (hasSelf ? 1 : 0);
        if (n1Cnt === 0) continue;
        const maxS3 = Math.min(7, th - 1 - s1 - s2);
        for (let s3 = 1; s3 <= maxS3; s3++) {
          const arr3 = advB[s3];
          if (n1 < this.nT1A && s1 === ts1 && s3 === ts3) {
            const skipPos = hasSelf ? bsearchUint16(arr1, n2) : -1;
            const r1 = rankWithSkip(arr1, n1, skipPos);
            const r3 = bsearchUint16(arr3, adv);
            return off + BigInt(add + r1 * arr3.length + r3);
          }
          add += n1Cnt * arr3.length;
        }
      }
      const n1B = this.n1ByVB[v];
      for (let s1 = 1; s1 <= 7; s1++) {
        const arr1 = n1B[s1];
        if (arr1.length === 0) continue;
        for (let s3 = 1; s3 <= 7; s3++) {
          const arr3 = advB[s3];
          if (s1 === ts1 && s3 === ts3) {
            const r1 = bsearchUint16(arr1, n1);
            const r3 = bsearchUint16(arr3, adv);
            return off + BigInt(add + r1 * arr3.length + r3);
          }
          add += arr1.length * arr3.length;
        }
      }
    } else {
      const n1F = this.n1ByVFull[v];
      for (let s1 = 1; s1 <= 7; s1++) {
        const arr1 = n1F[s1];
        const hasSelf = selfS1 === s1;
        const n1Cnt = arr1.length - (hasSelf ? 1 : 0);
        if (n1Cnt === 0) continue;
        for (let s3 = 1; s3 <= 7; s3++) {
          const arr3 = advB[s3];
          if (s1 === ts1 && s3 === ts3) {
            const skipPos = hasSelf ? bsearchUint16(arr1, n2) : -1;
            const r1 = rankWithSkip(arr1, n1, skipPos);
            const r3 = bsearchUint16(arr3, adv);
            return off + BigInt(add + r1 * arr3.length + r3);
          }
          add += n1Cnt * arr3.length;
        }
      }
    }
    throw new Error('Unreachable _packT2_T2');
  }

  _packT2_T3Core({ n1, adv, v, n2 }, { s1: ts1, s2, s3: ts3 }) {
    let off = this.t2CumV_T3C[v];
    let add = 0;
    for (let j = 0; j < n2; j++) add += this._t2CellCountT3Core(v, j);
    if (s2 === 0) {
      const rawN1 = n1 > n2 ? n1 - 1 : n1;
      return off + BigInt(add + rawN1 * this.advCnt + adv);
    }
    const n1F = this.n1ByVFull[v];
    const advB = this.advByV[v];
    const selfS1 = this.qNv[n2 * this.vHab + v];
    for (let s1 = 0; s1 <= 7; s1++) {
      const arr1 = n1F[s1];
      const hasSelf = selfS1 === s1;
      const n1Cnt = arr1.length - (hasSelf ? 1 : 0);
      if (n1Cnt === 0) continue;
      const s3Lim = s1 === 0 ? 7 : 0;
      for (let s3 = 0; s3 <= s3Lim; s3++) {
        const arr3 = advB[s3];
        if (s1 === ts1 && s3 === ts3) {
          const skipPos = hasSelf ? bsearchUint16(arr1, n2) : -1;
          const r1 = rankWithSkip(arr1, n1, skipPos);
          const r3 = bsearchUint16(arr3, adv);
          return off + BigInt(add + r1 * arr3.length + r3);
        }
        add += n1Cnt * arr3.length;
      }
    }
    throw new Error('Unreachable _packT2_T3Core');
  }

  // ---- Template 3 Packers ----
  _packT3_T1({ a1, a2, n, vi }, { s1: ts1, s2: ts2, s3: ts3 }) {
    let off = this.t3CumN_T1[n];
    let add = 0;
    const th = this.t1aThresh[2];
    const b1 = this.a1ByN[n];
    const b2 = this.a2ByN[n];
    const b3 = this.viByN[n];
    for (let s1 = 1; s1 <= 7; s1++) {
      const arr1 = b1[s1];
      if (arr1.length === 0) continue;
      for (let s2 = 1; s2 <= 7; s2++) {
        const arr2 = b2[s2];
        if (arr2.length === 0) continue;
        const minS3 = Math.max(1, th - s1 - s2);
        for (let s3 = minS3; s3 <= 7; s3++) {
          const arr3 = b3[s3];
          if (s1 === ts1 && s2 === ts2 && s3 === ts3) {
            const r1 = bsearchUint16(arr1, a1);
            const r2 = bsearchUint16(arr2, a2);
            const r3 = bsearchUint16(arr3, vi);
            return off + BigInt(add + (r1 * arr2.length + r2) * arr3.length + r3);
          }
          add += arr1.length * arr2.length * arr3.length;
        }
      }
    }
    throw new Error('Unreachable _packT3_T1');
  }

  _packT3_T2({ a1, a2, n, vi }, { s1: ts1, s2: ts2, s3: ts3 }) {
    let off = this.t3CumN_T2[n];
    let add = 0;
    const th = this.t1aThresh[2];
    const b1 = this.a1ByN[n];
    const b2 = this.a2ByN[n];
    const b3 = this.viByN[n];
    for (let s1 = 1; s1 <= 7; s1++) {
      const arr1 = b1[s1];
      if (arr1.length === 0) continue;
      for (let s2 = 1; s2 <= 7; s2++) {
        const arr2 = b2[s2];
        if (arr2.length === 0) continue;
        const maxS3 = n < this.nT1A ? Math.min(7, th - 1 - s1 - s2) : 7;
        for (let s3 = 1; s3 <= maxS3; s3++) {
          const arr3 = b3[s3];
          if (s1 === ts1 && s2 === ts2 && s3 === ts3) {
            const r1 = bsearchUint16(arr1, a1);
            const r2 = bsearchUint16(arr2, a2);
            const r3 = bsearchUint16(arr3, vi);
            return off + BigInt(add + (r1 * arr2.length + r2) * arr3.length + r3);
          }
          add += arr1.length * arr2.length * arr3.length;
        }
      }
    }
    throw new Error('Unreachable _packT3_T2');
  }

  _packT3_T3Core({ a1, a2, n, vi }, { s1: ts1, s2: ts2, s3: ts3 }) {
    let off = this.t3CumN_T3C[n];
    let add = 0;
    const b1 = this.a1ByN[n];
    const b2 = this.a2ByN[n];
    const b3 = this.viByN[n];
    for (let s1 = 0; s1 <= 7; s1++) {
      const arr1 = b1[s1];
      if (arr1.length === 0) continue;
      for (let s2 = 0; s2 <= 7; s2++) {
        const arr2 = b2[s2];
        if (arr2.length === 0) continue;
        const s3Lim = (s1 === 0 || s2 === 0) ? 7 : 0;
        for (let s3 = 0; s3 <= s3Lim; s3++) {
          const arr3 = b3[s3];
          if (s1 === ts1 && s2 === ts2 && s3 === ts3) {
            const r1 = bsearchUint16(arr1, a1);
            const r2 = bsearchUint16(arr2, a2);
            const r3 = bsearchUint16(arr3, vi);
            return off + BigInt(add + (r1 * arr2.length + r2) * arr3.length + r3);
          }
          add += arr1.length * arr2.length * arr3.length;
        }
      }
    }
    throw new Error('Unreachable _packT3_T3Core');
  }

  // ---- Template 4 Packers ----
  _packT4_T1({ a, n1, p, n2 }, { s1: ts1, s2, s3: ts3 }) {
    let off = this.t4CumP_T1[p];
    let add = 0;
    for (let j = 0; j < n1; j++) add += this._t4CellCountT1(p, j);
    const th = this.t1aThresh[3];
    const aB = this.aByN[n1];
    const n2B = this.n2ByPA[p];
    const selfS3 = this.qPn2[p * this.nT1B + n1];
    for (let s1 = 1; s1 <= 7; s1++) {
      const arr1 = aB[s1];
      if (arr1.length === 0) continue;
      const minS3 = Math.max(1, th - s1 - s2);
      for (let s3 = minS3; s3 <= 7; s3++) {
        const arr3 = n2B[s3];
        const hasSelf = selfS3 === s3;
        const n2Cnt = arr3.length - (hasSelf ? 1 : 0);
        if (s1 === ts1 && s3 === ts3) {
          const r1 = bsearchUint16(arr1, a);
          const skipPos = hasSelf ? bsearchUint16(arr3, n1) : -1;
          const r3 = rankWithSkip(arr3, n2, skipPos);
          return off + BigInt(add + r1 * n2Cnt + r3);
        }
        add += arr1.length * n2Cnt;
      }
    }
    throw new Error('Unreachable _packT4_T1');
  }

  _packT4_T2({ a, n1, p, n2 }, { s1: ts1, s2, s3: ts3 }) {
    let off = this.t4CumP_T2[p];
    let add = 0;
    for (let j = 0; j < n1; j++) add += this._t4CellCountT2(p, j);
    const aB = this.aByN[n1];
    const selfS3 = this.qPn2[p * this.nT1B + n1];

    if (n1 < this.nT1A) {
      const th = this.t1aThresh[3];
      const n2A = this.n2ByPA[p];
      for (let s1 = 1; s1 <= 7; s1++) {
        const arr1 = aB[s1];
        if (arr1.length === 0) continue;
        const maxS3 = Math.min(7, th - 1 - s1 - s2);
        for (let s3 = 1; s3 <= maxS3; s3++) {
          const arr3 = n2A[s3];
          const hasSelf = selfS3 === s3;
          const n2Cnt = arr3.length - (hasSelf ? 1 : 0);
          if (n2 < this.nT1A && s1 === ts1 && s3 === ts3) {
            const r1 = bsearchUint16(arr1, a);
            const skipPos = hasSelf ? bsearchUint16(arr3, n1) : -1;
            const r3 = rankWithSkip(arr3, n2, skipPos);
            return off + BigInt(add + r1 * n2Cnt + r3);
          }
          add += arr1.length * n2Cnt;
        }
      }
      const n2B = this.n2ByPB[p];
      for (let s1 = 1; s1 <= 7; s1++) {
        const arr1 = aB[s1];
        if (arr1.length === 0) continue;
        for (let s3 = 1; s3 <= 7; s3++) {
          const arr3 = n2B[s3];
          if (s1 === ts1 && s3 === ts3) {
            const r1 = bsearchUint16(arr1, a);
            const r3 = bsearchUint16(arr3, n2);
            return off + BigInt(add + r1 * arr3.length + r3);
          }
          add += arr1.length * arr3.length;
        }
      }
    } else {
      const n2F = this.n2ByPFull[p];
      for (let s1 = 1; s1 <= 7; s1++) {
        const arr1 = aB[s1];
        if (arr1.length === 0) continue;
        for (let s3 = 1; s3 <= 7; s3++) {
          const arr3 = n2F[s3];
          const hasSelf = selfS3 === s3;
          const n2Cnt = arr3.length - (hasSelf ? 1 : 0);
          if (s1 === ts1 && s3 === ts3) {
            const r1 = bsearchUint16(arr1, a);
            const skipPos = hasSelf ? bsearchUint16(arr3, n1) : -1;
            const r3 = rankWithSkip(arr3, n2, skipPos);
            return off + BigInt(add + r1 * n2Cnt + r3);
          }
          add += arr1.length * n2Cnt;
        }
      }
    }
    throw new Error('Unreachable _packT4_T2');
  }

  _packT4_T3Core({ a, n1, p, n2 }, { s1: ts1, s2, s3: ts3 }) {
    let off = this.t4CumP_T3C[p];
    let add = 0;
    for (let j = 0; j < n1; j++) add += this._t4CellCountT3Core(p, j);
    if (s2 === 0) {
      const rawN2 = n2 > n1 ? n2 - 1 : n2;
      return off + BigInt(add + a * (this.nT1B - 1) + rawN2);
    }
    const aB = this.aByN[n1];
    const n2F = this.n2ByPFull[p];
    const selfS3 = this.qPn2[p * this.nT1B + n1];
    for (let s1 = 0; s1 <= 7; s1++) {
      const arr1 = aB[s1];
      if (arr1.length === 0) continue;
      const s3Lim = s1 === 0 ? 7 : 0;
      for (let s3 = 0; s3 <= s3Lim; s3++) {
        const arr3 = n2F[s3];
        const hasSelf = selfS3 === s3;
        const n2Cnt = arr3.length - (hasSelf ? 1 : 0);
        if (s1 === ts1 && s3 === ts3) {
          const r1 = bsearchUint16(arr1, a);
          const skipPos = hasSelf ? bsearchUint16(arr3, n1) : -1;
          const r3 = rankWithSkip(arr3, n2, skipPos);
          return off + BigInt(add + r1 * n2Cnt + r3);
        }
        add += arr1.length * n2Cnt;
      }
    }
    throw new Error('Unreachable _packT4_T3Core');
  }
}
