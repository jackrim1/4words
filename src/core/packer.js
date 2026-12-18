/**
 * Stage 4: Exact 4-Tier, 5-Template (Adverb-Free Storybook) 4-Bit Neural + Imagery DP Packer (`FWPK` v2)
 *
 * Loads precomputed `FWPK` v2 nibble-packed 4-bit (0..15) pair-score tables (`data/generated/neural_tables.bin`)
 * and implements an exact, gap-free, zero-repetition (N1 != N2), O(log N) deterministic bijection
 * across ALL ~55.6 trillion phrases spanning 5 adverb-free storybook English templates:
 *
 *   Template 1 (SVO-ObjAdj)  : N1 + V_tr + Adj + N2         (e.g. fox · found · warm · cabin)
 *   Template 2 (SubjAdj-SVO) : Adj + N1 + V_tr + N2         (e.g. golden · owl · watched · harbor)
 *   Template 3 (Royal-Intr)  : Adj1 + Adj2 + N + V_intr     (e.g. warm · amber · candle · glowed)
 *   Template 4 (Spatial-L)   : Adj + N1 + Prep + N2         (e.g. copper · lantern · under · bridge)
 *   Template 5 (Spatial-R)   : N1 + Prep + Adj + N2         (e.g. otter · beside · mossy · pond)
 *
 * 4 Tiers (Sharp 2 km OSM-Kontur + English-First Geography):
 *   Tier 1: Prime Populated     (S >= t1Thresh >= 36 -> 100% pure storybook core, 0 inanimate verb subjects!)
 *   Tier 2: Global Urban/Towns  (t2Thresh <= S < t1Thresh)
 *   Tier 3: Rural Habited       (t3Thresh <= S < t2Thresh)
 *   Tier 4: Wilderness & Oceans (exact disjoint complement: core rejected + outer boxes)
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
  return { arr: out, nextOffset: byteOffset + ((count + 1) >>> 1) };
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
  let lo = 0;
  let hi = cumArr.length - 2;
  while (lo < hi) {
    const mid = (lo + hi + 1) >>> 1;
    if (cumArr[mid] <= off) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

function bsearchFloatPrefix(cumArr, off) {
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
 * Build 16 sorted Uint16Array score buckets (s in 0..15) per column of a row-major [rows x cols] matrix.
 */
function buildBucketsByCol(mat, rows, cols, rStart = 0, rEnd = rows) {
  const result = new Array(cols);
  const counts = new Int32Array(16);
  for (let c = 0; c < cols; c++) {
    counts.fill(0);
    for (let r = rStart; r < rEnd; r++) {
      counts[mat[r * cols + c]]++;
    }
    const buckets = new Array(16);
    for (let s = 0; s < 16; s++) buckets[s] = new Uint16Array(counts[s]);
    counts.fill(0);
    for (let r = rStart; r < rEnd; r++) {
      const s = mat[r * cols + c];
      buckets[s][counts[s]++] = r;
    }
    result[c] = buckets;
  }
  return result;
}

/**
 * Build 16 sorted Uint16Array score buckets (s in 0..15) per row of a row-major [rows x cols] matrix.
 */
function buildBucketsByRow(mat, rows, cols, cStart = 0, cEnd = cols) {
  const result = new Array(rows);
  const counts = new Int32Array(16);
  for (let r = 0; r < rows; r++) {
    counts.fill(0);
    const base = r * cols;
    for (let c = cStart; c < cEnd; c++) {
      counts[mat[base + c]]++;
    }
    const buckets = new Array(16);
    for (let s = 0; s < 16; s++) buckets[s] = new Uint16Array(counts[s]);
    counts.fill(0);
    for (let c = cStart; c < cEnd; c++) {
      const s = mat[base + c];
      buckets[s][counts[s]++] = c;
    }
    result[r] = buckets;
  }
  return result;
}

/**
 * Generic exact O(log N) score-band pack/unpack engine for 4-word relational templates:
 *   - `objAdj` (T1: n1,v,a,n2 and T5: n1,p,a,n2):
 *       freeNode = n1 (via freeBuckets[m][sFree]), anchorNode = n2 (via anchorMat[m, n2]),
 *       adj = a (via adjBuckets[n2][sAdj]), distinct freeNode != anchorNode.
 *   - `subjAdj` (T2: a,n1,v,n2 and T4: a,n1,p,n2):
 *       freeNode = n2 (via freeBuckets[m][sFree]), anchorNode = n1 (via anchorMat[n1, m]),
 *       adj = a (via adjBuckets[n1][sAdj]), distinct freeNode != anchorNode.
 */
class PairBandEngine {
  constructor({
    template,
    mode, // 'objAdj' | 'subjAdj'
    N,
    M,
    A,
    freeBuckets,   // [M][16] Uint16Array of freeNode indices
    adjBuckets,    // [N][16] Uint16Array of adj indices for anchorNode
    getAnchorScore, // (m, anchor) -> 0..15
    getSelfFreeScore, // (m, anchor) -> 0..15 (score of freeNode === anchor in freeBuckets[m])
    loScore,
    hiScore,       // inclusive [loScore .. hiScore], 3 <= loScore <= hiScore <= 45
  }) {
    this.template = template;
    this.mode = mode;
    this.N = N;
    this.M = M;
    this.A = A;
    this.freeBuckets = freeBuckets;
    this.adjBuckets = adjBuckets;
    this.getAnchorScore = getAnchorScore;
    this.getSelfFreeScore = getSelfFreeScore;
    this.loScore = loScore;
    this.hiScore = hiScore;

    // Precompute adjPrefix[anchor][s] = count of adj for anchor with score in [1..s]
    // and adjBandCount(anchor, aLo, aHi) = adjPrefix[anchor][aHi] - adjPrefix[anchor][aLo - 1]
    this.adjPrefix = new Int32Array(N * 17);
    for (let n = 0; n < N; n++) {
      const b = adjBuckets[n];
      const base = n * 17;
      let acc = 0;
      for (let s = 1; s <= 15; s++) {
        acc += b[s].length;
        this.adjPrefix[base + s] = acc;
      }
      this.adjPrefix[base + 16] = acc;
    }

    // Build exact per-m BigInt prefix sum over M
    this.mCum = new Array(M + 1);
    this.mCum[0] = 0n;
    let total = 0n;
    for (let m = 0; m < M; m++) {
      const fb = freeBuckets[m];
      let mSum = 0n;
      for (let anc = 0; anc < N; anc++) {
        const sAnc = getAnchorScore(m, anc);
        if (sAnc === 0) continue;
        const sSelf = getSelfFreeScore(m, anc);
        const prefBase = anc * 17;
        let ancSum = 0;
        for (let sFree = 1; sFree <= 15; sFree++) {
          let cntFree = fb[sFree].length;
          if (sSelf === sFree) cntFree--;
          if (cntFree <= 0) continue;
          const aLo = Math.max(1, loScore - sAnc - sFree);
          const aHi = Math.min(15, hiScore - sAnc - sFree);
          if (aLo > aHi) continue;
          const cntA = this.adjPrefix[prefBase + aHi] - this.adjPrefix[prefBase + (aLo - 1)];
          if (cntA > 0) ancSum += cntFree * cntA;
        }
        if (ancSum > 0) mSum += BigInt(ancSum);
      }
      total += mSum;
      this.mCum[m + 1] = total;
    }
    this.size = total;
  }

  _countForAnchor(m, anc) {
    const sAnc = this.getAnchorScore(m, anc);
    if (sAnc === 0) return 0;
    const sSelf = this.getSelfFreeScore(m, anc);
    const fb = this.freeBuckets[m];
    const prefBase = anc * 17;
    let sum = 0;
    for (let sFree = 1; sFree <= 15; sFree++) {
      let cntFree = fb[sFree].length;
      if (sSelf === sFree) cntFree--;
      if (cntFree <= 0) continue;
      const aLo = Math.max(1, this.loScore - sAnc - sFree);
      const aHi = Math.min(15, this.hiScore - sAnc - sFree);
      if (aLo > aHi) continue;
      const cntA = this.adjPrefix[prefBase + aHi] - this.adjPrefix[prefBase + (aLo - 1)];
      if (cntA > 0) sum += cntFree * cntA;
    }
    return sum;
  }

  pack(m, anc, freeNode, adj, sAnc, sFree, sAdj) {
    let off = this.mCum[m];
    for (let a = 0; a < anc; a++) {
      off += BigInt(this._countForAnchor(m, a));
    }
    const sSelf = this.getSelfFreeScore(m, anc);
    const fb = this.freeBuckets[m];
    const prefBase = anc * 17;

    let inner = 0;
    for (let sf = 1; sf < sFree; sf++) {
      let cntFree = fb[sf].length;
      if (sSelf === sf) cntFree--;
      if (cntFree <= 0) continue;
      const aLo = Math.max(1, this.loScore - sAnc - sf);
      const aHi = Math.min(15, this.hiScore - sAnc - sf);
      if (aLo > aHi) continue;
      const cntA = this.adjPrefix[prefBase + aHi] - this.adjPrefix[prefBase + (aLo - 1)];
      if (cntA > 0) inner += cntFree * cntA;
    }

    const aLo = Math.max(1, this.loScore - sAnc - sFree);
    const aHi = Math.min(15, this.hiScore - sAnc - sFree);
    const cntA = this.adjPrefix[prefBase + aHi] - this.adjPrefix[prefBase + (aLo - 1)];
    const skipPos = sSelf === sFree ? bsearchUint16(fb[sFree], anc) : -1;
    const freeRank = rankWithSkip(fb[sFree], freeNode, skipPos);

    let adjRank = 0;
    const ab = this.adjBuckets[anc];
    for (let sa = aLo; sa < sAdj; sa++) {
      adjRank += ab[sa].length;
    }
    const aPos = bsearchUint16(ab[sAdj], adj);
    if (aPos < 0) throw new Error(`Adj ${adj} not found in bucket s=${sAdj}`);
    adjRank += aPos;

    return off + BigInt(inner + freeRank * cntA + adjRank);
  }

  unpack(offset) {
    const m = bsearchBigIntPrefix(this.mCum, offset);
    let rem = Number(offset - this.mCum[m]);

    let anc = 0;
    for (; anc < this.N; anc++) {
      const c = this._countForAnchor(m, anc);
      if (rem < c) break;
      rem -= c;
    }

    const sAnc = this.getAnchorScore(m, anc);
    const sSelf = this.getSelfFreeScore(m, anc);
    const fb = this.freeBuckets[m];
    const prefBase = anc * 17;

    let sFree = 1;
    let cntA = 0;
    let aLo = 1;
    let aHi = 15;
    for (; sFree <= 15; sFree++) {
      let cntFree = fb[sFree].length;
      if (sSelf === sFree) cntFree--;
      if (cntFree <= 0) continue;
      aLo = Math.max(1, this.loScore - sAnc - sFree);
      aHi = Math.min(15, this.hiScore - sAnc - sFree);
      if (aLo > aHi) continue;
      cntA = this.adjPrefix[prefBase + aHi] - this.adjPrefix[prefBase + (aLo - 1)];
      if (cntA <= 0) continue;
      const block = cntFree * cntA;
      if (rem < block) break;
      rem -= block;
    }

    const freeRank = Math.floor(rem / cntA);
    let adjRank = rem - freeRank * cntA;

    const skipPos = sSelf === sFree ? bsearchUint16(fb[sFree], anc) : -1;
    const freeNode = selectWithSkip(fb[sFree], freeRank, skipPos);

    const ab = this.adjBuckets[anc];
    let adj = 0;
    for (let sa = aLo; sa <= aHi; sa++) {
      const len = ab[sa].length;
      if (adjRank < len) {
        adj = ab[sa][adjRank];
        break;
      }
      adjRank -= len;
    }

    return { m, anc, freeNode, adj };
  }
}

/**
 * Exact O(log N) core-rejected complement engine (`min(q1, q2, q3) === 0`) for PairBand templates!
 */
class PairRejectEngine {
  constructor({ N, M, A, freeBuckets, adjBuckets, getAnchorScore, getSelfFreeScore }) {
    this.N = N;
    this.M = M;
    this.A = A;
    this.freeBuckets = freeBuckets;
    this.adjBuckets = adjBuckets;
    this.getAnchorScore = getAnchorScore;
    this.getSelfFreeScore = getSelfFreeScore;

    this.adjZeroCnt = new Int32Array(N);
    this.adjNonZeroList = new Array(N);
    for (let n = 0; n < N; n++) {
      const b = adjBuckets[n];
      this.adjZeroCnt[n] = b[0].length;
    }

    this.mCum = new Array(M + 1);
    this.mCum[0] = 0n;
    const totalPerAnchor = A * (N - 1);
    let total = 0n;
    for (let m = 0; m < M; m++) {
      const f0Len = freeBuckets[m][0].length;
      let mSum = 0n;
      for (let anc = 0; anc < N; anc++) {
        const sAnc = getAnchorScore(m, anc);
        if (sAnc === 0) {
          mSum += BigInt(totalPerAnchor);
        } else {
          const a0 = this.adjZeroCnt[anc];
          const aNz = A - a0;
          const f0Eff = f0Len - (getSelfFreeScore(m, anc) === 0 ? 1 : 0);
          mSum += BigInt(a0 * (N - 1) + aNz * f0Eff);
        }
      }
      total += mSum;
      this.mCum[m + 1] = total;
    }
    this.size = total;
  }

  _countForAnchor(m, anc) {
    if (this.getAnchorScore(m, anc) === 0) return this.A * (this.N - 1);
    const a0 = this.adjZeroCnt[anc];
    const aNz = this.A - a0;
    const f0Eff = this.freeBuckets[m][0].length - (this.getSelfFreeScore(m, anc) === 0 ? 1 : 0);
    return a0 * (this.N - 1) + aNz * f0Eff;
  }

  _rankNonZeroAdj(anc, adj, sAdj) {
    const ab = this.adjBuckets[anc];
    let r = 0;
    for (let s = 1; s < sAdj; s++) r += ab[s].length;
    const pos = bsearchUint16(ab[sAdj], adj);
    if (pos < 0) throw new Error(`Adj ${adj} not in nonzero bucket ${sAdj}`);
    return r + pos;
  }

  _selectNonZeroAdj(anc, rank) {
    const ab = this.adjBuckets[anc];
    let r = rank;
    for (let s = 1; s <= 15; s++) {
      const len = ab[s].length;
      if (r < len) return ab[s][r];
      r -= len;
    }
    throw new Error(`NonZero adj rank out of bounds: ${rank}`);
  }

  pack(m, anc, freeNode, adj, sAnc, sFree, sAdj) {
    let off = this.mCum[m];
    for (let a = 0; a < anc; a++) {
      off += BigInt(this._countForAnchor(m, a));
    }
    const freeRankAll = freeNode > anc ? freeNode - 1 : freeNode;
    if (sAnc === 0) {
      return off + BigInt(adj * (this.N - 1) + freeRankAll);
    }
    const a0 = this.adjZeroCnt[anc];
    if (sAdj === 0) {
      const a0Rank = bsearchUint16(this.adjBuckets[anc][0], adj);
      return off + BigInt(a0Rank * (this.N - 1) + freeRankAll);
    }
    // Case 2: sAnc > 0, sAdj > 0, sFree === 0
    const base = a0 * (this.N - 1);
    const f0 = this.freeBuckets[m][0];
    const skipPos = this.getSelfFreeScore(m, anc) === 0 ? bsearchUint16(f0, anc) : -1;
    const f0Eff = f0.length - (skipPos >= 0 ? 1 : 0);
    const f0Rank = rankWithSkip(f0, freeNode, skipPos);
    const aNzRank = this._rankNonZeroAdj(anc, adj, sAdj);
    return off + BigInt(base + aNzRank * f0Eff + f0Rank);
  }

  unpack(offset) {
    const m = bsearchBigIntPrefix(this.mCum, offset);
    let rem = Number(offset - this.mCum[m]);
    let anc = 0;
    for (; anc < this.N; anc++) {
      const c = this._countForAnchor(m, anc);
      if (rem < c) break;
      rem -= c;
    }

    const sAnc = this.getAnchorScore(m, anc);
    if (sAnc === 0) {
      const adj = Math.floor(rem / (this.N - 1));
      const fIdx = rem - adj * (this.N - 1);
      const freeNode = fIdx >= anc ? fIdx + 1 : fIdx;
      return { m, anc, freeNode, adj };
    }

    const a0 = this.adjZeroCnt[anc];
    const c1 = a0 * (this.N - 1);
    if (rem < c1) {
      const a0Rank = Math.floor(rem / (this.N - 1));
      const fIdx = rem - a0Rank * (this.N - 1);
      const adj = this.adjBuckets[anc][0][a0Rank];
      const freeNode = fIdx >= anc ? fIdx + 1 : fIdx;
      return { m, anc, freeNode, adj };
    }

    rem -= c1;
    const f0 = this.freeBuckets[m][0];
    const skipPos = this.getSelfFreeScore(m, anc) === 0 ? bsearchUint16(f0, anc) : -1;
    const f0Eff = f0.length - (skipPos >= 0 ? 1 : 0);
    const aNzRank = Math.floor(rem / f0Eff);
    const f0Rank = rem - aNzRank * f0Eff;
    const adj = this._selectNonZeroAdj(anc, aNzRank);
    const freeNode = selectWithSkip(f0, f0Rank, skipPos);
    return { m, anc, freeNode, adj };
  }
}

/**
 * Exact O(log N) score-band engine for Template 3 (Royal-Intr: a1 < aR1, aR1 <= a2 < aCore, n < N, vi < VI).
 */
class RoyalIntrBandEngine {
  constructor({ N, a1Buckets, a2Buckets, viBuckets, loScore, hiScore }) {
    this.N = N;
    this.a1Buckets = a1Buckets;
    this.a2Buckets = a2Buckets;
    this.viBuckets = viBuckets;
    this.loScore = loScore;
    this.hiScore = hiScore;

    this.viPrefix = new Int32Array(N * 17);
    for (let n = 0; n < N; n++) {
      const vb = viBuckets[n];
      const base = n * 17;
      let acc = 0;
      for (let s = 1; s <= 15; s++) {
        acc += vb[s].length;
        this.viPrefix[base + s] = acc;
      }
      this.viPrefix[base + 16] = acc;
    }

    this.nCum = new Array(N + 1);
    this.nCum[0] = 0n;
    let total = 0n;
    for (let n = 0; n < N; n++) {
      const b1 = a1Buckets[n];
      const b2 = a2Buckets[n];
      const prefBase = n * 17;
      let nSum = 0;
      for (let s1 = 1; s1 <= 15; s1++) {
        const c1 = b1[s1].length;
        if (c1 === 0) continue;
        for (let s2 = 1; s2 <= 15; s2++) {
          const c2 = b2[s2].length;
          if (c2 === 0) continue;
          const vLo = Math.max(1, loScore - s1 - s2);
          const vHi = Math.min(15, hiScore - s1 - s2);
          if (vLo > vHi) continue;
          const c3 = this.viPrefix[prefBase + vHi] - this.viPrefix[prefBase + (vLo - 1)];
          if (c3 > 0) nSum += c1 * c2 * c3;
        }
      }
      total += BigInt(nSum);
      this.nCum[n + 1] = total;
    }
    this.size = total;
  }

  pack(a1, a2, n, vi, s1, s2, s3) {
    let off = this.nCum[n];
    const b1 = this.a1Buckets[n];
    const b2 = this.a2Buckets[n];
    const vb = this.viBuckets[n];
    const prefBase = n * 17;

    let inner = 0;
    for (let t1 = 1; t1 <= s1; t1++) {
      const c1 = b1[t1].length;
      if (c1 === 0) continue;
      const t2Lim = t1 < s1 ? 15 : s2 - 1;
      for (let t2 = 1; t2 <= t2Lim; t2++) {
        const c2 = b2[t2].length;
        if (c2 === 0) continue;
        const vLo = Math.max(1, this.loScore - t1 - t2);
        const vHi = Math.min(15, this.hiScore - t1 - t2);
        if (vLo > vHi) continue;
        const c3 = this.viPrefix[prefBase + vHi] - this.viPrefix[prefBase + (vLo - 1)];
        if (c3 > 0) inner += c1 * c2 * c3;
      }
    }

    const vLo = Math.max(1, this.loScore - s1 - s2);
    const vHi = Math.min(15, this.hiScore - s1 - s2);
    const c2 = b2[s2].length;
    const c3 = this.viPrefix[prefBase + vHi] - this.viPrefix[prefBase + (vLo - 1)];
    const r1 = bsearchUint16(b1[s1], a1);
    const r2 = bsearchUint16(b2[s2], a2);
    let r3 = 0;
    for (let sv = vLo; sv < s3; sv++) r3 += vb[sv].length;
    r3 += bsearchUint16(vb[s3], vi);

    return off + BigInt(inner + (r1 * c2 + r2) * c3 + r3);
  }

  unpack(offset) {
    const n = bsearchBigIntPrefix(this.nCum, offset);
    let rem = Number(offset - this.nCum[n]);
    const b1 = this.a1Buckets[n];
    const b2 = this.a2Buckets[n];
    const vb = this.viBuckets[n];
    const prefBase = n * 17;

    for (let s1 = 1; s1 <= 15; s1++) {
      const c1 = b1[s1].length;
      if (c1 === 0) continue;
      for (let s2 = 1; s2 <= 15; s2++) {
        const c2 = b2[s2].length;
        if (c2 === 0) continue;
        const vLo = Math.max(1, this.loScore - s1 - s2);
        const vHi = Math.min(15, this.hiScore - s1 - s2);
        if (vLo > vHi) continue;
        const c3 = this.viPrefix[prefBase + vHi] - this.viPrefix[prefBase + (vLo - 1)];
        if (c3 <= 0) continue;
        const blk = c1 * c2 * c3;
        if (rem < blk) {
          const pairIdx = Math.floor(rem / c3);
          let r3 = rem - pairIdx * c3;
          const r1 = Math.floor(pairIdx / c2);
          const r2 = pairIdx - r1 * c2;
          let vi = 0;
          for (let sv = vLo; sv <= vHi; sv++) {
            const len = vb[sv].length;
            if (r3 < len) {
              vi = vb[sv][r3];
              break;
            }
            r3 -= len;
          }
          return { a1: b1[s1][r1], a2: b2[s2][r2], n, vi };
        }
        rem -= blk;
      }
    }
    throw new Error(`RoyalIntrBandEngine unpack out of bounds: ${offset}`);
  }
}

/**
 * Exact O(log N) core-rejected engine (`min(q1, q2, q3) === 0`) for Template 3 (Royal-Intr).
 */
class RoyalIntrRejectEngine {
  constructor({ N, aR1, aR2Cnt, viCnt, a1Buckets, a2Buckets, viBuckets }) {
    this.N = N;
    this.aR1 = aR1;
    this.aR2Cnt = aR2Cnt;
    this.viCnt = viCnt;
    this.a1Buckets = a1Buckets;
    this.a2Buckets = a2Buckets;
    this.viBuckets = viBuckets;

    this.nCum = new Array(N + 1);
    this.nCum[0] = 0n;
    let total = 0n;
    for (let n = 0; n < N; n++) {
      const c10 = a1Buckets[n][0].length;
      const c1Nz = aR1 - c10;
      const c20 = a2Buckets[n][0].length;
      const c2Nz = aR2Cnt - c20;
      const c30 = viBuckets[n][0].length;
      const nSum = c10 * aR2Cnt * viCnt + c1Nz * c20 * viCnt + c1Nz * c2Nz * c30;
      total += BigInt(nSum);
      this.nCum[n + 1] = total;
    }
    this.size = total;
  }

  _rankNz(buckets, val, s) {
    let r = 0;
    for (let t = 1; t < s; t++) r += buckets[t].length;
    return r + bsearchUint16(buckets[s], val);
  }

  _selectNz(buckets, rank) {
    let r = rank;
    for (let t = 1; t <= 15; t++) {
      const len = buckets[t].length;
      if (r < len) return buckets[t][r];
      r -= len;
    }
    throw new Error(`_selectNz out of bounds: ${rank}`);
  }

  pack(a1, a2, n, vi, s1, s2, s3) {
    let off = this.nCum[n];
    const b1 = this.a1Buckets[n];
    const b2 = this.a2Buckets[n];
    const vb = this.viBuckets[n];
    const c10 = b1[0].length;
    const c1Nz = this.aR1 - c10;
    const c20 = b2[0].length;
    const c2Nz = this.aR2Cnt - c20;
    const c30 = vb[0].length;

    if (s1 === 0) {
      const r1 = bsearchUint16(b1[0], a1);
      const r2 = a2 - this.aR1;
      return off + BigInt((r1 * this.aR2Cnt + r2) * this.viCnt + vi);
    }
    const p1 = c10 * this.aR2Cnt * this.viCnt;
    const r1Nz = this._rankNz(b1, a1, s1);
    if (s2 === 0) {
      const r2 = bsearchUint16(b2[0], a2);
      return off + BigInt(p1 + (r1Nz * c20 + r2) * this.viCnt + vi);
    }
    const p2 = p1 + c1Nz * c20 * this.viCnt;
    const r2Nz = this._rankNz(b2, a2, s2);
    const r3 = bsearchUint16(vb[0], vi);
    return off + BigInt(p2 + (r1Nz * c2Nz + r2Nz) * c30 + r3);
  }

  unpack(offset) {
    const n = bsearchBigIntPrefix(this.nCum, offset);
    let rem = Number(offset - this.nCum[n]);
    const b1 = this.a1Buckets[n];
    const b2 = this.a2Buckets[n];
    const vb = this.viBuckets[n];
    const c10 = b1[0].length;
    const c1Nz = this.aR1 - c10;
    const c20 = b2[0].length;
    const c2Nz = this.aR2Cnt - c20;
    const c30 = vb[0].length;

    const p1 = c10 * this.aR2Cnt * this.viCnt;
    if (rem < p1) {
      const vi = rem % this.viCnt;
      const q = Math.floor(rem / this.viCnt);
      const r2 = q % this.aR2Cnt;
      const r1 = Math.floor(q / this.aR2Cnt);
      return { a1: b1[0][r1], a2: this.aR1 + r2, n, vi };
    }
    rem -= p1;
    const p2 = c1Nz * c20 * this.viCnt;
    if (rem < p2) {
      const vi = rem % this.viCnt;
      const q = Math.floor(rem / this.viCnt);
      const r2 = q % c20;
      const r1 = Math.floor(q / c20);
      return { a1: this._selectNz(b1, r1), a2: b2[0][r2], n, vi };
    }
    rem -= p2;
    const r3 = rem % c30;
    const q = Math.floor(rem / c30);
    const r2 = q % c2Nz;
    const r1 = Math.floor(q / c2Nz);
    return { a1: this._selectNz(b1, r1), a2: this._selectNz(b2, r2), n, vi: vb[0][r3] };
  }
}

/**
 * Exact 4D rectangular outer box with optional N1 != N2 exclusion (for Tier 4 Outer complement).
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

export class NeuralStorybookPacker {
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
    if (this.version !== 2) {
      throw new Error(`Expected FWPK v2 (4-tier 5-template packer), got v${this.version}`);
    }

    this.nCore = dv.getUint32(8, true);
    this.nTotal = dv.getUint32(12, true);
    this.aR1 = dv.getUint32(16, true);
    this.aCore = dv.getUint32(20, true);
    this.aTotal = dv.getUint32(24, true);
    this.vPhys = dv.getUint32(28, true);
    this.vCore = dv.getUint32(32, true);
    this.vTotal = dv.getUint32(36, true);
    this.viCnt = dv.getUint32(40, true);
    this.prepCnt = dv.getUint32(44, true);
    // Backwards-compatible aliases
    this.aHab = this.aCore;
    this.vHab = this.vCore;
    this.nT1B = this.nCore;

    this.t1Thresh = [dv.getUint8(48), dv.getUint8(49), dv.getUint8(50), dv.getUint8(51), dv.getUint8(52)];
    this.t2Thresh = [dv.getUint8(53), dv.getUint8(54), dv.getUint8(55), dv.getUint8(56), dv.getUint8(57)];
    this.t3Thresh = [dv.getUint8(58), dv.getUint8(59), dv.getUint8(60), dv.getUint8(61), dv.getUint8(62)];

    const headerTierCaps = {
      1: dv.getBigUint64(64, true),
      2: dv.getBigUint64(72, true),
      3: dv.getBigUint64(80, true),
      4: dv.getBigUint64(88, true),
    };
    const headerTmplT1 = [0, 1, 2, 3, 4].map((i) => dv.getBigUint64(96 + i * 8, true));
    const headerTmplT2 = [0, 1, 2, 3, 4].map((i) => dv.getBigUint64(136 + i * 8, true));
    const headerTmplT3 = [0, 1, 2, 3, 4].map((i) => dv.getBigUint64(176 + i * 8, true));

    // Unpack all 6 nibble-packed 4-bit (0..15) matrices
    let off = 216;
    const u1 = unpackNibbles(bytes, off, this.nCore * this.vCore);
    this.qNv = u1.arr; off = u1.nextOffset;
    const u2 = unpackNibbles(bytes, off, this.vCore * this.nCore);
    this.qVn = u2.arr; off = u2.nextOffset;
    const u3 = unpackNibbles(bytes, off, this.aCore * this.nCore);
    this.qAn = u3.arr; off = u3.nextOffset;
    const u4 = unpackNibbles(bytes, off, this.nCore * this.viCnt);
    this.qNvi = u4.arr; off = u4.nextOffset;
    const u5 = unpackNibbles(bytes, off, this.nCore * this.prepCnt);
    this.qN1p = u5.arr; off = u5.nextOffset;
    const u6 = unpackNibbles(bytes, off, this.prepCnt * this.nCore);
    this.qPn2 = u6.arr; off = u6.nextOffset;

    this._buildEngines();
    this._finalizeSegments(headerTierCaps, headerTmplT1, headerTmplT2, headerTmplT3);
  }

  _buildEngines() {
    const { nCore: N, vCore: V, aR1, aCore: A, viCnt: VI, prepCnt: P } = this;

    // Shared sorted bucket lists across all 5 templates
    const nvByV = buildBucketsByCol(this.qNv, N, V);       // [V][16] of n1
    const vnByV = buildBucketsByRow(this.qVn, V, N);       // [V][16] of n2
    const anByN = buildBucketsByCol(this.qAn, A, N);       // [N][16] of adj
    const a1ByN = buildBucketsByCol(this.qAn, A, N, 0, aR1);
    const a2ByN = buildBucketsByCol(this.qAn, A, N, aR1, A);
    const nviByN = buildBucketsByRow(this.qNvi, N, VI);    // [N][16] of vi
    const n1pByP = buildBucketsByCol(this.qN1p, N, P);     // [P][16] of n1
    const pn2ByP = buildBucketsByRow(this.qPn2, P, N);     // [P][16] of n2

    const t1Cfg = {
      template: 1, mode: 'objAdj', N, M: V, A,
      freeBuckets: nvByV, adjBuckets: anByN,
      getAnchorScore: (v, n2) => this.qVn[v * N + n2],
      getSelfFreeScore: (v, n2) => this.qNv[n2 * V + v],
    };
    const t2Cfg = {
      template: 2, mode: 'subjAdj', N, M: V, A,
      freeBuckets: vnByV, adjBuckets: anByN,
      getAnchorScore: (v, n1) => this.qNv[n1 * V + v],
      getSelfFreeScore: (v, n1) => this.qVn[v * N + n1],
    };
    const t4Cfg = {
      template: 4, mode: 'subjAdj', N, M: P, A,
      freeBuckets: pn2ByP, adjBuckets: anByN,
      getAnchorScore: (p, n1) => this.qN1p[n1 * P + p],
      getSelfFreeScore: (p, n1) => this.qPn2[p * N + n1],
    };
    const t5Cfg = {
      template: 5, mode: 'objAdj', N, M: P, A,
      freeBuckets: n1pByP, adjBuckets: anByN,
      getAnchorScore: (p, n2) => this.qPn2[p * N + n2],
      getSelfFreeScore: (p, n2) => this.qN1p[n2 * P + p],
    };

    this.bandEngines = { 1: {}, 2: {}, 3: {} };
    const configs = [t1Cfg, t2Cfg, null, t4Cfg, t5Cfg];

    for (let ti = 0; ti < 5; ti++) {
      const tmpl = ti + 1;
      const bands = [
        [1, this.t1Thresh[ti], 45],
        [2, this.t2Thresh[ti], this.t1Thresh[ti] - 1],
        [3, this.t3Thresh[ti], this.t2Thresh[ti] - 1],
      ];
      for (const [tier, lo, hi] of bands) {
        if (tmpl === 3) {
          this.bandEngines[tier][3] = new RoyalIntrBandEngine({
            N, a1Buckets: a1ByN, a2Buckets: a2ByN, viBuckets: nviByN, loScore: lo, hiScore: hi,
          });
        } else {
          this.bandEngines[tier][tmpl] = new PairBandEngine({ ...configs[ti], loScore: lo, hiScore: hi });
        }
      }
    }

    // Core-rejected engines for Tier 4
    this.rejectEngines = {
      1: new PairRejectEngine(t1Cfg),
      2: new PairRejectEngine(t2Cfg),
      3: new RoyalIntrRejectEngine({ N, aR1, aR2Cnt: A - aR1, viCnt: VI, a1Buckets: a1ByN, a2Buckets: a2ByN, viBuckets: nviByN }),
      4: new PairRejectEngine(t4Cfg),
      5: new PairRejectEngine(t5Cfg),
    };

    // Tier 4 Outer boxes (exact disjoint 4D complement outside scored core!)
    const { nTotal: NT, vTotal: VT, aTotal: AT } = this;
    const boxes = [];
    const addOuterPair = (prefix, tmpl, mCore, mTot) => {
      if (AT > A) boxes.push(makeOuterBox(`${prefix}_A`, tmpl, A, AT, 0, mTot, 0, NT, 0, NT, true));
      if (mTot > mCore) boxes.push(makeOuterBox(`${prefix}_M`, tmpl, 0, A, mCore, mTot, 0, NT, 0, NT, true));
      if (NT > N) {
        boxes.push(makeOuterBox(`${prefix}_N1`, tmpl, 0, A, 0, mCore, N, NT, 0, NT, true));
        boxes.push(makeOuterBox(`${prefix}_N2`, tmpl, 0, A, 0, mCore, 0, N, N, NT, true));
      }
    };
    addOuterPair('T1_OUT', 1, V, VT);
    addOuterPair('T2_OUT', 2, V, VT);
    if (NT > N) {
      boxes.push(makeOuterBox('T3_OUT_N', 3, 0, aR1, aR1, A, N, NT, 0, VI, false));
    }
    addOuterPair('T4_OUT', 4, P, P);
    addOuterPair('T5_OUT', 5, P, P);

    this.outerBoxes = boxes;
    this.outerBoxesByTmpl = { 1: [], 2: [], 3: [], 4: [], 5: [] };
    for (const b of boxes) this.outerBoxesByTmpl[b.template].push(b);
  }

  _finalizeSegments(headerTierCaps, headerTmplT1, headerTmplT2, headerTmplT3) {
    this.tierSegments = { 1: [], 2: [], 3: [], 4: [] };
    this.tierCapacities = { 1: 0n, 2: 0n, 3: 0n, 4: 0n };
    this.segByKey = new Map();

    const addSeg = (tier, key, template, kind, engine, box = null) => {
      const size = box ? box.size : engine.size;
      if (size === 0n) return;
      const start = this.tierCapacities[tier];
      const end = start + size;
      const seg = { tier, key, template, kind, engine, box, start, end, size };
      this.tierSegments[tier].push(seg);
      this.segByKey.set(key, seg);
      this.tierCapacities[tier] = end;
    };

    for (let tier = 1; tier <= 3; tier++) {
      for (let tmpl = 1; tmpl <= 5; tmpl++) {
        addSeg(tier, `T${tier}_M${tmpl}`, tmpl, 'band', this.bandEngines[tier][tmpl]);
      }
    }
    for (let tmpl = 1; tmpl <= 5; tmpl++) {
      addSeg(4, `T4_REJ_M${tmpl}`, tmpl, 'reject', this.rejectEngines[tmpl]);
    }
    for (const box of this.outerBoxes) {
      addSeg(4, `T4_${box.name}`, box.template, 'outer', null, box);
    }

    // Strict bit-for-bit verification against FWPK v2 header!
    for (let t = 1; t <= 4; t++) {
      if (this.tierCapacities[t] !== headerTierCaps[t]) {
        throw new Error(`FWPK v2 Tier ${t} capacity mismatch: JS=${this.tierCapacities[t]} vs Header=${headerTierCaps[t]}`);
      }
    }
    const hdrByTier = { 1: headerTmplT1, 2: headerTmplT2, 3: headerTmplT3 };
    for (let tier = 1; tier <= 3; tier++) {
      for (let i = 0; i < 5; i++) {
        const jsSize = this.bandEngines[tier][i + 1].size;
        if (jsSize !== hdrByTier[tier][i]) {
          throw new Error(`FWPK v2 T${tier} template ${i + 1} mismatch: JS=${jsSize} vs Header=${hdrByTier[tier][i]}`);
        }
      }
    }

    this.tierBasePhraseId = {
      1: 0n,
      2: this.tierCapacities[1],
      3: this.tierCapacities[1] + this.tierCapacities[2],
      4: this.tierCapacities[1] + this.tierCapacities[2] + this.tierCapacities[3],
    };
    this.totalPhrases =
      this.tierCapacities[1] + this.tierCapacities[2] + this.tierCapacities[3] + this.tierCapacities[4];
  }

  tierOffsetToPhraseId(tier, offset) {
    return this.tierBasePhraseId[tier] + BigInt(offset);
  }

  phraseIdToTierOffset(phraseId) {
    const pid = typeof phraseId === 'bigint' ? phraseId : BigInt(phraseId);
    if (pid < 0n || pid >= this.totalPhrases) {
      throw new RangeError(`phraseId ${pid} out of bounds (< ${this.totalPhrases})`);
    }
    for (let t = 4; t >= 1; t--) {
      if (pid >= this.tierBasePhraseId[t]) {
        return { tier: t, offset: pid - this.tierBasePhraseId[t] };
      }
    }
    throw new Error('Unreachable phraseIdToTierOffset');
  }

  /**
   * Classify any valid 5-template tuple into { tier: 1|2|3|4, score, s1, s2, s3, inCore, validCore }.
   */
  classifyTuple(tup) {
    const t = tup.template;
    const { nCore: N, vCore: V, aCore: A, aR1, prepCnt: P } = this;

    if (t === 1) {
      const inCore = tup.n1 < N && tup.n2 < N && tup.v < V && tup.a < A;
      if (!inCore) return { tier: 4, inCore: false, validCore: false, score: 0, s1: 0, s2: 0, s3: 0 };
      const s1 = this.qNv[tup.n1 * V + tup.v];
      const s2 = this.qVn[tup.v * N + tup.n2];
      const s3 = this.qAn[tup.a * N + tup.n2];
      return this._classifyScores(1, s1, s2, s3);
    }
    if (t === 2) {
      const inCore = tup.n1 < N && tup.n2 < N && tup.v < V && tup.a < A;
      if (!inCore) return { tier: 4, inCore: false, validCore: false, score: 0, s1: 0, s2: 0, s3: 0 };
      const s1 = this.qAn[tup.a * N + tup.n1];
      const s2 = this.qNv[tup.n1 * V + tup.v];
      const s3 = this.qVn[tup.v * N + tup.n2];
      return this._classifyScores(2, s1, s2, s3);
    }
    if (t === 3) {
      const inCore = tup.n < N && tup.a1 < aR1 && tup.a2 >= aR1 && tup.a2 < A;
      if (!inCore) return { tier: 4, inCore: false, validCore: false, score: 0, s1: 0, s2: 0, s3: 0 };
      const s1 = this.qAn[tup.a1 * N + tup.n];
      const s2 = this.qAn[tup.a2 * N + tup.n];
      const s3 = this.qNvi[tup.n * this.viCnt + tup.vi];
      return this._classifyScores(3, s1, s2, s3);
    }
    if (t === 4) {
      const inCore = tup.n1 < N && tup.n2 < N && tup.p < P && tup.a < A;
      if (!inCore) return { tier: 4, inCore: false, validCore: false, score: 0, s1: 0, s2: 0, s3: 0 };
      const s1 = this.qAn[tup.a * N + tup.n1];
      const s2 = this.qN1p[tup.n1 * P + tup.p];
      const s3 = this.qPn2[tup.p * N + tup.n2];
      return this._classifyScores(4, s1, s2, s3);
    }
    if (t === 5) {
      const inCore = tup.n1 < N && tup.n2 < N && tup.p < P && tup.a < A;
      if (!inCore) return { tier: 4, inCore: false, validCore: false, score: 0, s1: 0, s2: 0, s3: 0 };
      const s1 = this.qN1p[tup.n1 * P + tup.p];
      const s2 = this.qPn2[tup.p * N + tup.n2];
      const s3 = this.qAn[tup.a * N + tup.n2];
      return this._classifyScores(5, s1, s2, s3);
    }
    throw new RangeError(`Invalid template: ${t}`);
  }

  _classifyScores(tmpl, s1, s2, s3) {
    if (s1 === 0 || s2 === 0 || s3 === 0) {
      return { tier: 4, inCore: true, validCore: false, score: 0, s1, s2, s3 };
    }
    const score = s1 + s2 + s3;
    const i = tmpl - 1;
    const tier = score >= this.t1Thresh[i] ? 1 : score >= this.t2Thresh[i] ? 2 : 3;
    return { tier, inCore: true, validCore: true, score, s1, s2, s3 };
  }

  packTuple(tup) {
    const t = tup.template;
    const cls = this.classifyTuple(tup);

    if (cls.inCore && cls.validCore) {
      const seg = this.segByKey.get(`T${cls.tier}_M${t}`);
      let local;
      if (t === 1) local = seg.engine.pack(tup.v, tup.n2, tup.n1, tup.a, cls.s2, cls.s1, cls.s3);
      else if (t === 2) local = seg.engine.pack(tup.v, tup.n1, tup.n2, tup.a, cls.s2, cls.s3, cls.s1);
      else if (t === 3) local = seg.engine.pack(tup.a1, tup.a2, tup.n, tup.vi, cls.s1, cls.s2, cls.s3);
      else if (t === 4) local = seg.engine.pack(tup.p, tup.n1, tup.n2, tup.a, cls.s2, cls.s3, cls.s1);
      else local = seg.engine.pack(tup.p, tup.n2, tup.n1, tup.a, cls.s2, cls.s1, cls.s3);

      const offset = seg.start + local;
      return {
        tier: cls.tier,
        offset,
        phraseId: this.tierOffsetToPhraseId(cls.tier, offset),
        box: seg.key,
      };
    }

    if (cls.inCore) {
      const seg = this.segByKey.get(`T4_REJ_M${t}`);
      let local;
      if (t === 1) local = seg.engine.pack(tup.v, tup.n2, tup.n1, tup.a, cls.s2, cls.s1, cls.s3);
      else if (t === 2) local = seg.engine.pack(tup.v, tup.n1, tup.n2, tup.a, cls.s2, cls.s3, cls.s1);
      else if (t === 3) local = seg.engine.pack(tup.a1, tup.a2, tup.n, tup.vi, cls.s1, cls.s2, cls.s3);
      else if (t === 4) local = seg.engine.pack(tup.p, tup.n1, tup.n2, tup.a, cls.s2, cls.s3, cls.s1);
      else local = seg.engine.pack(tup.p, tup.n2, tup.n1, tup.a, cls.s2, cls.s1, cls.s3);

      const offset = seg.start + local;
      return { tier: 4, offset, phraseId: this.tierOffsetToPhraseId(4, offset), box: seg.key };
    }

    // Tier 4 Outer Box
    let d0, d1, n1, n2;
    if (t === 1 || t === 2) { d0 = tup.a; d1 = tup.v; n1 = tup.n1; n2 = tup.n2; }
    else if (t === 3) { d0 = tup.a1; d1 = tup.a2; n1 = tup.n; n2 = tup.vi; }
    else { d0 = tup.a; d1 = tup.p; n1 = tup.n1; n2 = tup.n2; }

    for (const box of this.outerBoxesByTmpl[t]) {
      if (
        d0 >= box.d00 && d0 < box.d01 &&
        d1 >= box.d10 && d1 < box.d11 &&
        n1 >= box.n10 && n1 < box.n11 &&
        n2 >= box.n20 && n2 < box.n21
      ) {
        const seg = this.segByKey.get(`T4_${box.name}`);
        const offset = seg.start + packOuterBox(box, d0, d1, n1, n2);
        return { tier: 4, offset, phraseId: this.tierOffsetToPhraseId(4, offset), box: seg.key };
      }
    }
    throw new Error(`Tuple outside all boxes: ${JSON.stringify(tup)}`);
  }

  unpackTierOffset(tier, offset) {
    const off = typeof offset === 'bigint' ? offset : BigInt(offset);
    const segs = this.tierSegments[tier];
    if (!segs) throw new RangeError(`Invalid tier: ${tier}`);
    let seg = null;
    for (let i = 0; i < segs.length; i++) {
      if (off < segs[i].end) {
        seg = segs[i];
        break;
      }
    }
    if (!seg) throw new RangeError(`Offset ${off} out of range for Tier ${tier}`);

    const local = off - seg.start;
    const t = seg.template;

    if (seg.kind === 'band' || seg.kind === 'reject') {
      const u = seg.engine.unpack(local);
      if (t === 1) return { template: 1, n1: u.freeNode, v: u.m, a: u.adj, n2: u.anc, tier, box: seg.key };
      if (t === 2) return { template: 2, a: u.adj, n1: u.anc, v: u.m, n2: u.freeNode, tier, box: seg.key };
      if (t === 3) return { template: 3, a1: u.a1, a2: u.a2, n: u.n, vi: u.vi, tier, box: seg.key };
      if (t === 4) return { template: 4, a: u.adj, n1: u.anc, p: u.m, n2: u.freeNode, tier, box: seg.key };
      return { template: 5, n1: u.freeNode, p: u.m, a: u.adj, n2: u.anc, tier, box: seg.key };
    }

    const u = unpackOuterBox(seg.box, local);
    if (t === 1) return { template: 1, n1: u.n1, v: u.d1, a: u.d0, n2: u.n2, tier, box: seg.key };
    if (t === 2) return { template: 2, a: u.d0, n1: u.n1, v: u.d1, n2: u.n2, tier, box: seg.key };
    if (t === 3) return { template: 3, a1: u.d0, a2: u.d1, n: u.n1, vi: u.n2, tier, box: seg.key };
    if (t === 4) return { template: 4, a: u.d0, n1: u.n1, p: u.d1, n2: u.n2, tier, box: seg.key };
    return { template: 5, n1: u.n1, p: u.d1, a: u.d0, n2: u.n2, tier, box: seg.key };
  }

  unpackPhraseId(phraseId) {
    const { tier, offset } = this.phraseIdToTierOffset(phraseId);
    return this.unpackTierOffset(tier, offset);
  }
}

// Backwards-compatible export alias
export { NeuralStorybookPacker as NeuralFourTemplatePacker };
