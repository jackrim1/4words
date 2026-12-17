/**
 * Stage 4: Exact 0-KB Top-Score Simplex + Typed-Grammar Disjoint Packing (Habited vs. Non-inhabited)
 *
 * Guarantees N1 != N2 mathematically across all 32,508,675,000,000 phrases while:
 *   1. Enforcing zero-clash Light Option A Typed Grammar on Habited Earth (Tier 1, <= 75 km):
 *      - Animate-only verbs (guessed, wanted, loved, baked...) only pair with Animate N1 [0..350)
 *      - Animate-mood adjectives (sleepy, brave, happy...) only pair with Animate N2 [0..350)
 *      - Food-taste adjectives (spicy, crispy, tasty...) only pair with Food/Plant N2 [350..690)
 *   2. Filling Habited with the Top 3,863,539,638,880 highest-scoring 4-word phrases via a
 *      0-KB 4D Merit-Score Simplex (`s(n1) + s(v) + s(a) + s(n2) + animBonus >= 19`),
 *      capped strictly at nouns [0..6000) so deep-ocean words never leak into Habited and
 *      4 mediocre/long words never appear together in Habited.
 *   3. Assigning Tier 2 (Non-inhabited) the exact disjoint complement (28,645,135,361,120 phrases).
 */

export const A_UNIV_END = 552;
export const A_MOOD_END = 675;
export const A_HAB_END = 700;
export const NUM_TOTAL_ADJ = 750n;
export const NUM_HABITED_ADJ = BigInt(A_HAB_END);
export const NUM_EXTRA_ADJ = NUM_TOTAL_ADJ - NUM_HABITED_ADJ;

export const V_GEN_END = 366;
export const V_HAB_END = 520;
export const NUM_VERBS = 600n;
export const NUM_HABITED_VERBS = BigInt(V_HAB_END);
export const NUM_EXTRA_VERBS = NUM_VERBS - NUM_HABITED_VERBS;

export const N_ANIM_END = 350;
export const N_FOOD_END = 690;
export const N_HAB_END = 4250;
export const N_SIMPLEX_MAX = 6000;
export const NUM_TOTAL_NOUNS = 8500n;
export const NUM_HABITED_NOUNS = BigInt(N_HAB_END);
export const NUM_EXTRA_NOUNS = NUM_TOTAL_NOUNS - NUM_HABITED_NOUNS;

// Backwards-compatible aliases
export const NUM_LAND_NOUNS = NUM_HABITED_NOUNS;
export const NUM_OCEAN_NOUNS = NUM_EXTRA_NOUNS;

export const SIMPLEX_THRESHOLD = 19;

// 0-KB Merit-Score Bands derived purely from rank position inside each semantic block
export const N_BANDS = [
  { id: 0,  tag: 'Anim',  lo: 0,    hi: 100,  score: 10 },
  { id: 1,  tag: 'Anim',  lo: 100,  hi: 220,  score: 8 },
  { id: 2,  tag: 'Anim',  lo: 220,  hi: 350,  score: 6 },
  { id: 3,  tag: 'Food',  lo: 350,  hi: 460,  score: 8 },
  { id: 4,  tag: 'Food',  lo: 460,  hi: 575,  score: 6 },
  { id: 5,  tag: 'Food',  lo: 575,  hi: 690,  score: 4 },
  { id: 6,  tag: 'Other', lo: 690,  hi: 1290, score: 8 },
  { id: 7,  tag: 'Other', lo: 1290, hi: 2190, score: 6 },
  { id: 8,  tag: 'Other', lo: 2190, hi: 3250, score: 4 },
  { id: 9,  tag: 'Other', lo: 3250, hi: 4250, score: 2 },
  { id: 10, tag: 'Extra', lo: 4250, hi: 5050, score: 1 },
  { id: 11, tag: 'Extra', lo: 5050, hi: 6000, score: 0 },
  { id: 12, tag: 'Deep',  lo: 6000, hi: 8500, score: -99 },
];

export const V_BANDS = [
  { id: 0, tag: 'VGen',  lo: 0,   hi: 90,  score: 9 },
  { id: 1, tag: 'VGen',  lo: 90,  hi: 210, score: 6 },
  { id: 2, tag: 'VGen',  lo: 210, hi: 366, score: 3 },
  { id: 3, tag: 'VSent', lo: 366, hi: 440, score: 9 },
  { id: 4, tag: 'VSent', lo: 440, hi: 520, score: 6 },
  { id: 5, tag: 'T2V',   lo: 520, hi: 600, score: -99 },
];

export const A_BANDS = [
  { id: 0, tag: 'AUniv',  lo: 0,   hi: 110, score: 9 },
  { id: 1, tag: 'AUniv',  lo: 110, hi: 250, score: 7 },
  { id: 2, tag: 'AUniv',  lo: 250, hi: 400, score: 5 },
  { id: 3, tag: 'AUniv',  lo: 400, hi: 552, score: 3 },
  { id: 4, tag: 'AMood',  lo: 552, hi: 610, score: 8 },
  { id: 5, tag: 'AMood',  lo: 610, hi: 675, score: 5 },
  { id: 6, tag: 'ATaste', lo: 675, hi: 700, score: 7 },
  { id: 7, tag: 'T2A',    lo: 700, hi: 750, score: -99 },
];

// O(1) index -> bandId lookup tables (~9.8 KB RAM, 0 bytes downloaded)
const N_TO_BAND = new Uint8Array(8500);
for (const b of N_BANDS) N_TO_BAND.fill(b.id, b.lo, b.hi);

const V_TO_BAND = new Uint8Array(600);
for (const b of V_BANDS) V_TO_BAND.fill(b.id, b.lo, b.hi);

const A_TO_BAND = new Uint8Array(750);
for (const b of A_BANDS) A_TO_BAND.fill(b.id, b.lo, b.hi);

function p1TypedOk(nTag, vTag) {
  if (nTag === 'Deep' || vTag === 'T2V') return false;
  return nTag === 'Anim' ? (vTag === 'VGen' || vTag === 'VSent') : vTag === 'VGen';
}

function p2TypedOk(aTag, nTag) {
  if (aTag === 'T2A' || nTag === 'Deep') return false;
  if (aTag === 'AUniv') return true;
  if (aTag === 'AMood') return nTag === 'Anim';
  if (aTag === 'ATaste') return nTag === 'Food';
  return false;
}

function isBandTupleHabited(n1b, vb, ab, n2b) {
  if (!p1TypedOk(n1b.tag, vb.tag) || !p2TypedOk(ab.tag, n2b.tag)) return false;
  const animBonus = n1b.tag === 'Anim' ? 2 : 0;
  return n1b.score + vb.score + ab.score + n2b.score + animBonus >= SIMPLEX_THRESHOLD;
}

/**
 * Exact predicate: returns true iff (a, n1, v, n2) belongs to Tier 1 (Habited Top-Score Simplex).
 */
export function isHabitedSimplexValid({ a, n1, v, n2 }) {
  return isBandTupleHabited(
    N_BANDS[N_TO_BAND[n1]],
    V_BANDS[V_TO_BAND[v]],
    A_BANDS[A_TO_BAND[a]],
    N_BANDS[N_TO_BAND[n2]]
  );
}

function makeBox(name, tier, n1b, vb, ab, n2b) {
  const n10 = n1b.lo;
  const n11 = n1b.hi;
  const v0 = vb.lo;
  const v1 = vb.hi;
  const a0 = ab.lo;
  const a1 = ab.hi;
  const n20 = n2b.lo;
  const n21 = n2b.hi;

  const aCnt = BigInt(a1 - a0);
  const vCnt = BigInt(v1 - v0);
  const n1Cnt = BigInt(n11 - n10);
  const n2Cnt = BigInt(n21 - n20);

  const ov0 = Math.max(n10, n20);
  const ov1 = Math.min(n11, n21);
  const hasOv = ov1 > ov0;
  const preCnt = hasOv ? BigInt(ov0 - n10) : n1Cnt;
  const ovCnt = hasOv ? BigInt(ov1 - ov0) : 0n;
  const postCnt = hasOv ? BigInt(n11 - ov1) : 0n;

  const prePairs = preCnt * n2Cnt;
  const ovPairs = ovCnt * (n2Cnt - 1n);
  const postPairs = postCnt * n2Cnt;
  const nnPairs = prePairs + ovPairs + postPairs;
  const size = aCnt * vCnt * nnPairs;

  return {
    name,
    tier,
    a0, a1, n10, n11, v0, v1, n20, n21,
    aCnt, vCnt, n1Cnt, n2Cnt,
    hasOv, ov0, ov1, ovCnt,
    prePairs, ovPairs, nnPairs,
    size,
    start: 0n,
    end: 0n,
  };
}

// Build exact 8,112-box partition (13 x 6 x 8 x 13) + O(1) flat lookup grid (~1.5 ms startup)
const NB = N_BANDS.length;
const VB = V_BANDS.length;
const AB = A_BANDS.length;
const BOX_FLAT_GRID = new Array(NB * VB * AB * NB);
const TIER_1_BOXES = [];
const TIER_2_BOXES = [];

let hCount = 0;
let uCount = 0;
for (let i1 = 0; i1 < NB; i1++) {
  const n1b = N_BANDS[i1];
  for (let iv = 0; iv < VB; iv++) {
    const vb = V_BANDS[iv];
    for (let ia = 0; ia < AB; ia++) {
      const ab = A_BANDS[ia];
      const baseKey = ((i1 * VB + iv) * AB + ia) * NB;
      for (let i2 = 0; i2 < NB; i2++) {
        const n2b = N_BANDS[i2];
        const isHab = isBandTupleHabited(n1b, vb, ab, n2b);
        const tier = isHab ? 1 : 2;
        const name = isHab ? `H${++hCount}` : `U${++uCount}`;
        const box = makeBox(name, tier, n1b, vb, ab, n2b);
        BOX_FLAT_GRID[baseKey + i2] = box;
        if (isHab) {
          TIER_1_BOXES.push(box);
        } else {
          TIER_2_BOXES.push(box);
        }
      }
    }
  }
}

let t1Cursor = 0n;
for (const b of TIER_1_BOXES) {
  b.start = t1Cursor;
  t1Cursor += b.size;
  b.end = t1Cursor;
}

let t2Cursor = 0n;
for (const b of TIER_2_BOXES) {
  b.start = t2Cursor;
  t2Cursor += b.size;
  b.end = t2Cursor;
}

export const TIER_1_SIZE = t1Cursor; // 3,863,539,638,880n
export const TIER_2_SIZE = t2Cursor; // 28,645,135,361,120n
export const BOX_H_SIZE = TIER_1_SIZE;
export const BOX_L_SIZE = TIER_1_SIZE;

export const TIER_1_BASE = 0n;
export const TIER_2_BASE = TIER_1_SIZE;
export const TOTAL_PHRASES = TIER_1_SIZE + TIER_2_SIZE; // 32,508,675,000,000n

export const HABITED_BOXES = TIER_1_BOXES;
export const NON_HABITED_BOXES = TIER_2_BOXES;

function unpackFromBox(box, localOff) {
  const nnIdx = localOff % box.nnPairs;
  const q = localOff / box.nnPairs;
  const v = box.v0 + Number(q % box.vCnt);
  const a = box.a0 + Number(q / box.vCnt);

  let n1;
  let n2;
  if (nnIdx < box.prePairs) {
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
  return { a, n1, v, n2, box: box.name };
}

function packIntoBox(box, a, n1, v, n2) {
  let nnIdx;
  if (!box.hasOv || n1 < box.ov0) {
    nnIdx = BigInt(n1 - box.n10) * box.n2Cnt + BigInt(n2 - box.n20);
  } else if (n1 < box.ov1) {
    const adjN2 = n2 > n1 ? n2 - 1 : n2;
    nnIdx = box.prePairs + BigInt(n1 - box.ov0) * (box.n2Cnt - 1n) + BigInt(adjN2 - box.n20);
  } else {
    nnIdx = box.prePairs + box.ovPairs + BigInt(n1 - box.ov1) * box.n2Cnt + BigInt(n2 - box.n20);
  }
  return ((BigInt(a - box.a0) * box.vCnt + BigInt(v - box.v0)) * box.nnPairs) + nnIdx;
}

function findBoxByOffset(boxes, off) {
  let lo = 0;
  let hi = boxes.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const b = boxes[mid];
    if (off < b.start) {
      hi = mid - 1;
    } else if (off >= b.end) {
      lo = mid + 1;
    } else {
      return b;
    }
  }
  throw new RangeError(`Offset out of box range: ${off}`);
}

export function tierOffsetToPhraseId(tier, offset) {
  const off = typeof offset === 'bigint' ? offset : BigInt(offset);
  if (tier === 1) {
    if (off < 0n || off >= TIER_1_SIZE) throw new RangeError(`Tier 1 offset out of bounds: ${off}`);
    return TIER_1_BASE + off;
  }
  if (tier === 2) {
    if (off < 0n || off >= TIER_2_SIZE) throw new RangeError(`Tier 2 offset out of bounds: ${off}`);
    return TIER_2_BASE + off;
  }
  throw new RangeError(`Invalid tier: ${tier}`);
}

export function phraseIdToTierOffset(phraseId) {
  const pid = typeof phraseId === 'bigint' ? phraseId : BigInt(phraseId);
  if (pid < 0n || pid >= TOTAL_PHRASES) {
    throw new RangeError(`phraseId out of bounds: ${pid}`);
  }
  if (pid < TIER_2_BASE) {
    return { tier: 1, offset: pid };
  }
  return { tier: 2, offset: pid - TIER_2_BASE };
}

/**
 * Unpack (tier, tierPhraseOffset) -> { a, n1, v, n2, box }.
 */
export function unpackTierOffset(tier, tierPhraseOffset) {
  const off = typeof tierPhraseOffset === 'bigint' ? tierPhraseOffset : BigInt(tierPhraseOffset);
  if (tier === 1) {
    if (off < 0n || off >= TIER_1_SIZE) throw new RangeError(`Tier 1 offset out of bounds: ${off}`);
    const b = findBoxByOffset(TIER_1_BOXES, off);
    return unpackFromBox(b, off - b.start);
  }
  if (tier === 2) {
    if (off < 0n || off >= TIER_2_SIZE) throw new RangeError(`Tier 2 offset out of bounds: ${off}`);
    const b = findBoxByOffset(TIER_2_BOXES, off);
    return unpackFromBox(b, off - b.start);
  }
  throw new RangeError(`Invalid tier: ${tier}`);
}

export function unpackPhraseId(phraseId) {
  const { tier, offset } = phraseIdToTierOffset(phraseId);
  return { ...unpackTierOffset(tier, offset), tier, offset, phraseId: BigInt(phraseId) };
}

/**
 * Pack word indices (a, n1, v, n2) -> { tier, offset, phraseId, box }.
 */
export function packTuple(a, n1, v, n2) {
  if (a < 0 || a >= 750) throw new RangeError(`a out of bounds: ${a}`);
  if (n1 < 0 || n1 >= 8500) throw new RangeError(`n1 out of bounds: ${n1}`);
  if (v < 0 || v >= 600) throw new RangeError(`v out of bounds: ${v}`);
  if (n2 < 0 || n2 >= 8500) throw new RangeError(`n2 out of bounds: ${n2}`);
  if (n1 === n2) throw new RangeError(`Zero-repetition invariant violated: n1 == n2 == ${n1}`);

  const i1 = N_TO_BAND[n1];
  const iv = V_TO_BAND[v];
  const ia = A_TO_BAND[a];
  const i2 = N_TO_BAND[n2];
  const box = BOX_FLAT_GRID[((i1 * VB + iv) * AB + ia) * NB + i2];
  const offset = box.start + packIntoBox(box, a, n1, v, n2);
  const phraseId = box.tier === 1 ? TIER_1_BASE + offset : TIER_2_BASE + offset;
  return { tier: box.tier, offset, phraseId, box: box.name };
}
