/**
 * Stage 3: Format-Preserving Permutation (Unbalanced Cycle-Walking Feistel Network)
 * Uses 8 Feistel rounds with SipHash-2-4 keyed by GENESIS_SEED (Section 4 Stage 3).
 * Pure ES module (zero deps) — deterministic across Node.js and all browsers.
 */

export const TIER_CAPACITY = {
  1: 3_863_539_638_880n,  // Tier 1: Habited <= 75 km (0-KB Top-Score Simplex + Typed Grammar)
  2: 28_645_135_361_120n, // Tier 2: Non-inhabited (exact disjoint complement)
};

// Unbalanced Feistel bit splits: L + R = ceil(log2(M_t)), even # of rounds (8)
const TIER_BITS = {
  1: { lBits: 21n, rBits: 21n }, // b = 42, 2^42 = 4.398T >= 3.864T
  2: { lBits: 23n, rBits: 22n }, // b = 45, 2^45 = 35.184T >= 28.645T
};

export const FEISTEL_ROUNDS = 8;
export const DEFAULT_GENESIS_SEED = 'fourwords-v0.1-alpha-testnet-2026';

const MASK64 = 0xffffffffffffffffn;

function rotl64(x, b) {
  return ((x << b) | (x >> (64n - b))) & MASK64;
}

/**
 * Standard SipHash-2-4 over a single 64-bit word `msg` with 128-bit key (k0, k1).
 */
function sipHash24Word(k0, k1, msg) {
  let v0 = k0 ^ 0x736f6d6570736575n;
  let v1 = k1 ^ 0x646f72616e646f6dn;
  let v2 = k0 ^ 0x6c7967656e657261n;
  let v3 = k1 ^ 0x7465646279746573n;

  const sipRound = () => {
    v0 = (v0 + v1) & MASK64;
    v1 = rotl64(v1, 13n);
    v1 ^= v0;
    v0 = rotl64(v0, 32n);
    v2 = (v2 + v3) & MASK64;
    v3 = rotl64(v3, 16n);
    v3 ^= v2;
    v0 = (v0 + v3) & MASK64;
    v3 = rotl64(v3, 21n);
    v3 ^= v0;
    v2 = (v2 + v1) & MASK64;
    v1 = rotl64(v1, 17n);
    v1 ^= v2;
    v2 = rotl64(v2, 32n);
  };

  // Absorb 8-byte message block + length-encoded final block (len=8 -> 0x08 << 56)
  const m0 = msg & MASK64;
  v3 ^= m0;
  sipRound();
  sipRound();
  v0 ^= m0;

  const b = 8n << 56n;
  v3 ^= b;
  sipRound();
  sipRound();
  v0 ^= b;

  // Finalization (4 rounds)
  v2 ^= 0xffn;
  sipRound();
  sipRound();
  sipRound();
  sipRound();

  return (v0 ^ v1 ^ v2 ^ v3) & MASK64;
}

/**
 * Derive a deterministic 128-bit SipHash key (k0, k1) from an arbitrary ASCII/UTF-8 seed string.
 */
export function deriveSeedKeys(seedStr = DEFAULT_GENESIS_SEED) {
  const bytes = new TextEncoder().encode(seedStr);
  let k0 = 0x243f6a8885a308d3n;
  let k1 = 0x13198a2e03707344n;
  for (let i = 0; i < bytes.length; i++) {
    const b = BigInt(bytes[i]);
    k0 = sipHash24Word(k0, k1, (BigInt(i) << 8n) | b);
    k1 = sipHash24Word(k1, k0, (b << 32n) | BigInt(i ^ 0x5a));
  }
  return { k0, k1 };
}

function roundPrf(k0, k1, tier, roundIdx, rVal) {
  // Pack tier (4 bits) || round (4 bits) || rVal (up to 56 bits) into a 64-bit word
  const msg = (BigInt(tier) << 60n) | (BigInt(roundIdx) << 56n) | (rVal & 0x00ffffffffffffffn);
  return sipHash24Word(k0, k1, msg);
}

function feistelBlockEncrypt(k0, k1, tier, x) {
  const { lBits, rBits } = TIER_BITS[tier];
  const rMaskInit = (1n << rBits) - 1n;
  let L = x >> rBits;
  let R = x & rMaskInit;
  let wL = lBits;
  let wR = rBits;

  for (let i = 0; i < FEISTEL_ROUNDS; i++) {
    const maskL = (1n << wL) - 1n;
    const f = roundPrf(k0, k1, tier, i, R) & maskL;
    const nextL = R;
    const nextR = L ^ f;
    L = nextL;
    R = nextR;
    // Half widths swap each round; after 8 (even) rounds they return to (lBits, rBits)
    const tmp = wL;
    wL = wR;
    wR = tmp;
  }

  return (L << rBits) | R;
}

function feistelBlockDecrypt(k0, k1, tier, y) {
  const { lBits, rBits } = TIER_BITS[tier];
  const rMaskInit = (1n << rBits) - 1n;
  let L = y >> rBits;
  let R = y & rMaskInit;
  // After 8 (even) rounds, L has lBits and R has rBits
  let wL = lBits;
  let wR = rBits;

  for (let i = FEISTEL_ROUNDS - 1; i >= 0; i--) {
    // Undo the width swap from round i: before round i, left had wR and right had wL
    const prevWL = wR;
    const prevWR = wL;
    const maskPrevL = (1n << prevWL) - 1n;
    const prevR = L;
    const f = roundPrf(k0, k1, tier, i, prevR) & maskPrevL;
    const prevL = R ^ f;
    L = prevL;
    R = prevR;
    wL = prevWL;
    wR = prevWR;
  }

  return (L << rBits) | R;
}

export class FeistelPermuter {
  constructor(seedStr = DEFAULT_GENESIS_SEED) {
    this.seed = seedStr;
    const { k0, k1 } = deriveSeedKeys(seedStr);
    this.k0 = k0;
    this.k1 = k1;
  }

  /**
   * Format-preserving scramble: tierLocalIdx in [0, M_t) -> tierPhraseOffset in [0, M_t).
   */
  scramble(tier, tierLocalIdx) {
    const cap = TIER_CAPACITY[tier];
    if (cap === undefined) throw new RangeError(`Invalid tier: ${tier}`);
    let x = typeof tierLocalIdx === 'bigint' ? tierLocalIdx : BigInt(tierLocalIdx);
    if (x < 0n || x >= cap) {
      throw new RangeError(`tierLocalIdx ${x} out of bounds for Tier ${tier} (< ${cap})`);
    }
    do {
      x = feistelBlockEncrypt(this.k0, this.k1, tier, x);
    } while (x >= cap);
    return x;
  }

  /**
   * Exact inverse: tierPhraseOffset in [0, M_t) -> tierLocalIdx in [0, M_t).
   */
  unscramble(tier, tierPhraseOffset) {
    const cap = TIER_CAPACITY[tier];
    if (cap === undefined) throw new RangeError(`Invalid tier: ${tier}`);
    let y = typeof tierPhraseOffset === 'bigint' ? tierPhraseOffset : BigInt(tierPhraseOffset);
    if (y < 0n || y >= cap) {
      throw new RangeError(`tierPhraseOffset ${y} out of bounds for Tier ${tier} (< ${cap})`);
    }
    do {
      y = feistelBlockDecrypt(this.k0, this.k1, tier, y);
    } while (y >= cap);
    return y;
  }
}
