/**
 * End-to-End 4-Word Geo-Addressing Codec (Stages 1–4 + Genesis Overrides)
 * Pure ES module (zero deps) — runs identically in Node.js and modern browsers.
 */

import {
  gridIdToBbox,
  latLonToRowCol,
  rowColToBbox,
  rowColToGridId,
} from './grid.js';
import { FeistelPermuter } from './feistel.js';
import { GenesisOverrideTable } from './overrides.js';
import {
  packTuple,
  tierOffsetToPhraseId,
  unpackPhraseId,
  unpackTierOffset,
} from './packer.js';

export const TIER_NAMES = {
  1: 'Tier 1 · Habited',
  2: 'Tier 2 · Non-inhabited',
};

export class FourWordsCodec {
  /**
   * @param {{
   *   adjs: string[],
   *   nouns: string[],
   *   verbs: string[],
   *   mask: import('./mask.js').TierMask,
   *   permuter?: FeistelPermuter,
   *   overrides?: GenesisOverrideTable,
   * }} config
   */
  constructor({ adjs, nouns, verbs, mask, permuter, overrides }) {
    if (adjs.length !== 750) throw new Error(`Expected 750 adjs, got ${adjs.length}`);
    if (nouns.length !== 8500) throw new Error(`Expected 8500 nouns, got ${nouns.length}`);
    if (verbs.length !== 600) throw new Error(`Expected 600 verbs, got ${verbs.length}`);

    this.adjs = adjs;
    this.nouns = nouns;
    this.verbs = verbs;
    this.mask = mask;
    this.permuter = permuter ?? new FeistelPermuter();
    this.overrides = overrides ?? new GenesisOverrideTable();

    this.adjIndex = new Map();
    adjs.forEach((w, i) => this.adjIndex.set(w, i));
    this.nounIndex = new Map();
    nouns.forEach((w, i) => this.nounIndex.set(w, i));
    this.verbIndex = new Map();
    verbs.forEach((w, i) => this.verbIndex.set(w, i));
  }

  // Canonical 4words mini-sentence order: Noun 1 + Verb(-ed) + Adjective + Noun 2
  tupleToWords(a, n1, v, n2) {
    return [this.nouns[n1], this.verbs[v], this.adjs[a], this.nouns[n2]];
  }

  /**
   * Encode BigInt gridId -> full address record (without recomputing bbox unless desired).
   */
  encodeGridId(gridId, includeBbox = true) {
    const gid = typeof gridId === 'bigint' ? gridId : BigInt(gridId);
    const overridePid = this.overrides.lookupByGridId(gid);

    let a, n1, v, n2, box, tier, phraseId, tierLocalIdx, overridden;
    if (overridePid !== null) {
      const unpacked = unpackPhraseId(overridePid);
      ({ a, n1, v, n2, box, tier } = unpacked);
      phraseId = overridePid;
      tierLocalIdx = null;
      overridden = true;
    } else {
      const tierInfo = this.mask.gridIdToTier(gid);
      tier = tierInfo.tier;
      tierLocalIdx = tierInfo.tierLocalIdx;
      const offset = this.permuter.scramble(tier, tierLocalIdx);
      phraseId = tierOffsetToPhraseId(tier, offset);
      ({ a, n1, v, n2, box } = unpackTierOffset(tier, offset));
      overridden = false;
    }

    const words = this.tupleToWords(a, n1, v, n2);
    const result = {
      phrase: words.join(' '),
      words,
      indices: { a, n1, v, n2 },
      tier,
      tierName: TIER_NAMES[tier],
      box,
      gridId: gid,
      phraseId,
      tierLocalIdx,
      overridden,
    };
    if (includeBbox) {
      result.bbox = gridIdToBbox(gid);
    }
    return result;
  }

  /**
   * Encode WGS84 (lat, lon) -> full 4-word address record including 4m x 4m bbox.
   */
  encode(lat, lon) {
    const { row, col } = latLonToRowCol(lat, lon);
    const gridId = rowColToGridId(row, col);
    const res = this.encodeGridId(gridId, false);
    res.bbox = rowColToBbox(row, col);
    return res;
  }

  /**
   * Decode word indices (a, n1, v, n2) -> full address record | null (if retired or unmapped surplus).
   */
  decodeTuple(a, n1, v, n2, { allowSurplus = false } = {}) {
    if (n1 === n2) return null;
    const { tier, offset, phraseId, box } = packTuple(a, n1, v, n2);
    const words = this.tupleToWords(a, n1, v, n2);

    // 1. Check Genesis Override Table first
    const overrideGid = this.overrides.lookupByPhraseId(phraseId);
    if (overrideGid !== null) {
      return {
        phrase: words.join(' '),
        words,
        indices: { a, n1, v, n2 },
        tier,
        tierName: TIER_NAMES[tier],
        box,
        gridId: overrideGid,
        phraseId,
        tierLocalIdx: null,
        overridden: true,
        isSurplus: false,
        bbox: gridIdToBbox(overrideGid),
      };
    }

    // 2. Reject retired original phrases from Case A Surplus Pool pins
    if (this.overrides.isRetired(phraseId)) {
      return null;
    }

    // 3. Standard inverse Feistel -> TierMask select
    const tierLocalIdx = this.permuter.unscramble(tier, offset);
    const tierTotal = this.mask.tierTotals[tier];
    if (tierLocalIdx >= tierTotal) {
      if (!allowSurplus) return null;
      return {
        phrase: words.join(' '),
        words,
        indices: { a, n1, v, n2 },
        tier,
        tierName: TIER_NAMES[tier],
        box,
        gridId: null,
        phraseId,
        tierLocalIdx,
        overridden: false,
        isSurplus: true,
        bbox: null,
      };
    }

    const gridId = this.mask.tierToGridId(tier, tierLocalIdx);
    return {
      phrase: words.join(' '),
      words,
      indices: { a, n1, v, n2 },
      tier,
      tierName: TIER_NAMES[tier],
      box,
      gridId,
      phraseId,
      tierLocalIdx,
      overridden: false,
      isSurplus: false,
      bbox: gridIdToBbox(gridId),
    };
  }

  /**
   * Strict decode of a 4-word phrase string (any non-alpha delimiter allowed).
   */
  decode(phrase, opts = {}) {
    const tokens = String(phrase)
      .toLowerCase()
      .trim()
      .split(/[^a-z]+/)
      .filter(Boolean);
    if (tokens.length !== 4) return null;
    const n1 = this.nounIndex.get(tokens[0]);
    const v = this.verbIndex.get(tokens[1]);
    const a = this.adjIndex.get(tokens[2]);
    const n2 = this.nounIndex.get(tokens[3]);
    if (a === undefined || n1 === undefined || v === undefined || n2 === undefined) {
      return null;
    }
    return this.decodeTuple(a, n1, v, n2, opts);
  }

  /**
   * Pick a random mapped 4m cell in the given tier (1, 2, or 3).
   */
  randomInTier(tier) {
    const total = this.mask.tierTotals[tier];
    if (!total) throw new RangeError(`Invalid tier: ${tier}`);
    const hi = BigInt(Math.floor(Math.random() * 0x1000000));
    const lo = BigInt(Math.floor(Math.random() * 0x1000000));
    const idx = ((hi << 24n) | lo) % total;
    const gridId = this.mask.tierToGridId(tier, idx);
    return this.encodeGridId(gridId, true);
  }
}
