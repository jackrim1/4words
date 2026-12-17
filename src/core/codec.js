/**
 * End-to-End 4-Word Geo-Addressing Codec v0.2 (Stages 1–4 + 3-Tier C1 + 4-Template Neural DP + Overrides)
 *
 * Strictly POS-disjoint 4-Template Architecture (Option B):
 *   Template 1 (SVO-Adj)     : N1 + V_tr + Adj + N2          (e.g. fox.found.warm.cabin)
 *   Template 2 (SVO-Adv)     : N1 + Adv(-ly) + V_tr + N2     (e.g. otter.neatly.built.raft)
 *   Template 3 (Royal-Intr)  : Adj1 + Adj2 + N + V_intr      (e.g. warm.amber.candle.glowed)
 *   Template 4 (Spatial-Prep): Adj + N1 + Prep + N2          (e.g. copper.teapot.under.bridge)
 *
 * 3-Tier Populated/Visited Earth Mask (C1):
 *   Tier 1: Tier 1A · Populated & Visited (<= 30 km + Urban)
 *   Tier 2: Tier 1B · Rural Habited       (30..75 km)
 *   Tier 3: Tier 2  · Wilderness & Oceans
 *
 * Pure ES module (zero deps) — runs identically in Node.js 22+ and modern browsers.
 */

import {
  gridIdToBbox,
  latLonToRowCol,
  rowColToBbox,
  rowColToGridId,
} from './grid.js';
import { DEFAULT_GENESIS_SEED, FeistelPermuter } from './feistel.js';
import { GenesisOverrideTable } from './overrides.js';

export const TIER_NAMES = {
  1: 'Tier 1A · Populated & Visited',
  2: 'Tier 1B · Rural Habited',
  3: 'Tier 2 · Wilderness & Oceans',
};

export const TEMPLATE_NAMES = {
  1: 'SVO-Adj',
  2: 'SVO-Adv',
  3: 'Royal-Intr',
  4: 'Spatial-Prep',
};

/**
 * Parse `phonemes.tsv` (`word\tPH1 PH2 ...`) into Map<string, string[]>.
 */
export function parsePhonemesTsv(tsvText) {
  const map = new Map();
  if (!tsvText) return map;
  const lines = String(tsvText).split('\n');
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].trim();
    if (!line) continue;
    const tab = line.indexOf('\t');
    if (tab <= 0) continue;
    const word = line.slice(0, tab);
    const phones = line.slice(tab + 1).trim().split(/\s+/);
    map.set(word, phones);
  }
  return map;
}

export class FourWordsCodec {
  /**
   * @param {{
   *   preps: string[],
   *   advs: string[],
   *   adjs: string[],
   *   verbs: string[],
   *   verbsIntr: string[],
   *   nouns: string[],
   *   mask: import('./mask.js').TierMask,
   *   packer: import('./packer.js').NeuralFourTemplatePacker,
   *   phonemes?: Map<string, string[]> | string | null,
   *   permuter?: FeistelPermuter,
   *   overrides?: GenesisOverrideTable,
   * }} config
   */
  constructor({
    preps,
    advs,
    adjs,
    verbs,
    verbsIntr,
    nouns,
    mask,
    packer,
    phonemes = null,
    permuter = null,
    overrides = null,
  }) {
    if (!packer) throw new Error('FourWordsCodec v0.2 requires a NeuralFourTemplatePacker instance');
    if (preps.length !== packer.prepCnt) throw new Error(`Expected ${packer.prepCnt} preps, got ${preps.length}`);
    if (advs.length !== packer.advCnt) throw new Error(`Expected ${packer.advCnt} advs, got ${advs.length}`);
    if (adjs.length !== packer.aTotal) throw new Error(`Expected ${packer.aTotal} adjs, got ${adjs.length}`);
    if (verbs.length !== packer.vTotal) throw new Error(`Expected ${packer.vTotal} verbs, got ${verbs.length}`);
    if (verbsIntr.length !== packer.viCnt) throw new Error(`Expected ${packer.viCnt} verbsIntr, got ${verbsIntr.length}`);
    if (nouns.length !== packer.nTotal) throw new Error(`Expected ${packer.nTotal} nouns, got ${nouns.length}`);

    this.preps = preps;
    this.advs = advs;
    this.adjs = adjs;
    this.verbs = verbs;
    this.verbsIntr = verbsIntr;
    this.nouns = nouns;
    this.mask = mask;
    this.packer = packer;
    this.overrides = overrides ?? new GenesisOverrideTable();

    this.permuter = permuter ?? new FeistelPermuter(DEFAULT_GENESIS_SEED, packer.tierCapacities);
    if (!this.permuter.tierCapacity[1]) {
      this.permuter.setTierCapacities(packer.tierCapacities);
    }

    // Disjoint slot lookup maps
    this.prepIndex = new Map();
    preps.forEach((w, i) => this.prepIndex.set(w, i));
    this.advIndex = new Map();
    advs.forEach((w, i) => this.advIndex.set(w, i));
    this.adjIndex = new Map();
    adjs.forEach((w, i) => this.adjIndex.set(w, i));
    this.verbIndex = new Map();
    verbs.forEach((w, i) => this.verbIndex.set(w, i));
    this.verbIntrIndex = new Map();
    verbsIntr.forEach((w, i) => this.verbIntrIndex.set(w, i));
    this.nounIndex = new Map();
    nouns.forEach((w, i) => this.nounIndex.set(w, i));

    // Optional CMUdict phonetic lookup for Stage 5 1-phoneme speech recovery
    this.phonemes =
      phonemes instanceof Map
        ? phonemes
        : typeof phonemes === 'string'
          ? parsePhonemesTsv(phonemes)
          : new Map();

    // Pre-indexed parallel phoneme arrays per slot (null when absent from CMUdict)
    this.slotPhones = {
      prep: preps.map((w) => this.phonemes.get(w) ?? null),
      adv: advs.map((w) => this.phonemes.get(w) ?? null),
      adj: adjs.map((w) => this.phonemes.get(w) ?? null),
      verb: verbs.map((w) => this.phonemes.get(w) ?? null),
      verbIntr: verbsIntr.map((w) => this.phonemes.get(w) ?? null),
      noun: nouns.map((w) => this.phonemes.get(w) ?? null),
    };
  }

  /**
   * Classify a single lowercase word token into its unique disjoint POS slot.
   */
  classifyToken(tok) {
    let idx = this.prepIndex.get(tok);
    if (idx !== undefined) return { tok, slot: 'prep', idx };
    idx = this.advIndex.get(tok);
    if (idx !== undefined) return { tok, slot: 'adv', idx };
    idx = this.adjIndex.get(tok);
    if (idx !== undefined) return { tok, slot: 'adj', idx };
    idx = this.verbIndex.get(tok);
    if (idx !== undefined) return { tok, slot: 'verb', idx };
    idx = this.verbIntrIndex.get(tok);
    if (idx !== undefined) return { tok, slot: 'verbIntr', idx };
    idx = this.nounIndex.get(tok);
    if (idx !== undefined) return { tok, slot: 'noun', idx };
    return { tok, slot: null, idx: -1 };
  }

  /**
   * Convert a 4-template tuple to its canonical 4-word English phrase array.
   */
  tupleToWords(tup) {
    const t = tup.template;
    if (t === 1) return [this.nouns[tup.n1], this.verbs[tup.v], this.adjs[tup.a], this.nouns[tup.n2]];
    if (t === 2) return [this.nouns[tup.n1], this.advs[tup.adv], this.verbs[tup.v], this.nouns[tup.n2]];
    if (t === 3) return [this.adjs[tup.a1], this.adjs[tup.a2], this.nouns[tup.n], this.verbsIntr[tup.vi]];
    if (t === 4) return [this.adjs[tup.a], this.nouns[tup.n1], this.preps[tup.p], this.nouns[tup.n2]];
    throw new RangeError(`Invalid template: ${t}`);
  }

  /**
   * Extract clean serializable indices object from unpacked tuple.
   */
  _extractIndices(tup) {
    if (tup.template === 1) return { template: 1, n1: tup.n1, v: tup.v, a: tup.a, n2: tup.n2 };
    if (tup.template === 2) return { template: 2, n1: tup.n1, adv: tup.adv, v: tup.v, n2: tup.n2 };
    if (tup.template === 3) return { template: 3, a1: tup.a1, a2: tup.a2, n: tup.n, vi: tup.vi };
    if (tup.template === 4) return { template: 4, a: tup.a, n1: tup.n1, p: tup.p, n2: tup.n2 };
    throw new RangeError(`Invalid template: ${tup.template}`);
  }

  /**
   * Encode BigInt gridId -> full address record (without recomputing bbox unless desired).
   */
  encodeGridId(gridId, includeBbox = true) {
    const gid = typeof gridId === 'bigint' ? gridId : BigInt(gridId);
    const overridePid = this.overrides.lookupByGridId(gid);

    let unpacked, tier, phraseId, tierLocalIdx, overridden;
    if (overridePid !== null) {
      unpacked = this.packer.unpackPhraseId(overridePid);
      tier = unpacked.tier;
      phraseId = overridePid;
      tierLocalIdx = null;
      overridden = true;
    } else {
      const tierInfo = this.mask.gridIdToTier(gid);
      tier = tierInfo.tier;
      tierLocalIdx = tierInfo.tierLocalIdx;
      const offset = this.permuter.scramble(tier, tierLocalIdx);
      phraseId = this.packer.tierOffsetToPhraseId(tier, offset);
      unpacked = this.packer.unpackTierOffset(tier, offset);
      overridden = false;
    }

    const words = this.tupleToWords(unpacked);
    const result = {
      phrase: words.join(' '),
      words,
      template: unpacked.template,
      templateName: TEMPLATE_NAMES[unpacked.template],
      indices: this._extractIndices(unpacked),
      tier,
      tierName: TIER_NAMES[tier],
      box: unpacked.box,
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
   * Decode a 4-template tuple object -> full address record | null (if invalid, retired, or unmapped surplus).
   */
  decodeTuple(tup, { allowSurplus = false } = {}) {
    if (!tup || typeof tup !== 'object') return null;
    const t = tup.template;
    if (t === 1 || t === 2 || t === 4) {
      if (tup.n1 === tup.n2) return null;
    } else if (t === 3) {
      if (tup.a1 < 0 || tup.a1 >= this.packer.aR1) return null;
      if (tup.a2 < this.packer.aR1 || tup.a2 >= this.packer.aTotal) return null;
    } else {
      return null;
    }

    let packed;
    try {
      packed = this.packer.packTuple(tup);
    } catch {
      return null;
    }
    const { tier, offset, phraseId, box } = packed;
    const words = this.tupleToWords(tup);
    const indices = this._extractIndices(tup);

    // 1. Check Genesis Override Table first
    const overrideGid = this.overrides.lookupByPhraseId(phraseId);
    if (overrideGid !== null) {
      return {
        phrase: words.join(' '),
        words,
        template: t,
        templateName: TEMPLATE_NAMES[t],
        indices,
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
        template: t,
        templateName: TEMPLATE_NAMES[t],
        indices,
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
      template: t,
      templateName: TEMPLATE_NAMES[t],
      indices,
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
   * Strict canonical decode of a 4-word phrase string across all 4 POS-disjoint templates.
   */
  decode(phrase, opts = {}) {
    const tokens = String(phrase)
      .toLowerCase()
      .trim()
      .split(/[^a-z]+/)
      .filter(Boolean);
    if (tokens.length !== 4) return null;

    const c = tokens.map((tok) => this.classifyToken(tok));
    // T1: N1 + V_tr + Adj + N2
    if (c[0].slot === 'noun' && c[1].slot === 'verb' && c[2].slot === 'adj' && c[3].slot === 'noun') {
      return this.decodeTuple({ template: 1, n1: c[0].idx, v: c[1].idx, a: c[2].idx, n2: c[3].idx }, opts);
    }
    // T2: N1 + Adv + V_tr + N2
    if (c[0].slot === 'noun' && c[1].slot === 'adv' && c[2].slot === 'verb' && c[3].slot === 'noun') {
      return this.decodeTuple({ template: 2, n1: c[0].idx, adv: c[1].idx, v: c[2].idx, n2: c[3].idx }, opts);
    }
    // T3: Adj1(R1) + Adj2(R2/T3) + N + V_intr
    if (c[0].slot === 'adj' && c[1].slot === 'adj' && c[2].slot === 'noun' && c[3].slot === 'verbIntr') {
      return this.decodeTuple({ template: 3, a1: c[0].idx, a2: c[1].idx, n: c[2].idx, vi: c[3].idx }, opts);
    }
    // T4: Adj + N1 + Prep + N2
    if (c[0].slot === 'adj' && c[1].slot === 'noun' && c[2].slot === 'prep' && c[3].slot === 'noun') {
      return this.decodeTuple({ template: 4, a: c[0].idx, n1: c[1].idx, p: c[2].idx, n2: c[3].idx }, opts);
    }
    return null;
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
