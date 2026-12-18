/**
 * End-to-End 4-Word Geo-Addressing Codec v0.3 (4-Tier Sharp 2km Mask + 5 Adverb-Free Storybook Templates)
 *
 * 5 Adverb-Free Storybook Templates (ZERO clunky -ly adverbs anywhere on Earth!):
 *   Template 1 (SVO-ObjAdj)  : N1 + V_tr + Adj + N2         (e.g. fox · found · warm · cabin)
 *   Template 2 (SubjAdj-SVO) : Adj + N1 + V_tr + N2         (e.g. golden · owl · watched · harbor)
 *   Template 3 (Royal-Intr)  : Adj1 + Adj2 + N + V_intr     (e.g. warm · amber · candle · glowed)
 *   Template 4 (Spatial-L)   : Adj + N1 + Prep + N2         (e.g. copper · lantern · under · bridge)
 *   Template 5 (Spatial-R)   : N1 + Prep + Adj + N2         (e.g. otter · beside · mossy · pond)
 *
 * 4-Tier Sharp 2 km Geography (FWMK v4, OSM-fused Kontur + NE 10m Urban + GeoNames + English-First):
 *   Tier 1: Prime Populated     (~83.3B cells — Ultra-Storybook Core, 0 inanimate verb subjects!)
 *   Tier 2: Global Urban/Towns  (~572.4B cells — Global cities, suburbs & towns)
 *   Tier 3: Rural Habited       (~1,291.6B cells — Inhabited countryside & villages)
 *   Tier 4: Wilderness & Oceans (~29,985.3B cells — Empty steppe, deserts, oceans)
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
  1: 'Tier 1 · Prime Populated',
  2: 'Tier 2 · Global Urban',
  3: 'Tier 3 · Rural Habited',
  4: 'Tier 4 · Wilderness & Oceans',
};

export const TEMPLATE_NAMES = {
  1: 'SVO-ObjAdj',
  2: 'SubjAdj-SVO',
  3: 'Royal-Intr',
  4: 'Spatial-L',
  5: 'Spatial-R',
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
  constructor({
    preps,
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
    if (!packer) throw new Error('FourWordsCodec v0.3 requires a NeuralStorybookPacker instance');
    if (preps.length !== packer.prepCnt) throw new Error(`Expected ${packer.prepCnt} preps, got ${preps.length}`);
    if (adjs.length !== packer.aTotal) throw new Error(`Expected ${packer.aTotal} adjs, got ${adjs.length}`);
    if (verbs.length !== packer.vTotal) throw new Error(`Expected ${packer.vTotal} verbs, got ${verbs.length}`);
    if (verbsIntr.length !== packer.viCnt) throw new Error(`Expected ${packer.viCnt} verbsIntr, got ${verbsIntr.length}`);
    if (nouns.length !== packer.nTotal) throw new Error(`Expected ${packer.nTotal} nouns, got ${nouns.length}`);

    this.preps = preps;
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

    // 5 strictly disjoint POS lookup maps
    this.prepIndex = new Map();
    preps.forEach((w, i) => this.prepIndex.set(w, i));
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

    this.slotPhones = {
      prep: preps.map((w) => this.phonemes.get(w) ?? null),
      adj: adjs.map((w) => this.phonemes.get(w) ?? null),
      verb: verbs.map((w) => this.phonemes.get(w) ?? null),
      verbIntr: verbsIntr.map((w) => this.phonemes.get(w) ?? null),
      noun: nouns.map((w) => this.phonemes.get(w) ?? null),
    };
  }

  classifyToken(tok) {
    let idx = this.prepIndex.get(tok);
    if (idx !== undefined) return { tok, slot: 'prep', idx };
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

  tupleToWords(tup) {
    const t = tup.template;
    if (t === 1) return [this.nouns[tup.n1], this.verbs[tup.v], this.adjs[tup.a], this.nouns[tup.n2]];
    if (t === 2) return [this.adjs[tup.a], this.nouns[tup.n1], this.verbs[tup.v], this.nouns[tup.n2]];
    if (t === 3) return [this.adjs[tup.a1], this.adjs[tup.a2], this.nouns[tup.n], this.verbsIntr[tup.vi]];
    if (t === 4) return [this.adjs[tup.a], this.nouns[tup.n1], this.preps[tup.p], this.nouns[tup.n2]];
    if (t === 5) return [this.nouns[tup.n1], this.preps[tup.p], this.adjs[tup.a], this.nouns[tup.n2]];
    throw new RangeError(`Invalid template: ${t}`);
  }

  _extractIndices(tup) {
    if (tup.template === 1) return { template: 1, n1: tup.n1, v: tup.v, a: tup.a, n2: tup.n2 };
    if (tup.template === 2) return { template: 2, a: tup.a, n1: tup.n1, v: tup.v, n2: tup.n2 };
    if (tup.template === 3) return { template: 3, a1: tup.a1, a2: tup.a2, n: tup.n, vi: tup.vi };
    if (tup.template === 4) return { template: 4, a: tup.a, n1: tup.n1, p: tup.p, n2: tup.n2 };
    if (tup.template === 5) return { template: 5, n1: tup.n1, p: tup.p, a: tup.a, n2: tup.n2 };
    throw new RangeError(`Invalid template: ${tup.template}`);
  }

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

  encode(lat, lon) {
    const { row, col } = latLonToRowCol(lat, lon);
    const gridId = rowColToGridId(row, col);
    const res = this.encodeGridId(gridId, false);
    res.bbox = rowColToBbox(row, col);
    return res;
  }

  decodeTuple(tup, { allowSurplus = false } = {}) {
    if (!tup || typeof tup !== 'object') return null;
    const t = tup.template;
    if (t === 1 || t === 2 || t === 4 || t === 5) {
      if (tup.n1 === tup.n2) return null;
    } else if (t === 3) {
      if (tup.a1 < 0 || tup.a1 >= this.packer.aR1) return null;
      if (tup.a2 < this.packer.aR1 || tup.a2 >= this.packer.aCore) return null;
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

    if (this.overrides.isRetired(phraseId)) {
      return null;
    }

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
   * Strict canonical decode across all 5 disjoint slot-sequence templates.
   */
  decode(phrase, opts = {}) {
    const tokens = String(phrase)
      .toLowerCase()
      .trim()
      .split(/[^a-z]+/)
      .filter(Boolean);
    if (tokens.length !== 4) return null;

    const c = tokens.map((tok) => this.classifyToken(tok));
    // T1: N1 + V + Adj + N2
    if (c[0].slot === 'noun' && c[1].slot === 'verb' && c[2].slot === 'adj' && c[3].slot === 'noun') {
      return this.decodeTuple({ template: 1, n1: c[0].idx, v: c[1].idx, a: c[2].idx, n2: c[3].idx }, opts);
    }
    // T2: Adj + N1 + V + N2
    if (c[0].slot === 'adj' && c[1].slot === 'noun' && c[2].slot === 'verb' && c[3].slot === 'noun') {
      return this.decodeTuple({ template: 2, a: c[0].idx, n1: c[1].idx, v: c[2].idx, n2: c[3].idx }, opts);
    }
    // T3: Adj1(R1) + Adj2(R2) + N + V_intr
    if (c[0].slot === 'adj' && c[1].slot === 'adj' && c[2].slot === 'noun' && c[3].slot === 'verbIntr') {
      return this.decodeTuple({ template: 3, a1: c[0].idx, a2: c[1].idx, n: c[2].idx, vi: c[3].idx }, opts);
    }
    // T4: Adj + N1 + Prep + N2
    if (c[0].slot === 'adj' && c[1].slot === 'noun' && c[2].slot === 'prep' && c[3].slot === 'noun') {
      return this.decodeTuple({ template: 4, a: c[0].idx, n1: c[1].idx, p: c[2].idx, n2: c[3].idx }, opts);
    }
    // T5: N1 + Prep + Adj + N2
    if (c[0].slot === 'noun' && c[1].slot === 'prep' && c[2].slot === 'adj' && c[3].slot === 'noun') {
      return this.decodeTuple({ template: 5, n1: c[0].idx, p: c[1].idx, a: c[2].idx, n2: c[3].idx }, opts);
    }
    return null;
  }

  /**
   * Pick a random mapped 4m cell in the given tier (1, 2, 3, or 4).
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
