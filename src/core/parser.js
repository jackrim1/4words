/**
 * Stage 5: Speech-Resilient 5-Template Parser & Auto-Suggest (v0.3)
 *
 * Implements:
 *   1. Normalization + Spoken Article Stripping ("the fox found a warm cabin" -> fox.found.warm.cabin)
 *   2. 5-Template Transposition Repair:
 *      - Exact slot-sequence matching across T1..T5
 *      - Inversion-distance (adjacent-swap) + Haversine-ranked repair across T1/T2 ({N,N,V,Adj}),
 *        T3 ({Adj1,Adj2,N,Vi}), and T4/T5 ({N,N,Prep,Adj})
 *   3. Fuzzy Orthographic (Damerau-Levenshtein <= 1) + 1-Phoneme Speech Recovery (ARPAbet)
 */

import { haversineMeters } from './grid.js';

const SPOKEN_ARTICLES = new Set(['the', 'a', 'an']);

export function normalizeTokens(input) {
  return String(input || '')
    .toLowerCase()
    .trim()
    .split(/[^a-z]+/)
    .filter(Boolean);
}

export function stripSpokenArticles(rawTokens) {
  if (rawTokens.length >= 5 && rawTokens.length <= 7) {
    const stripped = rawTokens.filter((t) => !SPOKEN_ARTICLES.has(t));
    if (stripped.length === 4) {
      return { tokens: stripped, strippedArticles: true };
    }
  }
  return { tokens: rawTokens, strippedArticles: false };
}

export function isEditDistanceAtMost1(a, b) {
  if (a === b) return true;
  const la = a.length;
  const lb = b.length;
  if (Math.abs(la - lb) > 1) return false;

  if (la === lb) {
    let mismatches = 0;
    let firstIdx = -1;
    for (let i = 0; i < la; i++) {
      if (a[i] !== b[i]) {
        mismatches++;
        if (mismatches === 1) firstIdx = i;
        else if (mismatches === 2) {
          if (i === firstIdx + 1 && a[firstIdx] === b[i] && a[i] === b[firstIdx]) continue;
          return false;
        } else {
          return false;
        }
      }
    }
    return mismatches === 1 || mismatches === 2;
  }

  const shorter = la < lb ? a : b;
  const longer = la < lb ? b : a;
  let i = 0;
  let j = 0;
  let skipped = false;
  while (i < shorter.length && j < longer.length) {
    if (shorter[i] === longer[j]) {
      i++;
      j++;
    } else if (!skipped) {
      skipped = true;
      j++;
    } else {
      return false;
    }
  }
  return true;
}

export function isPhonemeEditDistanceAtMost1(a, b) {
  if (!a || !b) return false;
  const la = a.length;
  const lb = b.length;
  if (Math.abs(la - lb) > 1) return false;

  if (la === lb) {
    let mismatches = 0;
    let firstIdx = -1;
    for (let i = 0; i < la; i++) {
      if (a[i] !== b[i]) {
        mismatches++;
        if (mismatches === 1) firstIdx = i;
        else if (mismatches === 2) {
          if (i === firstIdx + 1 && a[firstIdx] === b[i] && a[i] === b[firstIdx]) continue;
          return false;
        } else {
          return false;
        }
      }
    }
    return mismatches <= 2;
  }

  const shorter = la < lb ? a : b;
  const longer = la < lb ? b : a;
  let i = 0;
  let j = 0;
  let skipped = false;
  while (i < shorter.length && j < longer.length) {
    if (shorter[i] === longer[j]) {
      i++;
      j++;
    } else if (!skipped) {
      skipped = true;
      j++;
    } else {
      return false;
    }
  }
  return true;
}

/**
 * Count Kendall tau inversions needed to map a 4-element permutation `srcPositions` to [0, 1, 2, 3].
 */
function inversionDistance(srcPositions) {
  let inv = 0;
  for (let i = 0; i < 4; i++) {
    for (let j = i + 1; j < 4; j++) {
      if (srcPositions[i] > srcPositions[j]) inv++;
    }
  }
  return inv;
}

function slotListAndPhones(codec, slot) {
  if (slot === 'prep') return { list: codec.preps, phones: codec.slotPhones.prep };
  if (slot === 'adj') return { list: codec.adjs, phones: codec.slotPhones.adj };
  if (slot === 'verb') return { list: codec.verbs, phones: codec.slotPhones.verb };
  if (slot === 'verbIntr') return { list: codec.verbsIntr, phones: codec.slotPhones.verbIntr };
  if (slot === 'noun') return { list: codec.nouns, phones: codec.slotPhones.noun };
  return { list: [], phones: [] };
}

function findFuzzySlotMatches(codec, word, slot, maxMatches = 35, idxFilter = null) {
  const { list, phones } = slotListAndPhones(codec, slot);
  const queryPhones = codec.phonemes.get(word) ?? null;
  const matches = [];
  const seen = new Set();

  for (let i = 0; i < list.length; i++) {
    if (idxFilter && !idxFilter(i)) continue;
    if (isEditDistanceAtMost1(word, list[i])) {
      seen.add(i);
      matches.push({ idx: i, matchKind: 'ortho' });
      if (matches.length >= maxMatches) return matches;
    }
  }

  if (queryPhones) {
    for (let i = 0; i < list.length; i++) {
      if (seen.has(i)) continue;
      if (idxFilter && !idxFilter(i)) continue;
      const candPhones = phones[i];
      if (candPhones && isPhonemeEditDistanceAtMost1(queryPhones, candPhones)) {
        seen.add(i);
        matches.push({ idx: i, matchKind: 'phonetic' });
        if (matches.length >= maxMatches) break;
      }
    }
  }

  return matches;
}

function attachDistance(decoded, focusCoord) {
  if (!focusCoord || !decoded?.bbox) return { ...decoded, distanceM: null };
  const distanceM = haversineMeters(
    focusCoord.lat,
    focusCoord.lon,
    decoded.bbox.centerLat,
    decoded.bbox.centerLon
  );
  return { ...decoded, distanceM };
}

function sortByDistance(candidates) {
  return candidates.sort((x, y) => {
    if (x.distanceM !== null && y.distanceM !== null) return x.distanceM - y.distanceM;
    if ((x._swapDist ?? 9) !== (y._swapDist ?? 9)) return (x._swapDist ?? 9) - (y._swapDist ?? 9);
    if (x.tier !== y.tier) return x.tier - y.tier;
    return 0;
  });
}

function dedupCandidates(candidates) {
  const out = [];
  const seen = new Set();
  for (const c of candidates) {
    if (!seen.has(c.phrase)) {
      seen.add(c.phrase);
      out.push(c);
    }
  }
  return out;
}

function resolveAllKnown(codec, classified, strippedArticles, focusCoord) {
  const bySlot = { prep: [], adj: [], verb: [], verbIntr: [], noun: [] };
  for (let pos = 0; pos < 4; pos++) {
    bySlot[classified[pos].slot].push({ ...classified[pos], pos });
  }

  const results = [];
  let isCanonicalOrder = false;
  let canonicalTuple = null;

  // Family A: {noun: 2, verb: 1, adj: 1} -> T1 (N V A N) or T2 (A N V N)
  if (
    bySlot.noun.length === 2 &&
    bySlot.verb.length === 1 &&
    bySlot.adj.length === 1 &&
    bySlot.noun[0].idx !== bySlot.noun[1].idx
  ) {
    const aObj = bySlot.adj[0];
    const vObj = bySlot.verb[0];
    const nA = bySlot.noun[0];
    const nB = bySlot.noun[1];

    const isT1 =
      classified[0].slot === 'noun' &&
      classified[1].slot === 'verb' &&
      classified[2].slot === 'adj' &&
      classified[3].slot === 'noun';
    const isT2 =
      classified[0].slot === 'adj' &&
      classified[1].slot === 'noun' &&
      classified[2].slot === 'verb' &&
      classified[3].slot === 'noun';
    isCanonicalOrder = isT1 || isT2;

    const specs = [
      { tup: { template: 1, n1: nA.idx, v: vObj.idx, a: aObj.idx, n2: nB.idx }, src: [nA.pos, vObj.pos, aObj.pos, nB.pos], exact: isT1, swapped: false },
      { tup: { template: 2, a: aObj.idx, n1: nA.idx, v: vObj.idx, n2: nB.idx }, src: [aObj.pos, nA.pos, vObj.pos, nB.pos], exact: isT2, swapped: false },
      { tup: { template: 1, n1: nB.idx, v: vObj.idx, a: aObj.idx, n2: nA.idx }, src: [nB.pos, vObj.pos, aObj.pos, nA.pos], exact: false, swapped: true },
      { tup: { template: 2, a: aObj.idx, n1: nB.idx, v: vObj.idx, n2: nA.idx }, src: [aObj.pos, nB.pos, vObj.pos, nA.pos], exact: false, swapped: true },
    ];

    if (isT1) canonicalTuple = specs[0].tup;
    else if (isT2) canonicalTuple = specs[1].tup;

    for (const sp of specs) {
      const dec = codec.decodeTuple(sp.tup);
      if (!dec) continue;
      const swapDist = inversionDistance(sp.src);
      results.push({
        ...attachDistance(dec, focusCoord),
        _swapDist: swapDist,
        repairType: sp.exact
          ? strippedArticles ? 'spoken_articles' : 'exact'
          : isCanonicalOrder && sp.swapped
            ? 'noun_swap'
            : sp.swapped
              ? 'transposition_noun_swap'
              : 'transposition',
      });
    }
  }
  // Family B: {adj: 2 (one R1, one R2), noun: 1, verbIntr: 1} -> T3 (Adj1 Adj2 N Vi)
  else if (bySlot.adj.length === 2 && bySlot.noun.length === 1 && bySlot.verbIntr.length === 1) {
    const aR1 = codec.packer.aR1;
    const aCore = codec.packer.aCore;
    const r1Adjs = bySlot.adj.filter((x) => x.idx < aR1);
    const r2Adjs = bySlot.adj.filter((x) => x.idx >= aR1 && x.idx < aCore);
    if (r1Adjs.length === 1 && r2Adjs.length === 1) {
      const a1Obj = r1Adjs[0];
      const a2Obj = r2Adjs[0];
      const nObj = bySlot.noun[0];
      const viObj = bySlot.verbIntr[0];
      isCanonicalOrder =
        classified[0].slot === 'adj' &&
        classified[0].idx === a1Obj.idx &&
        classified[1].slot === 'adj' &&
        classified[1].idx === a2Obj.idx &&
        classified[2].slot === 'noun' &&
        classified[3].slot === 'verbIntr';

      canonicalTuple = { template: 3, a1: a1Obj.idx, a2: a2Obj.idx, n: nObj.idx, vi: viObj.idx };
      const cand = codec.decodeTuple(canonicalTuple);
      if (cand) {
        results.push({
          ...attachDistance(cand, focusCoord),
          _swapDist: inversionDistance([a1Obj.pos, a2Obj.pos, nObj.pos, viObj.pos]),
          repairType: isCanonicalOrder
            ? strippedArticles ? 'spoken_articles' : 'exact'
            : 'transposition',
        });
      }
    }
  }
  // Family C: {adj: 1, noun: 2, prep: 1} -> T4 (A N P N) or T5 (N P A N)
  else if (
    bySlot.adj.length === 1 &&
    bySlot.noun.length === 2 &&
    bySlot.prep.length === 1 &&
    bySlot.noun[0].idx !== bySlot.noun[1].idx
  ) {
    const aObj = bySlot.adj[0];
    const pObj = bySlot.prep[0];
    const nA = bySlot.noun[0];
    const nB = bySlot.noun[1];

    const isT4 =
      classified[0].slot === 'adj' &&
      classified[1].slot === 'noun' &&
      classified[2].slot === 'prep' &&
      classified[3].slot === 'noun';
    const isT5 =
      classified[0].slot === 'noun' &&
      classified[1].slot === 'prep' &&
      classified[2].slot === 'adj' &&
      classified[3].slot === 'noun';
    isCanonicalOrder = isT4 || isT5;

    const specs = [
      { tup: { template: 4, a: aObj.idx, n1: nA.idx, p: pObj.idx, n2: nB.idx }, src: [aObj.pos, nA.pos, pObj.pos, nB.pos], exact: isT4, swapped: false },
      { tup: { template: 5, n1: nA.idx, p: pObj.idx, a: aObj.idx, n2: nB.idx }, src: [nA.pos, pObj.pos, aObj.pos, nB.pos], exact: isT5, swapped: false },
      { tup: { template: 4, a: aObj.idx, n1: nB.idx, p: pObj.idx, n2: nA.idx }, src: [aObj.pos, nB.pos, pObj.pos, nA.pos], exact: false, swapped: true },
      { tup: { template: 5, n1: nB.idx, p: pObj.idx, a: aObj.idx, n2: nA.idx }, src: [nB.pos, pObj.pos, aObj.pos, nA.pos], exact: false, swapped: true },
    ];

    if (isT4) canonicalTuple = specs[0].tup;
    else if (isT5) canonicalTuple = specs[1].tup;

    for (const sp of specs) {
      const dec = codec.decodeTuple(sp.tup);
      if (!dec) continue;
      const swapDist = inversionDistance(sp.src);
      results.push({
        ...attachDistance(dec, focusCoord),
        _swapDist: swapDist,
        repairType: sp.exact
          ? strippedArticles ? 'spoken_articles' : 'exact'
          : isCanonicalOrder && sp.swapped
            ? 'noun_swap'
            : sp.swapped
              ? 'transposition_noun_swap'
              : 'transposition',
      });
    }
  }

  // Keep exact canonical match first if present; otherwise sort by swapDist/distance!
  if (isCanonicalOrder) {
    results.sort((x, y) => {
      const xEx = x.repairType === 'exact' || x.repairType === 'spoken_articles' ? 0 : 1;
      const yEx = y.repairType === 'exact' || y.repairType === 'spoken_articles' ? 0 : 1;
      if (xEx !== yEx) return xEx - yEx;
      if (x.distanceM !== null && y.distanceM !== null) return x.distanceM - y.distanceM;
      return (x._swapDist ?? 9) - (y._swapDist ?? 9);
    });
  } else {
    results.sort((x, y) => {
      if (focusCoord && x.distanceM !== null && y.distanceM !== null) return x.distanceM - y.distanceM;
      if ((x._swapDist ?? 9) !== (y._swapDist ?? 9)) return (x._swapDist ?? 9) - (y._swapDist ?? 9);
      return x.tier - y.tier;
    });
  }

  return { results, isCanonicalOrder, canonicalTuple };
}

function collectFuzzyCandidatesForTuple(codec, tup, focusCoord) {
  const out = [];
  const words = codec.tupleToWords(tup);
  const aR1 = codec.packer.aR1;
  const aCore = codec.packer.aCore;

  const pushMatch = (candTup, slotLabel, matchKind) => {
    const d = codec.decodeTuple(candTup);
    if (d) {
      out.push({
        ...attachDistance(d, focusCoord),
        repairType: matchKind === 'phonetic' ? `phonetic_${slotLabel}` : `fuzzy_${slotLabel}`,
      });
    }
  };

  if (tup.template === 1 || tup.template === 2) {
    const n1W = tup.template === 1 ? words[0] : words[1];
    const vW = tup.template === 1 ? words[1] : words[2];
    const aW = tup.template === 1 ? words[2] : words[0];
    const n2W = words[3];
    for (const m of findFuzzySlotMatches(codec, n1W, 'noun', 24)) {
      if (m.idx !== tup.n1 && m.idx !== tup.n2) pushMatch({ ...tup, n1: m.idx }, 'noun1', m.matchKind);
    }
    for (const m of findFuzzySlotMatches(codec, vW, 'verb', 20)) {
      if (m.idx !== tup.v) pushMatch({ ...tup, v: m.idx }, 'verb', m.matchKind);
    }
    for (const m of findFuzzySlotMatches(codec, aW, 'adj', 20)) {
      if (m.idx !== tup.a) pushMatch({ ...tup, a: m.idx }, 'adj', m.matchKind);
    }
    for (const m of findFuzzySlotMatches(codec, n2W, 'noun', 24)) {
      if (m.idx !== tup.n2 && m.idx !== tup.n1) pushMatch({ ...tup, n2: m.idx }, 'noun2', m.matchKind);
    }
  } else if (tup.template === 3) {
    for (const m of findFuzzySlotMatches(codec, words[0], 'adj', 18, (i) => i < aR1)) {
      if (m.idx !== tup.a1) pushMatch({ ...tup, a1: m.idx }, 'adj1', m.matchKind);
    }
    for (const m of findFuzzySlotMatches(codec, words[1], 'adj', 18, (i) => i >= aR1 && i < aCore)) {
      if (m.idx !== tup.a2) pushMatch({ ...tup, a2: m.idx }, 'adj2', m.matchKind);
    }
    for (const m of findFuzzySlotMatches(codec, words[2], 'noun', 24)) {
      if (m.idx !== tup.n) pushMatch({ ...tup, n: m.idx }, 'noun', m.matchKind);
    }
    for (const m of findFuzzySlotMatches(codec, words[3], 'verbIntr', 18)) {
      if (m.idx !== tup.vi) pushMatch({ ...tup, vi: m.idx }, 'verbIntr', m.matchKind);
    }
  } else if (tup.template === 4 || tup.template === 5) {
    const aW = tup.template === 4 ? words[0] : words[2];
    const n1W = tup.template === 4 ? words[1] : words[0];
    const pW = tup.template === 4 ? words[2] : words[1];
    const n2W = words[3];
    for (const m of findFuzzySlotMatches(codec, aW, 'adj', 20)) {
      if (m.idx !== tup.a) pushMatch({ ...tup, a: m.idx }, 'adj', m.matchKind);
    }
    for (const m of findFuzzySlotMatches(codec, n1W, 'noun', 24)) {
      if (m.idx !== tup.n1 && m.idx !== tup.n2) pushMatch({ ...tup, n1: m.idx }, 'noun1', m.matchKind);
    }
    for (const m of findFuzzySlotMatches(codec, pW, 'prep', 10)) {
      if (m.idx !== tup.p) pushMatch({ ...tup, p: m.idx }, 'prep', m.matchKind);
    }
    for (const m of findFuzzySlotMatches(codec, n2W, 'noun', 24)) {
      if (m.idx !== tup.n2 && m.idx !== tup.n1) pushMatch({ ...tup, n2: m.idx }, 'noun2', m.matchKind);
    }
  }

  return sortByDistance(out);
}

export function parsePhrase(codec, input, focusCoord = null) {
  const rawTokens = normalizeTokens(input);
  const { tokens, strippedArticles } = stripSpokenArticles(rawTokens);
  if (tokens.length !== 4) {
    return { tokens: rawTokens, status: 'not_four_words', primary: null, suggestions: [] };
  }

  const classified = tokens.map((tok, pos) => ({ ...codec.classifyToken(tok), pos }));
  const unknown = classified.filter((c) => c.slot === null);

  if (unknown.length === 0) {
    const { results, isCanonicalOrder, canonicalTuple } = resolveAllKnown(
      codec,
      classified,
      strippedArticles,
      focusCoord
    );

    if (canonicalTuple && focusCoord) {
      const primaryDist = results[0]?.distanceM;
      if (primaryDist === undefined || primaryDist > 500_000) {
        const fuzzyNearby = collectFuzzyCandidatesForTuple(codec, canonicalTuple, focusCoord).filter(
          (c) => c.distanceM !== null && c.distanceM < 500_000
        );
        for (const f of fuzzyNearby) {
          if (!results.some((r) => r.phrase === f.phrase)) {
            results.push(f);
          }
        }
      }
    }

    if (results.length > 0) {
      const clean = results.map(({ _swapDist, ...rest }) => rest);
      const status = isCanonicalOrder
        ? strippedArticles
          ? 'repaired_spoken_articles'
          : 'exact'
        : 'repaired_transposition';
      return {
        tokens,
        status,
        primary: clean[0],
        suggestions: clean.slice(1, 8),
      };
    }

    if (focusCoord) {
      const altCandidates = [];
      for (let skipPos = 0; skipPos < 4; skipPos++) {
        const fakeUnknown = classified.map((c, idx) =>
          idx === skipPos ? { tok: c.tok, pos: c.pos, slot: null, idx: -1 } : c
        );
        altCandidates.push(...recoverSingleUnknown(codec, fakeUnknown, focusCoord));
      }
      if (altCandidates.length > 0) {
        const dedup = dedupCandidates(sortByDistance(altCandidates));
        return {
          tokens,
          status: 'repaired_fuzzy',
          primary: dedup[0],
          suggestions: dedup.slice(1, 8),
        };
      }
    }
  }

  if (unknown.length === 1) {
    const candidates = recoverSingleUnknown(codec, classified, focusCoord);
    if (candidates.length > 0) {
      const dedup = dedupCandidates(sortByDistance(candidates));
      return {
        tokens,
        status: 'repaired_fuzzy',
        primary: dedup[0],
        suggestions: dedup.slice(1, 8),
      };
    }
  }

  return { tokens, status: 'unrecognized', primary: null, suggestions: [] };
}

function recoverSingleUnknown(codec, classified, focusCoord) {
  const bySlot = { prep: [], adj: [], verb: [], verbIntr: [], noun: [] };
  let bad = null;
  for (let i = 0; i < 4; i++) {
    const c = classified[i];
    if (c.slot === null) bad = c;
    else bySlot[c.slot].push(c);
  }
  if (!bad) return [];

  const candidates = [];
  const pushDec = (tup, repairLabel) => {
    const d = codec.decodeTuple(tup);
    if (d) candidates.push({ ...attachDistance(d, focusCoord), repairType: repairLabel });
  };
  const pushPair = (makeTup, nA, nB, baseLabel) => {
    if (nA === nB) return;
    pushDec(makeTup(nA, nB), baseLabel);
    pushDec(makeTup(nB, nA), `${baseLabel}_swap`);
  };

  const nN = bySlot.noun.length;
  const nV = bySlot.verb.length;
  const nA = bySlot.adj.length;
  const nVi = bySlot.verbIntr.length;
  const nP = bySlot.prep.length;
  const aR1 = codec.packer.aR1;
  const aCore = codec.packer.aCore;

  // 1. {noun: 2, verb: 1} -> missing adj (T1 or T2)
  if (nN === 2 && nV === 1 && bySlot.noun[0].idx !== bySlot.noun[1].idx) {
    const [n1, n2] = [bySlot.noun[0].idx, bySlot.noun[1].idx];
    const v = bySlot.verb[0].idx;
    for (const m of findFuzzySlotMatches(codec, bad.tok, 'adj', 25)) {
      const lbl = m.matchKind === 'phonetic' ? 'phonetic_adj' : 'fuzzy_adj';
      pushPair((x, y) => ({ template: 1, n1: x, v, a: m.idx, n2: y }), n1, n2, lbl);
      pushPair((x, y) => ({ template: 2, a: m.idx, n1: x, v, n2: y }), n1, n2, lbl);
    }
  }
  // 2. {noun: 1, verb: 1, adj: 1} -> missing noun (T1 or T2)
  if (nN === 1 && nV === 1 && nA === 1) {
    const knownN = bySlot.noun[0];
    const v = bySlot.verb[0].idx;
    const a = bySlot.adj[0].idx;
    const badFirst = bad.pos < knownN.pos;
    for (const m of findFuzzySlotMatches(codec, bad.tok, 'noun', 40)) {
      const x = badFirst ? m.idx : knownN.idx;
      const y = badFirst ? knownN.idx : m.idx;
      const lbl = m.matchKind === 'phonetic' ? 'phonetic_noun' : 'fuzzy_noun';
      pushPair((p1, p2) => ({ template: 1, n1: p1, v, a, n2: p2 }), x, y, lbl);
      pushPair((p1, p2) => ({ template: 2, a, n1: p1, v, n2: p2 }), x, y, lbl);
    }
  }
  // 3. {adj: 1, noun: 2} -> missing verb (T1/T2) OR prep (T4/T5)
  if (nA === 1 && nN === 2 && bySlot.noun[0].idx !== bySlot.noun[1].idx) {
    const [n1, n2] = [bySlot.noun[0].idx, bySlot.noun[1].idx];
    const a = bySlot.adj[0].idx;
    for (const m of findFuzzySlotMatches(codec, bad.tok, 'verb', 25)) {
      const lbl = m.matchKind === 'phonetic' ? 'phonetic_verb' : 'fuzzy_verb';
      pushPair((x, y) => ({ template: 1, n1: x, v: m.idx, a, n2: y }), n1, n2, lbl);
      pushPair((x, y) => ({ template: 2, a, n1: x, v: m.idx, n2: y }), n1, n2, lbl);
    }
    for (const m of findFuzzySlotMatches(codec, bad.tok, 'prep', 10)) {
      const lbl = m.matchKind === 'phonetic' ? 'phonetic_prep' : 'fuzzy_prep';
      pushPair((x, y) => ({ template: 4, a, n1: x, p: m.idx, n2: y }), n1, n2, lbl);
      pushPair((x, y) => ({ template: 5, n1: x, p: m.idx, a, n2: y }), n1, n2, lbl);
    }
  }
  // 4. {adj: 2, noun: 1} -> missing verbIntr (T3)
  if (nA === 2 && nN === 1) {
    const r1 = bySlot.adj.filter((x) => x.idx < aR1);
    const r2 = bySlot.adj.filter((x) => x.idx >= aR1 && x.idx < aCore);
    if (r1.length === 1 && r2.length === 1) {
      for (const m of findFuzzySlotMatches(codec, bad.tok, 'verbIntr', 25)) {
        pushDec(
          { template: 3, a1: r1[0].idx, a2: r2[0].idx, n: bySlot.noun[0].idx, vi: m.idx },
          m.matchKind === 'phonetic' ? 'phonetic_verbIntr' : 'fuzzy_verbIntr'
        );
      }
    }
  }
  // 5. {adj: 2, verbIntr: 1} -> missing noun (T3)
  if (nA === 2 && nVi === 1) {
    const r1 = bySlot.adj.filter((x) => x.idx < aR1);
    const r2 = bySlot.adj.filter((x) => x.idx >= aR1 && x.idx < aCore);
    if (r1.length === 1 && r2.length === 1) {
      for (const m of findFuzzySlotMatches(codec, bad.tok, 'noun', 40)) {
        pushDec(
          { template: 3, a1: r1[0].idx, a2: r2[0].idx, n: m.idx, vi: bySlot.verbIntr[0].idx },
          m.matchKind === 'phonetic' ? 'phonetic_noun' : 'fuzzy_noun'
        );
      }
    }
  }
  // 6. {adj: 1, noun: 1, verbIntr: 1} -> missing other Royal adj (T3)
  if (nA === 1 && nN === 1 && nVi === 1) {
    const knownA = bySlot.adj[0].idx;
    if (knownA < aCore) {
      const needR1 = knownA >= aR1;
      const filter = needR1 ? (i) => i < aR1 : (i) => i >= aR1 && i < aCore;
      for (const m of findFuzzySlotMatches(codec, bad.tok, 'adj', 25, filter)) {
        const a1 = needR1 ? m.idx : knownA;
        const a2 = needR1 ? knownA : m.idx;
        pushDec(
          { template: 3, a1, a2, n: bySlot.noun[0].idx, vi: bySlot.verbIntr[0].idx },
          m.matchKind === 'phonetic' ? 'phonetic_adj' : 'fuzzy_adj'
        );
      }
    }
  }
  // 7. {noun: 2, prep: 1} -> missing adj (T4 or T5)
  if (nN === 2 && nP === 1 && bySlot.noun[0].idx !== bySlot.noun[1].idx) {
    const [n1, n2] = [bySlot.noun[0].idx, bySlot.noun[1].idx];
    const p = bySlot.prep[0].idx;
    for (const m of findFuzzySlotMatches(codec, bad.tok, 'adj', 25)) {
      const lbl = m.matchKind === 'phonetic' ? 'phonetic_adj' : 'fuzzy_adj';
      pushPair((x, y) => ({ template: 4, a: m.idx, n1: x, p, n2: y }), n1, n2, lbl);
      pushPair((x, y) => ({ template: 5, n1: x, p, a: m.idx, n2: y }), n1, n2, lbl);
    }
  }
  // 8. {adj: 1, noun: 1, prep: 1} -> missing noun (T4 or T5)
  if (nA === 1 && nN === 1 && nP === 1) {
    const knownN = bySlot.noun[0];
    const a = bySlot.adj[0].idx;
    const p = bySlot.prep[0].idx;
    const badFirst = bad.pos < knownN.pos;
    for (const m of findFuzzySlotMatches(codec, bad.tok, 'noun', 40)) {
      const x = badFirst ? m.idx : knownN.idx;
      const y = badFirst ? knownN.idx : m.idx;
      const lbl = m.matchKind === 'phonetic' ? 'phonetic_noun' : 'fuzzy_noun';
      pushPair((p1, p2) => ({ template: 4, a, n1: p1, p, n2: p2 }), x, y, lbl);
      pushPair((p1, p2) => ({ template: 5, n1: p1, p, a, n2: p2 }), x, y, lbl);
    }
  }

  return candidates;
}
