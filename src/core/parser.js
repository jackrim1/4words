/**
 * Stage 5: Speech-Resilient 4-Template Parser & Auto-Suggest (v0.2)
 *
 * Implements:
 *   1. Normalization + Spoken Article Stripping:
 *      - Lowercase, trim, split on any non-alpha delimiter
 *      - Automatically strips optional spoken articles ("the", "a", "an") when someone
 *        dictates a natural English sentence ("the fox found a warm cabin" -> fox.found.warm.cabin)
 *   2. Zero-Ambiguity 4-Template Transposition Repair:
 *      - Because T1 {N,N,V,Adj}, T2 {N,N,V,Adv}, T3 {Adj1,Adj2,N,Vi}, T4 {Adj,Prep,N,N}
 *        have 100% pairwise-disjoint POS multisets, any scrambled 4 words map uniquely to
 *        their template (plus Haversine-ranked N1/N2 swap for T1/T2/T4 and zero-ambiguity
 *        Royal Order auto-repair for T3!).
 *   3. Fuzzy Orthographic + 1-Phoneme Speech Recovery:
 *      - Damerau-Levenshtein <= 1 (typo/adjacent swap) within the inferred slot's wordlist
 *      - ARPAbet 1-phoneme edit distance <= 1 (via `phonemes.tsv`, recovering acoustic
 *        confusions like "threw"<->"drew", "flew"<->"blew", "locked"<->"blocked")
 *      - Ranked by Haversine distance to a focus coordinate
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

/**
 * Strip optional spoken articles ("the", "a", "an") if doing so yields 4 words.
 */
export function stripSpokenArticles(rawTokens) {
  if (rawTokens.length >= 5 && rawTokens.length <= 7) {
    const stripped = rawTokens.filter((t) => !SPOKEN_ARTICLES.has(t));
    if (stripped.length === 4) {
      return { tokens: stripped, strippedArticles: true };
    }
  }
  return { tokens: rawTokens, strippedArticles: false };
}

/**
 * Returns true iff Damerau-Levenshtein distance between `a` and `b` is <= 1
 * (single substitution, insertion, deletion, or adjacent character transposition).
 */
export function isEditDistanceAtMost1(a, b) {
  if (a === b) return true;
  const la = a.length;
  const lb = b.length;
  const diff = Math.abs(la - lb);
  if (diff > 1) return false;

  if (la === lb) {
    let mismatches = 0;
    let firstIdx = -1;
    for (let i = 0; i < la; i++) {
      if (a[i] !== b[i]) {
        mismatches++;
        if (mismatches === 1) firstIdx = i;
        else if (mismatches === 2) {
          if (i === firstIdx + 1 && a[firstIdx] === b[i] && a[i] === b[firstIdx]) {
            continue;
          }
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

/**
 * Returns true iff two ARPAbet phoneme arrays are within edit distance <= 1
 * (single phoneme substitution, insertion, deletion, or adjacent swap).
 */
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
          if (i === firstIdx + 1 && a[firstIdx] === b[i] && a[i] === b[firstIdx]) {
            continue;
          }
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

function slotListAndPhones(codec, slot) {
  if (slot === 'prep') return { list: codec.preps, phones: codec.slotPhones.prep };
  if (slot === 'adv') return { list: codec.advs, phones: codec.slotPhones.adv };
  if (slot === 'adj') return { list: codec.adjs, phones: codec.slotPhones.adj };
  if (slot === 'verb') return { list: codec.verbs, phones: codec.slotPhones.verb };
  if (slot === 'verbIntr') return { list: codec.verbsIntr, phones: codec.slotPhones.verbIntr };
  if (slot === 'noun') return { list: codec.nouns, phones: codec.slotPhones.noun };
  return { list: [], phones: [] };
}

/**
 * Find candidate indices in `slot` matching `word` via orthographic Damerau-Levenshtein <= 1
 * OR 1-phoneme ARPAbet edit distance <= 1 (when `word` has known phonemes).
 */
function findFuzzySlotMatches(codec, word, slot, maxMatches = 35, idxFilter = null) {
  const { list, phones } = slotListAndPhones(codec, slot);
  const queryPhones = codec.phonemes.get(word) ?? null;
  const matches = [];
  const seen = new Set();

  // Pass 1: orthographic Damerau-Levenshtein <= 1
  for (let i = 0; i < list.length; i++) {
    if (idxFilter && !idxFilter(i)) continue;
    if (isEditDistanceAtMost1(word, list[i])) {
      seen.add(i);
      matches.push({ idx: i, matchKind: 'ortho' });
      if (matches.length >= maxMatches) return matches;
    }
  }

  // Pass 2: 1-phoneme ARPAbet speech confusion (catches e.g. threw<->drew, flew<->blew)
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

/**
 * Resolve exact / transposed 4-token match when all 4 tokens belong to valid slots.
 */
function resolveAllKnown(codec, classified, strippedArticles, focusCoord) {
  const bySlot = { prep: [], adv: [], adj: [], verb: [], verbIntr: [], noun: [] };
  for (let pos = 0; pos < 4; pos++) {
    bySlot[classified[pos].slot].push({ ...classified[pos], pos });
  }

  const results = [];
  let isCanonicalOrder = false;
  let canonicalTuple = null;

  // Template 1: {noun: 2, verb: 1, adj: 1} -> N1 + V_tr + Adj + N2
  if (
    bySlot.noun.length === 2 &&
    bySlot.verb.length === 1 &&
    bySlot.adj.length === 1 &&
    bySlot.noun[0].idx !== bySlot.noun[1].idx
  ) {
    isCanonicalOrder =
      classified[0].slot === 'noun' &&
      classified[1].slot === 'verb' &&
      classified[2].slot === 'adj' &&
      classified[3].slot === 'noun';

    const a = bySlot.adj[0].idx;
    const v = bySlot.verb[0].idx;
    const nFirst = bySlot.noun[0].idx;
    const nSecond = bySlot.noun[1].idx;
    canonicalTuple = { template: 1, n1: nFirst, v, a, n2: nSecond };

    const cand1 = codec.decodeTuple(canonicalTuple);
    const cand2 = codec.decodeTuple({ template: 1, n1: nSecond, v, a, n2: nFirst });
    if (cand1) {
      results.push({
        ...attachDistance(cand1, focusCoord),
        repairType: isCanonicalOrder
          ? strippedArticles ? 'spoken_articles' : 'exact'
          : 'transposition',
      });
    }
    if (cand2) {
      results.push({
        ...attachDistance(cand2, focusCoord),
        repairType: isCanonicalOrder ? 'noun_swap' : 'transposition_noun_swap',
      });
    }
  }
  // Template 2: {noun: 2, adv: 1, verb: 1} -> N1 + Adv + V_tr + N2
  else if (
    bySlot.noun.length === 2 &&
    bySlot.adv.length === 1 &&
    bySlot.verb.length === 1 &&
    bySlot.noun[0].idx !== bySlot.noun[1].idx
  ) {
    isCanonicalOrder =
      classified[0].slot === 'noun' &&
      classified[1].slot === 'adv' &&
      classified[2].slot === 'verb' &&
      classified[3].slot === 'noun';

    const adv = bySlot.adv[0].idx;
    const v = bySlot.verb[0].idx;
    const nFirst = bySlot.noun[0].idx;
    const nSecond = bySlot.noun[1].idx;
    canonicalTuple = { template: 2, n1: nFirst, adv, v, n2: nSecond };

    const cand1 = codec.decodeTuple(canonicalTuple);
    const cand2 = codec.decodeTuple({ template: 2, n1: nSecond, adv, v, n2: nFirst });
    if (cand1) {
      results.push({
        ...attachDistance(cand1, focusCoord),
        repairType: isCanonicalOrder
          ? strippedArticles ? 'spoken_articles' : 'exact'
          : 'transposition',
      });
    }
    if (cand2) {
      results.push({
        ...attachDistance(cand2, focusCoord),
        repairType: isCanonicalOrder ? 'noun_swap' : 'transposition_noun_swap',
      });
    }
  }
  // Template 3: {adj: 2 (one R1, one R2/T3), noun: 1, verbIntr: 1} -> Adj1 + Adj2 + N + V_intr
  else if (
    bySlot.adj.length === 2 &&
    bySlot.noun.length === 1 &&
    bySlot.verbIntr.length === 1
  ) {
    const aR1 = codec.packer.aR1;
    const r1Adjs = bySlot.adj.filter((x) => x.idx < aR1);
    const r2Adjs = bySlot.adj.filter((x) => x.idx >= aR1);
    if (r1Adjs.length === 1 && r2Adjs.length === 1) {
      const a1 = r1Adjs[0].idx;
      const a2 = r2Adjs[0].idx;
      const n = bySlot.noun[0].idx;
      const vi = bySlot.verbIntr[0].idx;
      isCanonicalOrder =
        classified[0].slot === 'adj' &&
        classified[0].idx === a1 &&
        classified[1].slot === 'adj' &&
        classified[1].idx === a2 &&
        classified[2].slot === 'noun' &&
        classified[3].slot === 'verbIntr';

      canonicalTuple = { template: 3, a1, a2, n, vi };
      const cand = codec.decodeTuple(canonicalTuple);
      if (cand) {
        results.push({
          ...attachDistance(cand, focusCoord),
          repairType: isCanonicalOrder
            ? strippedArticles ? 'spoken_articles' : 'exact'
            : 'transposition',
        });
      }
    }
  }
  // Template 4: {adj: 1, noun: 2, prep: 1} -> Adj + N1 + Prep + N2
  else if (
    bySlot.adj.length === 1 &&
    bySlot.noun.length === 2 &&
    bySlot.prep.length === 1 &&
    bySlot.noun[0].idx !== bySlot.noun[1].idx
  ) {
    isCanonicalOrder =
      classified[0].slot === 'adj' &&
      classified[1].slot === 'noun' &&
      classified[2].slot === 'prep' &&
      classified[3].slot === 'noun';

    const a = bySlot.adj[0].idx;
    const p = bySlot.prep[0].idx;
    const nFirst = bySlot.noun[0].idx;
    const nSecond = bySlot.noun[1].idx;
    canonicalTuple = { template: 4, a, n1: nFirst, p, n2: nSecond };

    const cand1 = codec.decodeTuple(canonicalTuple);
    const cand2 = codec.decodeTuple({ template: 4, a, n1: nSecond, p, n2: nFirst });
    if (cand1) {
      results.push({
        ...attachDistance(cand1, focusCoord),
        repairType: isCanonicalOrder
          ? strippedArticles ? 'spoken_articles' : 'exact'
          : 'transposition',
      });
    }
    if (cand2) {
      results.push({
        ...attachDistance(cand2, focusCoord),
        repairType: isCanonicalOrder ? 'noun_swap' : 'transposition_noun_swap',
      });
    }
  }

  return { results, isCanonicalOrder, canonicalTuple };
}

/**
 * Nearby 1-word orthographic & 1-phoneme speech confusion recovery when an exact valid phrase
 * lands far (> 500 km) from focusCoord (e.g., user spoke "threw" and STT heard "drew").
 */
function collectFuzzyCandidatesForTuple(codec, tup, focusCoord) {
  const out = [];
  const words = codec.tupleToWords(tup);

  const pushMatch = (candTup, slotLabel, matchKind) => {
    const d = codec.decodeTuple(candTup);
    if (d) {
      out.push({
        ...attachDistance(d, focusCoord),
        repairType: matchKind === 'phonetic' ? `phonetic_${slotLabel}` : `fuzzy_${slotLabel}`,
      });
    }
  };

  if (tup.template === 1) {
    for (const m of findFuzzySlotMatches(codec, words[0], 'noun', 24)) {
      if (m.idx !== tup.n1 && m.idx !== tup.n2) pushMatch({ ...tup, n1: m.idx }, 'noun1', m.matchKind);
    }
    for (const m of findFuzzySlotMatches(codec, words[1], 'verb', 20)) {
      if (m.idx !== tup.v) pushMatch({ ...tup, v: m.idx }, 'verb', m.matchKind);
    }
    for (const m of findFuzzySlotMatches(codec, words[2], 'adj', 20)) {
      if (m.idx !== tup.a) pushMatch({ ...tup, a: m.idx }, 'adj', m.matchKind);
    }
    for (const m of findFuzzySlotMatches(codec, words[3], 'noun', 24)) {
      if (m.idx !== tup.n2 && m.idx !== tup.n1) pushMatch({ ...tup, n2: m.idx }, 'noun2', m.matchKind);
    }
  } else if (tup.template === 2) {
    for (const m of findFuzzySlotMatches(codec, words[0], 'noun', 24)) {
      if (m.idx !== tup.n1 && m.idx !== tup.n2) pushMatch({ ...tup, n1: m.idx }, 'noun1', m.matchKind);
    }
    for (const m of findFuzzySlotMatches(codec, words[1], 'adv', 16)) {
      if (m.idx !== tup.adv) pushMatch({ ...tup, adv: m.idx }, 'adv', m.matchKind);
    }
    for (const m of findFuzzySlotMatches(codec, words[2], 'verb', 20)) {
      if (m.idx !== tup.v) pushMatch({ ...tup, v: m.idx }, 'verb', m.matchKind);
    }
    for (const m of findFuzzySlotMatches(codec, words[3], 'noun', 24)) {
      if (m.idx !== tup.n2 && m.idx !== tup.n1) pushMatch({ ...tup, n2: m.idx }, 'noun2', m.matchKind);
    }
  } else if (tup.template === 3) {
    const aR1 = codec.packer.aR1;
    for (const m of findFuzzySlotMatches(codec, words[0], 'adj', 18, (i) => i < aR1)) {
      if (m.idx !== tup.a1) pushMatch({ ...tup, a1: m.idx }, 'adj1', m.matchKind);
    }
    for (const m of findFuzzySlotMatches(codec, words[1], 'adj', 18, (i) => i >= aR1)) {
      if (m.idx !== tup.a2) pushMatch({ ...tup, a2: m.idx }, 'adj2', m.matchKind);
    }
    for (const m of findFuzzySlotMatches(codec, words[2], 'noun', 24)) {
      if (m.idx !== tup.n) pushMatch({ ...tup, n: m.idx }, 'noun', m.matchKind);
    }
    for (const m of findFuzzySlotMatches(codec, words[3], 'verbIntr', 18)) {
      if (m.idx !== tup.vi) pushMatch({ ...tup, vi: m.idx }, 'verbIntr', m.matchKind);
    }
  } else if (tup.template === 4) {
    for (const m of findFuzzySlotMatches(codec, words[0], 'adj', 20)) {
      if (m.idx !== tup.a) pushMatch({ ...tup, a: m.idx }, 'adj', m.matchKind);
    }
    for (const m of findFuzzySlotMatches(codec, words[1], 'noun', 24)) {
      if (m.idx !== tup.n1 && m.idx !== tup.n2) pushMatch({ ...tup, n1: m.idx }, 'noun1', m.matchKind);
    }
    for (const m of findFuzzySlotMatches(codec, words[2], 'prep', 10)) {
      if (m.idx !== tup.p) pushMatch({ ...tup, p: m.idx }, 'prep', m.matchKind);
    }
    for (const m of findFuzzySlotMatches(codec, words[3], 'noun', 24)) {
      if (m.idx !== tup.n2 && m.idx !== tup.n1) pushMatch({ ...tup, n2: m.idx }, 'noun2', m.matchKind);
    }
  }

  return sortByDistance(out);
}

/**
 * Parse a 4-word (or spoken-article 5-7 word) input with normalization, spoken-article stripping,
 * 4-template transposition repair, N1/N2 swap detection, and 1-word orthographic + 1-phoneme recovery.
 *
 * @param {import('./codec.js').FourWordsCodec} codec
 * @param {string} input
 * @param {{ lat: number, lon: number } | null} focusCoord
 */
export function parsePhrase(codec, input, focusCoord = null) {
  const rawTokens = normalizeTokens(input);
  const { tokens, strippedArticles } = stripSpokenArticles(rawTokens);
  if (tokens.length !== 4) {
    return { tokens: rawTokens, status: 'not_four_words', primary: null, suggestions: [] };
  }

  const classified = tokens.map((tok, pos) => ({ ...codec.classifyToken(tok), pos }));
  const unknown = classified.filter((c) => c.slot === null);

  // Case 1: All 4 tokens recognized across the 6 disjoint slots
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
      if (!isCanonicalOrder && focusCoord) {
        sortByDistance(results);
      } else if (results.length > 1 && focusCoord) {
        const [first, ...rest] = results;
        sortByDistance(rest);
        results.splice(0, results.length, first, ...rest);
      }
      const status = isCanonicalOrder
        ? strippedArticles
          ? 'repaired_spoken_articles'
          : 'exact'
        : 'repaired_transposition';
      return {
        tokens,
        status,
        primary: results[0],
        suggestions: results.slice(1, 8),
      };
    }

    // What if all 4 words are known words, but 1 word landed in the WRONG slot because of a
    // 1-char typo or 1-phoneme speech confusion (e.g., valid noun heard in place of a verb)?
    // Try replacing each of the 4 positions with a missing-slot fuzzy/phonetic candidate!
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

  // Case 2: Exactly 1 unrecognized word — infer missing slot(s) across all 4 templates!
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
  const bySlot = { prep: [], adv: [], adj: [], verb: [], verbIntr: [], noun: [] };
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
  const nAdv = bySlot.adv.length;
  const nVi = bySlot.verbIntr.length;
  const nP = bySlot.prep.length;
  const aR1 = codec.packer.aR1;

  // 1. {noun: 2, verb: 1} -> missing adj (T1) OR adv (T2)
  if (nN === 2 && nV === 1 && bySlot.noun[0].idx !== bySlot.noun[1].idx) {
    const [n1, n2] = [bySlot.noun[0].idx, bySlot.noun[1].idx];
    const v = bySlot.verb[0].idx;
    for (const m of findFuzzySlotMatches(codec, bad.tok, 'adj', 25)) {
      pushPair((x, y) => ({ template: 1, n1: x, v, a: m.idx, n2: y }), n1, n2, m.matchKind === 'phonetic' ? 'phonetic_adj' : 'fuzzy_adj');
    }
    for (const m of findFuzzySlotMatches(codec, bad.tok, 'adv', 20)) {
      pushPair((x, y) => ({ template: 2, n1: x, adv: m.idx, v, n2: y }), n1, n2, m.matchKind === 'phonetic' ? 'phonetic_adv' : 'fuzzy_adv');
    }
  }
  // 2. {noun: 1, verb: 1, adj: 1} -> missing noun (T1)
  if (nN === 1 && nV === 1 && nA === 1) {
    const knownN = bySlot.noun[0];
    const v = bySlot.verb[0].idx;
    const a = bySlot.adj[0].idx;
    const badFirst = bad.pos < knownN.pos;
    for (const m of findFuzzySlotMatches(codec, bad.tok, 'noun', 40)) {
      const x = badFirst ? m.idx : knownN.idx;
      const y = badFirst ? knownN.idx : m.idx;
      pushPair((p1, p2) => ({ template: 1, n1: p1, v, a, n2: p2 }), x, y, m.matchKind === 'phonetic' ? 'phonetic_noun' : 'fuzzy_noun');
    }
  }
  // 3. {adj: 1, noun: 2} -> missing verb (T1) OR prep (T4)
  if (nA === 1 && nN === 2 && bySlot.noun[0].idx !== bySlot.noun[1].idx) {
    const [n1, n2] = [bySlot.noun[0].idx, bySlot.noun[1].idx];
    const a = bySlot.adj[0].idx;
    for (const m of findFuzzySlotMatches(codec, bad.tok, 'verb', 25)) {
      pushPair((x, y) => ({ template: 1, n1: x, v: m.idx, a, n2: y }), n1, n2, m.matchKind === 'phonetic' ? 'phonetic_verb' : 'fuzzy_verb');
    }
    for (const m of findFuzzySlotMatches(codec, bad.tok, 'prep', 10)) {
      pushPair((x, y) => ({ template: 4, a, n1: x, p: m.idx, n2: y }), n1, n2, m.matchKind === 'phonetic' ? 'phonetic_prep' : 'fuzzy_prep');
    }
  }
  // 4. {noun: 1, adv: 1, verb: 1} -> missing noun (T2)
  if (nN === 1 && nAdv === 1 && nV === 1) {
    const knownN = bySlot.noun[0];
    const adv = bySlot.adv[0].idx;
    const v = bySlot.verb[0].idx;
    const badFirst = bad.pos < knownN.pos;
    for (const m of findFuzzySlotMatches(codec, bad.tok, 'noun', 40)) {
      const x = badFirst ? m.idx : knownN.idx;
      const y = badFirst ? knownN.idx : m.idx;
      pushPair((p1, p2) => ({ template: 2, n1: p1, adv, v, n2: p2 }), x, y, m.matchKind === 'phonetic' ? 'phonetic_noun' : 'fuzzy_noun');
    }
  }
  // 5. {noun: 2, adv: 1} -> missing verb (T2)
  if (nN === 2 && nAdv === 1 && bySlot.noun[0].idx !== bySlot.noun[1].idx) {
    const [n1, n2] = [bySlot.noun[0].idx, bySlot.noun[1].idx];
    const adv = bySlot.adv[0].idx;
    for (const m of findFuzzySlotMatches(codec, bad.tok, 'verb', 25)) {
      pushPair((x, y) => ({ template: 2, n1: x, adv, v: m.idx, n2: y }), n1, n2, m.matchKind === 'phonetic' ? 'phonetic_verb' : 'fuzzy_verb');
    }
  }
  // 6. {adj: 2, noun: 1} -> missing verbIntr (T3)
  if (nA === 2 && nN === 1) {
    const r1 = bySlot.adj.filter((x) => x.idx < aR1);
    const r2 = bySlot.adj.filter((x) => x.idx >= aR1);
    if (r1.length === 1 && r2.length === 1) {
      for (const m of findFuzzySlotMatches(codec, bad.tok, 'verbIntr', 25)) {
        pushDec({ template: 3, a1: r1[0].idx, a2: r2[0].idx, n: bySlot.noun[0].idx, vi: m.idx }, m.matchKind === 'phonetic' ? 'phonetic_verbIntr' : 'fuzzy_verbIntr');
      }
    }
  }
  // 7. {adj: 2, verbIntr: 1} -> missing noun (T3)
  if (nA === 2 && nVi === 1) {
    const r1 = bySlot.adj.filter((x) => x.idx < aR1);
    const r2 = bySlot.adj.filter((x) => x.idx >= aR1);
    if (r1.length === 1 && r2.length === 1) {
      for (const m of findFuzzySlotMatches(codec, bad.tok, 'noun', 40)) {
        pushDec({ template: 3, a1: r1[0].idx, a2: r2[0].idx, n: m.idx, vi: bySlot.verbIntr[0].idx }, m.matchKind === 'phonetic' ? 'phonetic_noun' : 'fuzzy_noun');
      }
    }
  }
  // 8. {adj: 1, noun: 1, verbIntr: 1} -> missing other Royal adj (T3)
  if (nA === 1 && nN === 1 && nVi === 1) {
    const knownA = bySlot.adj[0].idx;
    const needR1 = knownA >= aR1;
    const filter = needR1 ? (i) => i < aR1 : (i) => i >= aR1;
    for (const m of findFuzzySlotMatches(codec, bad.tok, 'adj', 25, filter)) {
      const a1 = needR1 ? m.idx : knownA;
      const a2 = needR1 ? knownA : m.idx;
      pushDec({ template: 3, a1, a2, n: bySlot.noun[0].idx, vi: bySlot.verbIntr[0].idx }, m.matchKind === 'phonetic' ? 'phonetic_adj' : 'fuzzy_adj');
    }
  }
  // 9. {noun: 2, prep: 1} -> missing adj (T4)
  if (nN === 2 && nP === 1 && bySlot.noun[0].idx !== bySlot.noun[1].idx) {
    const [n1, n2] = [bySlot.noun[0].idx, bySlot.noun[1].idx];
    const p = bySlot.prep[0].idx;
    for (const m of findFuzzySlotMatches(codec, bad.tok, 'adj', 25)) {
      pushPair((x, y) => ({ template: 4, a: m.idx, n1: x, p, n2: y }), n1, n2, m.matchKind === 'phonetic' ? 'phonetic_adj' : 'fuzzy_adj');
    }
  }
  // 10. {adj: 1, noun: 1, prep: 1} -> missing noun (T4)
  if (nA === 1 && nN === 1 && nP === 1) {
    const knownN = bySlot.noun[0];
    const a = bySlot.adj[0].idx;
    const p = bySlot.prep[0].idx;
    const badFirst = bad.pos < knownN.pos;
    for (const m of findFuzzySlotMatches(codec, bad.tok, 'noun', 40)) {
      const x = badFirst ? m.idx : knownN.idx;
      const y = badFirst ? knownN.idx : m.idx;
      pushPair((p1, p2) => ({ template: 4, a, n1: p1, p, n2: p2 }), x, y, m.matchKind === 'phonetic' ? 'phonetic_noun' : 'fuzzy_noun');
    }
  }

  return candidates;
}
