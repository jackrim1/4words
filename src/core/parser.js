/**
 * Stage 5: Resilient Parser & Auto-Suggest
 * Implements Section 4 Stage 5:
 *   1. Normalization: lowercase, trim, split on any non-alpha delimiter
 *   2. Automatic Transposition Repair: uses disjoint Adj / Verb / Noun sets to repair
 *      out-of-order phrases (e.g. "otter sleepy teapot balancing") + N1/N2 swap ranking
 *   3. Fuzzy Voice/Typo Recovery: Levenshtein-1 / adjacent-swap recovery within the single
 *      slot's wordlist, ranked by Haversine distance to a focus coordinate
 */

import { haversineMeters } from './grid.js';

export function normalizeTokens(input) {
  return String(input || '')
    .toLowerCase()
    .trim()
    .split(/[^a-z]+/)
    .filter(Boolean);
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
          // Allow single adjacent transposition (e.g., "otetr" vs "otter")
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

  // Length differs by 1: single insertion or deletion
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

function findFuzzySlotMatches(word, list, maxMatches = 25) {
  const matches = [];
  for (let i = 0; i < list.length; i++) {
    if (isEditDistanceAtMost1(word, list[i])) {
      matches.push(i);
      if (matches.length >= maxMatches) break;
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

/**
 * Parse a 4-word input with normalization, transposition repair, N1/N2 swap detection,
 * and 1-word Levenshtein-1 fuzzy recovery.
 *
 * @param {import('./codec.js').FourWordsCodec} codec
 * @param {string} input
 * @param {{ lat: number, lon: number } | null} focusCoord
 * @returns {{
 *   tokens: string[],
 *   status: 'exact' | 'repaired_transposition' | 'repaired_fuzzy' | 'not_four_words' | 'unrecognized',
 *   primary: object | null,
 *   suggestions: object[],
 * }}
 */
export function parsePhrase(codec, input, focusCoord = null) {
  const tokens = normalizeTokens(input);
  if (tokens.length !== 4) {
    return { tokens, status: 'not_four_words', primary: null, suggestions: [] };
  }

  // Classify each token into its unique disjoint slot (adj | verb | noun | null)
  const classified = tokens.map((tok, pos) => {
    const a = codec.adjIndex.get(tok);
    if (a !== undefined) return { tok, pos, slot: 'adj', idx: a };
    const v = codec.verbIndex.get(tok);
    if (v !== undefined) return { tok, pos, slot: 'verb', idx: v };
    const n = codec.nounIndex.get(tok);
    if (n !== undefined) return { tok, pos, slot: 'noun', idx: n };
    return { tok, pos, slot: null, idx: -1 };
  });

  const adjs = classified.filter((c) => c.slot === 'adj');
  const verbs = classified.filter((c) => c.slot === 'verb');
  const nouns = classified.filter((c) => c.slot === 'noun');
  const unknown = classified.filter((c) => c.slot === null);

  // Case 1: All 4 tokens recognized as exactly 1 Adj, 1 Verb(-ed), 2 distinct Nouns
  if (adjs.length === 1 && verbs.length === 1 && nouns.length === 2 && nouns[0].idx !== nouns[1].idx) {
    const isCanonicalOrder =
      classified[0].slot === 'noun' &&
      classified[1].slot === 'verb' &&
      classified[2].slot === 'adj' &&
      classified[3].slot === 'noun';

    const a = adjs[0].idx;
    const v = verbs[0].idx;
    const nFirst = nouns[0].idx;
    const nSecond = nouns[1].idx;

    const cand1 = codec.decodeTuple(a, nFirst, v, nSecond);
    const cand2 = codec.decodeTuple(a, nSecond, v, nFirst);

    const results = [];
    if (cand1) {
      results.push({
        ...attachDistance(cand1, focusCoord),
        repairType: isCanonicalOrder ? 'exact' : 'transposition',
      });
    }
    if (cand2) {
      results.push({
        ...attachDistance(cand2, focusCoord),
        repairType: isCanonicalOrder ? 'noun_swap' : 'transposition_noun_swap',
      });
    }

    // If canonical exact match lands > 500 km from focusCoord, also check nearby 1-word fuzzy typos!
    const primaryDist = results[0]?.distanceM;
    if (focusCoord && (primaryDist === undefined || primaryDist > 500_000)) {
      const fuzzyNearby = collectFuzzyCandidates(codec, a, nFirst, v, nSecond, tokens, focusCoord)
        .filter((c) => c.distanceM !== null && c.distanceM < 500_000);
      for (const f of fuzzyNearby) {
        if (!results.some((r) => r.phrase === f.phrase)) {
          results.push(f);
        }
      }
    }

    if (results.length > 0) {
      // For canonical order, keep exact match as primary unless a focus-ranked swap/fuzzy is requested
      if (!isCanonicalOrder && focusCoord) {
        sortByDistance(results);
      } else if (results.length > 1 && focusCoord) {
        // Keep exact primary first, sort alternate suggestions by distance
        const [first, ...rest] = results;
        sortByDistance(rest);
        results.splice(0, results.length, first, ...rest);
      }
      return {
        tokens,
        status: isCanonicalOrder ? 'exact' : 'repaired_transposition',
        primary: results[0],
        suggestions: results.slice(1, 8),
      };
    }
  }

  // Case 2: Exactly 1 unrecognized word — infer missing slot and run Levenshtein-1 within that slot!
  if (unknown.length === 1) {
    const bad = unknown[0];
    const candidates = [];

    if (adjs.length === 0 && verbs.length === 1 && nouns.length === 2 && nouns[0].idx !== nouns[1].idx) {
      const fuzzyAdjs = findFuzzySlotMatches(bad.tok, codec.adjs);
      for (const aIdx of fuzzyAdjs) {
        const d1 = codec.decodeTuple(aIdx, nouns[0].idx, verbs[0].idx, nouns[1].idx);
        if (d1) candidates.push({ ...attachDistance(d1, focusCoord), repairType: 'fuzzy_adj' });
        const d2 = codec.decodeTuple(aIdx, nouns[1].idx, verbs[0].idx, nouns[0].idx);
        if (d2) candidates.push({ ...attachDistance(d2, focusCoord), repairType: 'fuzzy_adj_swap' });
      }
    } else if (verbs.length === 0 && adjs.length === 1 && nouns.length === 2 && nouns[0].idx !== nouns[1].idx) {
      const fuzzyVerbs = findFuzzySlotMatches(bad.tok, codec.verbs);
      for (const vIdx of fuzzyVerbs) {
        const d1 = codec.decodeTuple(adjs[0].idx, nouns[0].idx, vIdx, nouns[1].idx);
        if (d1) candidates.push({ ...attachDistance(d1, focusCoord), repairType: 'fuzzy_verb' });
        const d2 = codec.decodeTuple(adjs[0].idx, nouns[1].idx, vIdx, nouns[0].idx);
        if (d2) candidates.push({ ...attachDistance(d2, focusCoord), repairType: 'fuzzy_verb_swap' });
      }
    } else if (nouns.length === 1 && adjs.length === 1 && verbs.length === 1) {
      const fuzzyNouns = findFuzzySlotMatches(bad.tok, codec.nouns, 40);
      const knownNoun = nouns[0];
      const badIsFirstNoun = bad.pos < knownNoun.pos;
      for (const nIdx of fuzzyNouns) {
        if (nIdx === knownNoun.idx) continue;
        const n1 = badIsFirstNoun ? nIdx : knownNoun.idx;
        const n2 = badIsFirstNoun ? knownNoun.idx : nIdx;
        const d1 = codec.decodeTuple(adjs[0].idx, n1, verbs[0].idx, n2);
        if (d1) candidates.push({ ...attachDistance(d1, focusCoord), repairType: 'fuzzy_noun' });
        const d2 = codec.decodeTuple(adjs[0].idx, n2, verbs[0].idx, n1);
        if (d2) candidates.push({ ...attachDistance(d2, focusCoord), repairType: 'fuzzy_noun_swap' });
      }
    }

    if (candidates.length > 0) {
      sortByDistance(candidates);
      const dedup = [];
      const seen = new Set();
      for (const c of candidates) {
        if (!seen.has(c.phrase)) {
          seen.add(c.phrase);
          dedup.push(c);
        }
      }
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

function collectFuzzyCandidates(codec, a, n1, v, n2, tokens, focusCoord) {
  // Canonical order: [n1, v, a, n2]
  const out = [];
  for (const fn1 of findFuzzySlotMatches(tokens[0], codec.nouns, 20)) {
    if (fn1 === n1 || fn1 === n2) continue;
    const d = codec.decodeTuple(a, fn1, v, n2);
    if (d) out.push({ ...attachDistance(d, focusCoord), repairType: 'fuzzy_noun1' });
  }
  for (const fv of findFuzzySlotMatches(tokens[1], codec.verbs, 15)) {
    if (fv === v) continue;
    const d = codec.decodeTuple(a, n1, fv, n2);
    if (d) out.push({ ...attachDistance(d, focusCoord), repairType: 'fuzzy_verb' });
  }
  for (const fa of findFuzzySlotMatches(tokens[2], codec.adjs, 15)) {
    if (fa === a) continue;
    const d = codec.decodeTuple(fa, n1, v, n2);
    if (d) out.push({ ...attachDistance(d, focusCoord), repairType: 'fuzzy_adj' });
  }
  for (const fn2 of findFuzzySlotMatches(tokens[3], codec.nouns, 20)) {
    if (fn2 === n2 || fn2 === n1) continue;
    const d = codec.decodeTuple(a, n1, v, fn2);
    if (d) out.push({ ...attachDistance(d, focusCoord), repairType: 'fuzzy_noun2' });
  }
  return sortByDistance(out);
}
