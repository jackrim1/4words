/**
 * v0.2 Mental Imagery, Speech Clarity & Sentence-ness Metrics + Exact 4-Template Top-1000 / Bottom-1000 Calculator
 *
 * Pure ES module (zero external dependencies) for fast integration into `npm test`,
 * designed to run alongside the neural GPT-2 sentence-ness & visual-caption evaluator
 * (`scripts/eval_habited_sentences.py`).
 *
 * Supports ALL 4 strictly POS-disjoint Option B templates:
 *   T1 (SVO-Adj)     : N1 + V_tr + Adj + N2
 *   T2 (SVO-Adv)     : N1 + Adv + V_tr + N2
 *   T3 (Royal-Intr)  : Adj1(R1) + Adj2(R2) + N + V_intr
 *   T4 (Spatial-Prep): Adj + N1 + Prep + N2
 */

import fs from 'node:fs';
import path from 'node:path';

const VOWEL_PHONES = new Set([
  'AA', 'AE', 'AH', 'AO', 'AW', 'AY', 'EH', 'ER', 'EY',
  'IH', 'IY', 'OW', 'OY', 'UH', 'UW',
]);

export const PREDICATIVE_OR_AWKWARD_ADJS = new Set([
  'alive', 'alone', 'ahead', 'afloat', 'adrift', 'ablaze', 'aglow', 'asleep',
  'awake', 'aware', 'able', 'glad', 'sure', 'ready', 'absent', 'immune',
  'okay', 'just', 'even', 'far', 'near', 'outside', 'nearby', 'upward',
  'prior', 'past', 'mere', 'mid', 'hind', 'left', 'still', 'close',
  'present', 'likely', 'possible', 'similar', 'different', 'opposite',
  'separate', 'partial', 'serial', 'maximum', 'valid', 'correct', 'false',
  'urgent', 'annual', 'daily', 'nightly', 'utmost', 'scant', 'dual',
  'amateur', 'retail', 'entire', 'whole', 'cymbal', 'soybean', 'timber',
  'fawn', 'ocean', 'berry', 'roast', 'cream', 'august', 'frank', 'minute',
  'fleet', 'level', 'novel', 'custom', 'turbo', 'zen',
]);

export const NON_CONCRETE_NP_VERBS = new Set([
  'wished', 'resumed', 'paced', 'implied', 'defined', 'derived', 'deferred',
  'postponed', 'revoked', 'repealed', 'voided', 'vowed', 'vouched', 'convened',
  'enlisted', 'waged', 'taxed', 'timed', 'spaced', 'toned', 'lined', 'spruced',
  'recapped', 'outgrew', 'exceeded', 'lessened', 'prolonged', 'deducted',
  'deterred', 'submitted', 'consulted', 'fathomed', 'attained', 'devoted',
  'ensured', 'endowed', 'opposed', 'resolved', 'revised', 'repeated',
  'promoted', 'qualified', 'executed', 'disclosed', 'refuted', 'dictated',
  'reckoned', 'pretended', 'remembered', 'forgot', 'forgave', 'obeyed',
  'practiced', 'analyzed', 'devised', 'invented', 'expected', 'decided',
  'realized', 'assumed', 'preferred', 'announced', 'declared', 'blessed',
  'cheered', 'praised', 'thanked', 'welcomed', 'invited', 'greeted', 'hired',
  'visited', 'celebrated', 'amused', 'coaxed', 'nurtured', 'pampered',
  'fended', 'rummaged',
]);

export const KNOWN_NOUN_LEAKS = new Set([
  'climber', 'commando', 'teamster', 'quitter', 'nonsmoker', 'meddler',
  'pundit', 'baptizer', 'highlander', 'klutz', 'dunce', 'madame', 'castaway',
  'halfback', 'sportscaster', 'gatherer', 'piercer', 'plasterer', 'handler',
  'bundler', 'bidder', 'picker', 'giver', 'coder', 'crafter', 'nominee',
  'speeder', 'poser', 'exile', 'ghetto', 'poo', 'racism', 'spasm', 'wedgie',
  'eyebath', 'moonshine', 'ebay', 'xbox', 'skype', 'ipod', 'rolex', 'lego',
  'velcro', 'xerox', 'polaroid', 'vaseline', 'humvee', 'jetski', 'kwanza',
  'reword', 'encase', 'gamey', 'duh', 'poof', 'aloha', 'sooth', 'wort',
  'parole', 'coup', 'melatonin', 'trademark', 'ego', 'fest', 'stardom',
  'checkup', 'privacy', 'agency', 'insight', 'pension', 'luxury', 'password',
  'lather', 'lotion', 'soil', 'amino', 'ligature',
  'coroner', 'chaplain', 'clergy', 'informer', 'towhead', 'youtube',
  'wikipedia', 'facebook', 'stepparent', 'pothead', 'milkmaid', 'shipmate',
]);

export const NON_VISUAL_ADJS = new Set([
  'valid', 'correct', 'false', 'true', 'real', 'exact', 'proper', 'direct',
  'basic', 'normal', 'regular', 'standard', 'formal', 'official', 'legal',
  'digital', 'binary', 'fiscal', 'serial', 'annual', 'daily', 'nightly',
  'recent', 'current', 'prior', 'past', 'urgent', 'likely', 'possible',
  'similar', 'different', 'opposite', 'separate', 'partial', 'entire', 'whole',
  'maximum', 'minor', 'major', 'prime', 'common', 'usual', 'extra', 'local',
  'global', 'public', 'private', 'social', 'civic', 'naval', 'retail', 'amateur',
  'random', 'chosen', 'spoken', 'passive', 'immune', 'benign', 'utmost',
  'scant', 'dual', 'mere', 'mid', 'hind', 'left', 'still', 'close', 'just',
  'even', 'okay', 'able', 'sure', 'ready', 'aware', 'absent', 'alone', 'alive',
  'ahead', 'far', 'near', 'outside', 'nearby', 'upward', 'ironic', 'crucial',
  'mundane', 'thorough', 'adequate', 'logical', 'typical', 'specific', 'diverse',
  'frequent', 'concise', 'tactful', 'wishful', 'prudent', 'rational', 'earnest',
  'sincere', 'candid', 'shrewd', 'astute', 'fluent', 'adept', 'capable', 'worthy',
]);

export const SPELLING_TRICKY_RE =
  /(gn|kn|wr|ps|mn|ough|eigh|eau|que$|ette$|aire$|eur$|oir$|ois$|sche|tsch|rrh|ae|oe|ii|uu|ph)/;
export const SPELLING_EASY_PH_ALLOW = new Set([
  'phone', 'photo', 'dolphin', 'elephant', 'gopher', 'trophy', 'sphere', 'graph',
]);

function rpCodaKey(phones) {
  const out = [];
  for (let i = 0; i < phones.length; i++) {
    if (phones[i] === 'R' && (i + 1 === phones.length || !VOWEL_PHONES.has(phones[i + 1]))) continue;
    out.push(phones[i]);
  }
  return out.join(' ');
}

export function loadLexiconResources(rootDir) {
  const rawDir = path.join(rootDir, 'data/raw');
  const genDir = path.join(rootDir, 'data/generated');

  const readOpt = (fname) => {
    const p = path.join(genDir, fname);
    return fs.existsSync(p) ? fs.readFileSync(p, 'utf8').trim().split('\n') : [];
  };

  const preps = readOpt('prep.txt');
  const advs = readOpt('adv.txt');
  const adjs = readOpt('adj.txt');
  const verbs = readOpt('verb.txt');
  const verbsIntr = readOpt('verb_intr.txt');
  const nouns = readOpt('noun.txt');

  const brys = new Map();
  const brysLines = fs.readFileSync(path.join(rawDir, 'brysbaert_concreteness.tsv'), 'utf8').split(/\r?\n/);
  for (let i = 1; i < brysLines.length; i++) {
    const line = brysLines[i];
    if (!line) continue;
    const cols = line.split('\t');
    if (cols[1] !== '0') continue;
    brys.set(cols[0].trim().toLowerCase(), {
      conc: Number(cols[2]),
      concSd: Number(cols[3]),
      pk: Number(cols[6]),
      freq: Number(cols[7]),
      pos: cols[8],
    });
  }

  const sylMap = new Map();
  const pronMap = new Map();
  const rpMap = new Map();
  const cmuLines = fs.readFileSync(path.join(rawDir, 'cmudict.dict'), 'utf8').split(/\r?\n/);
  for (const line of cmuLines) {
    if (!line || line.startsWith(';;;')) continue;
    const parts = line.split('#')[0].trim().split(/\s+/);
    if (parts.length < 2) continue;
    const w = parts[0].replace(/\(\d+\)$/, '').toLowerCase();
    const phones = parts.slice(1).map((p) => p.replace(/[012]$/, ''));
    let s = 0;
    for (const ph of phones) if (VOWEL_PHONES.has(ph)) s++;
    if (!sylMap.has(w) || s < sylMap.get(w)) sylMap.set(w, s);
    const pStr = phones.join(' ');
    const rpStr = rpCodaKey(phones);
    if (!pronMap.has(w)) pronMap.set(w, []);
    pronMap.get(w).push(pStr);
    if (!rpMap.has(w)) rpMap.set(w, []);
    rpMap.get(w).push(rpStr);
  }

  // Detect any US or UK-RP homophones across ALL 6 active wordlists
  const allWordSlots = [
    ['prep', preps],
    ['adv', advs],
    ['adj', adjs],
    ['verb', verbs],
    ['verb_intr', verbsIntr],
    ['noun', nouns],
  ];
  const pronOwners = new Map();
  for (const [slot, list] of allWordSlots) {
    for (const w of list) {
      const us = pronMap.get(w) || [];
      const rp = rpMap.get(w) || [];
      for (const p of us) {
        const k = `US:${p}`;
        if (!pronOwners.has(k)) pronOwners.set(k, new Set());
        pronOwners.get(k).add(`${slot}:${w}`);
      }
      for (const p of rp) {
        const k = `RP:${p}`;
        if (!pronOwners.has(k)) pronOwners.set(k, new Set());
        pronOwners.get(k).add(`${slot}:${w}`);
      }
    }
  }
  const crossHomophoneWords = new Set();
  for (const owners of pronOwners.values()) {
    const uniqWords = new Set([...owners].map((x) => x.split(':')[1]));
    if (uniqWords.size > 1) {
      for (const w of uniqWords) crossHomophoneWords.add(w);
    }
  }

  return { preps, advs, adjs, verbs, verbsIntr, nouns, brys, sylMap, pronMap, crossHomophoneWords };
}

export function syllableCount(word, sylMap) {
  if (sylMap.has(word)) return sylMap.get(word);
  const m = word.match(/[aeiouy]+/g);
  return m ? m.length : 1;
}

export function verbLookup(verb, brys) {
  const direct = brys.get(verb);
  if (direct && direct.pos === 'Verb') return direct;
  const stems = [];
  if (verb.endsWith('ied')) stems.push(verb.slice(0, -3) + 'y');
  else if (verb.endsWith('ed')) {
    const b = verb.slice(0, -2);
    stems.push(b, `${b}e`);
    if (b.length >= 2 && b[b.length - 1] === b[b.length - 2]) stems.push(b.slice(0, -1));
  }
  const vStems = stems.map((s) => brys.get(s)).filter((d) => d && d.pos === 'Verb');
  if (vStems.length > 0) {
    vStems.sort((a, b) => b.freq - a.freq);
    return vStems[0];
  }
  return direct || null;
}

export function verbStems(verb) {
  const out = new Set([verb]);
  if (verb.endsWith('ied')) {
    out.add(verb.slice(0, -3) + 'y');
  } else if (verb.endsWith('ed')) {
    const b = verb.slice(0, -2);
    out.add(b);
    out.add(`${b}e`);
    if (b.length >= 2 && b[b.length - 1] === b[b.length - 2]) out.add(b.slice(0, -1));
  }
  return out;
}

/**
 * Compute Mental Imagery (0..100) and Speech Clarity (0..100) scores for ANY 4-word phrase
 * across all 4 POS-disjoint templates.
 */
export function evaluateImageryAndSpeech({
  words,
  template = 1,
  nounIndices = [],
  adjWords = [],
  verbWord = null,
  inanimateAgentClash = false,
  predicativeAdjClash = false,
  nonNpVerbClash = false,
  abstractOrLeakClash = false,
  sameRootClash = false,
  isAnimSubj = false,
  isForceOrVehSubj = false,
}, res) {
  const nounWords = nounIndices.map((idx) => res.nouns[idx]);
  const nounEntries = nounWords.map((w) => res.brys.get(w));

  // 1. Concrete Visual Anchor Strength (0..35)
  const concVals = nounEntries.map((d) => d?.conc ?? 3.0);
  const avgConc = concVals.reduce((a, b) => a + b, 0) / Math.max(1, concVals.length);
  const minConc = Math.min(...concVals);
  let anchorPts = Math.max(0, Math.min(35, ((avgConc - 2.2) / 2.6) * 35));
  if (minConc < 3.5) anchorPts = Math.max(0, anchorPts - (3.5 - minConc) * 14);

  // 2. Inter-Rater Image Consensus via Brysbaert Conc.SD (0..15)
  const sdVals = nounEntries.map((d) => (d && Number.isFinite(d.concSd) ? d.concSd : 1.1));
  const avgSd = sdVals.reduce((a, b) => a + b, 0) / Math.max(1, sdVals.length);
  const consensusPts = Math.max(0, Math.min(15, ((1.45 - avgSd) / 0.95) * 15));

  // 3. Visual Depictability / Scene Drawability (0..25)
  let relationPts = 12;
  if (template === 3 || template === 4) {
    relationPts = 12; // Intransitive visual state or spatial preposition is directly drawable!
  } else {
    if (inanimateAgentClash) relationPts -= 9;
    if (nonNpVerbClash) relationPts -= 8;
    if (verbWord && res.brys.get(verbWord)?.conc < 2.8) relationPts -= 3;
  }
  relationPts = Math.max(0, relationPts);

  let modPts = 13;
  if (template === 2) {
    modPts = 11; // Crisp physical/motion manner adverb
  } else {
    const nonVisualCnt = adjWords.filter((w) => NON_VISUAL_ADJS.has(w)).length;
    if (predicativeAdjClash) modPts -= 9;
    modPts -= nonVisualCnt * 5;
  }
  modPts = Math.max(0, modPts);

  // 4. Vivid Scene Unity & Working-Memory Memorability (0..25)
  let unityPts = 0;
  if (template === 4) unityPts += 10; // Spatial Method-of-Loci scene!
  else if (template === 3) unityPts += 10; // Single-subject visual state/action!
  else if (isAnimSubj) unityPts += 10;
  else if (isForceOrVehSubj) unityPts += 8;
  else if (!inanimateAgentClash) unityPts += 6; // Strictly physical spatial/optical verb!

  const pks = words.map((w) => {
    const d = res.brys.get(w) || verbLookup(w, res.brys);
    return d?.pk ?? 0.94;
  });
  const pkAll95 = pks.every((p) => p >= 0.95);
  const pkAvg = pks.reduce((a, b) => a + b, 0) / 4;
  unityPts += pkAll95 ? 8 : Math.max(0, Math.min(7, ((pkAvg - 0.8) / 0.19) * 7));

  let chunkPts = 7;
  if (words.some((w) => w.length >= 10)) chunkPts -= 3;
  else if (words.filter((w) => w.length >= 8).length >= 2) chunkPts -= 2;
  if (sameRootClash) chunkPts -= 4;
  if (abstractOrLeakClash) chunkPts -= 5;
  unityPts += Math.max(0, chunkPts);

  const mentalImagery = Math.max(0, Math.min(100, anchorPts + consensusPts + relationPts + modPts + unityPts));

  // === SPEECH CLARITY SCORE (0..100) ===
  const syls = words.map((w) => syllableCount(w, res.sylMap));
  const avgSyl = syls.reduce((a, b) => a + b, 0) / 4;
  const maxSyl = Math.max(...syls);
  let sylPts = Math.max(0, Math.min(35, ((2.8 - avgSyl) / 1.5) * 35));
  if (maxSyl >= 4) sylPts = Math.max(0, sylPts - 10);

  const hasCrossHomophone = words.some((w) => res.crossHomophoneWords?.has(w));
  const missingCmu = words.filter((w) => !res.pronMap?.has(w)).length;
  let phonPts = 25 - (hasCrossHomophone ? 18 : 0) - missingCmu * 4;
  phonPts = Math.max(0, phonPts);

  const trickySpellingCount = words.filter(
    (w) => SPELLING_TRICKY_RE.test(w) && !SPELLING_EASY_PH_ALLOW.has(w)
  ).length;
  const lenPen = words.filter((w) => w.length >= 9).length * 4;
  const spellPts = Math.max(0, 25 - trickySpellingCount * 10 - lenPen);

  let acousticPts = 15;
  if (sameRootClash) acousticPts -= 10;
  const prons0 = words.map((w) => res.pronMap?.get(w)?.[0] || '');
  for (let i = 0; i < 4; i++) {
    for (let j = i + 1; j < 4; j++) {
      if (prons0[i] && prons0[i] === prons0[j]) acousticPts -= 15;
    }
  }
  acousticPts = Math.max(0, acousticPts);

  const speechClarity = Math.max(0, Math.min(100, sylPts + phonPts + spellPts + acousticPts));

  return {
    mentalImagery: Number(mentalImagery.toFixed(1)),
    speechClarity: Number(speechClarity.toFixed(1)),
    anchorPts: Number(anchorPts.toFixed(1)),
    consensusPts: Number(consensusPts.toFixed(1)),
    depictPts: Number((relationPts + modPts).toFixed(1)),
    unityPts: Number(unityPts.toFixed(1)),
    avgConcSd: Number(avgSd.toFixed(2)),
    hasCrossHomophone,
    trickySpelling: trickySpellingCount > 0,
    maxSyl,
    nonVisualAdj: adjWords.some((w) => NON_VISUAL_ADJS.has(w)),
  };
}

/**
 * Evaluate full structural, Mental Imagery & Speech Clarity diagnostics on ANY v0.2 4-template tuple.
 */
export function diagnosePhrase(indices, res, packer = null) {
  const t = indices.template ?? 1;
  const vPhysEnd = packer?.vPhys ?? 100;
  const nAnimEnd = 300;
  const nAgentEnd = 480;

  let words, nounIndices, adjWords, verbWord = null;
  let isAnimSubj = false;
  let isForceOrVehSubj = false;
  let inanimateAgentClash = false;
  let predicativeAdjClash = false;
  let nonNpVerbClash = false;
  let sameRootClash = false;
  let dpScoreSum = null;

  if (t === 1) {
    const { n1, v, a, n2 } = indices;
    const wN1 = res.nouns[n1], wV = res.verbs[v], wA = res.adjs[a], wN2 = res.nouns[n2];
    words = [wN1, wV, wA, wN2];
    nounIndices = [n1, n2];
    adjWords = [wA];
    verbWord = wV;
    isAnimSubj = n1 < nAnimEnd;
    isForceOrVehSubj = n1 >= nAnimEnd && n1 < nAgentEnd;
    inanimateAgentClash = n1 >= nAgentEnd && v >= vPhysEnd;
    predicativeAdjClash = PREDICATIVE_OR_AWKWARD_ADJS.has(wA);
    nonNpVerbClash = NON_CONCRETE_NP_VERBS.has(wV);
    const st = verbStems(wV);
    sameRootClash = st.has(wN1) || st.has(wN2);
  } else if (t === 2) {
    const { n1, adv, v, n2 } = indices;
    const wN1 = res.nouns[n1], wAdv = res.advs[adv], wV = res.verbs[v], wN2 = res.nouns[n2];
    words = [wN1, wAdv, wV, wN2];
    nounIndices = [n1, n2];
    adjWords = [];
    verbWord = wV;
    isAnimSubj = n1 < nAnimEnd;
    isForceOrVehSubj = n1 >= nAnimEnd && n1 < nAgentEnd;
    inanimateAgentClash = n1 >= nAgentEnd && v >= vPhysEnd;
    nonNpVerbClash = NON_CONCRETE_NP_VERBS.has(wV);
    const st = verbStems(wV);
    sameRootClash = st.has(wN1) || st.has(wN2);
  } else if (t === 3) {
    const { a1, a2, n, vi } = indices;
    const wA1 = res.adjs[a1], wA2 = res.adjs[a2], wN = res.nouns[n], wVi = res.verbsIntr[vi];
    words = [wA1, wA2, wN, wVi];
    nounIndices = [n];
    adjWords = [wA1, wA2];
    verbWord = wVi;
    isAnimSubj = n < nAnimEnd;
    isForceOrVehSubj = n >= nAnimEnd && n < nAgentEnd;
    predicativeAdjClash = PREDICATIVE_OR_AWKWARD_ADJS.has(wA1) || PREDICATIVE_OR_AWKWARD_ADJS.has(wA2);
    const st = verbStems(wVi);
    sameRootClash = st.has(wN);
  } else {
    const { a, n1, p, n2 } = indices;
    const wA = res.adjs[a], wN1 = res.nouns[n1], wP = res.preps[p], wN2 = res.nouns[n2];
    words = [wA, wN1, wP, wN2];
    nounIndices = [n1, n2];
    adjWords = [wA];
    isAnimSubj = n1 < nAnimEnd;
    isForceOrVehSubj = n1 >= nAnimEnd && n1 < nAgentEnd;
    predicativeAdjClash = PREDICATIVE_OR_AWKWARD_ADJS.has(wA);
  }

  if (packer) {
    const cls = packer.classifyTuple({ ...indices, template: t });
    dpScoreSum = cls.scoreSum;
  }

  const nounWords = nounIndices.map((idx) => res.nouns[idx]);
  const nounEntries = nounWords.map((w) => res.brys.get(w));
  const abstractOrLeakClash = nounWords.some((w, i) => {
    const d = nounEntries[i];
    return (d ? d.conc < 3.5 : false) || KNOWN_NOUN_LEAKS.has(w);
  });

  const anyClash =
    predicativeAdjClash ||
    inanimateAgentClash ||
    nonNpVerbClash ||
    abstractOrLeakClash ||
    sameRootClash;

  const lens = words.map((w) => w.length);
  const avgLen = (lens[0] + lens[1] + lens[2] + lens[3]) / 4;
  const avgSyl = words.reduce((acc, w) => acc + syllableCount(w, res.sylMap), 0) / 4;
  const nounConcAvg = nounEntries.reduce((acc, d) => acc + (d?.conc ?? 3.0), 0) / nounEntries.length;

  const pks = words.map((w) => (res.brys.get(w) || verbLookup(w, res.brys))?.pk ?? 0.94);
  const freqs = words.map((w) => (res.brys.get(w) || verbLookup(w, res.brys))?.freq ?? 30);

  const imgSpeech = evaluateImageryAndSpeech(
    {
      words,
      template: t,
      nounIndices,
      adjWords,
      verbWord,
      inanimateAgentClash,
      predicativeAdjClash,
      nonNpVerbClash,
      abstractOrLeakClash,
      sameRootClash,
      isAnimSubj,
      isForceOrVehSubj,
    },
    res
  );

  // Composite Sentence-ness + Imagery + Speech quality score (0..100+ scale)
  let score =
    imgSpeech.mentalImagery * 0.55 +
    imgSpeech.speechClarity * 0.25 +
    (dpScoreSum !== null ? dpScoreSum * 1.4 : 15);
  if (anyClash) score -= 20;

  return {
    phrase: words.join(' '),
    words,
    template: t,
    indices: { ...indices, template: t },
    dpScoreSum,
    score: Number(score.toFixed(2)),
    ...imgSpeech,
    avgLen,
    avgSyl,
    allLe8: lens.every((l) => l <= 8),
    allLe7: lens.every((l) => l <= 7),
    heavy2Ge8: lens.filter((l) => l >= 8).length >= 2,
    known95Count: pks.filter((p) => p >= 0.95).length,
    freq50Count: freqs.filter((f) => f >= 50).length,
    nounConcAvg,
    isAnimSubj,
    isForceOrVehSubj,
    predicativeAdjClash,
    inanimateAgentClash,
    nonNpVerbClash,
    abstractOrLeakClash,
    sameRootClash,
    anyClash,
  };
}

export function summarizeCohort(diags) {
  const n = diags.length;
  if (n === 0) return null;
  const mean = (fn) => diags.reduce((a, d) => a + fn(d), 0) / n;
  const pct = (fn) => (diags.filter(fn).length / n) * 100;
  const scores = diags.map((d) => d.score).sort((a, b) => a - b);
  const imgs = diags.map((d) => d.mentalImagery).sort((a, b) => a - b);
  const sps = diags.map((d) => d.speechClarity).sort((a, b) => a - b);
  const q = (arr, p) => arr[Math.min(n - 1, Math.max(0, Math.floor(p * (n - 1))))];

  const templateCounts = { 1: 0, 2: 0, 3: 0, 4: 0 };
  for (const d of diags) templateCounts[d.template] = (templateCounts[d.template] || 0) + 1;

  return {
    count: n,
    templateCounts,
    scoreMean: Number(mean((d) => d.score).toFixed(2)),
    scoreP10: q(scores, 0.1),
    scoreMedian: q(scores, 0.5),
    scoreP90: q(scores, 0.9),
    scoreMin: scores[0],
    scoreMax: scores[n - 1],
    mentalImageryMean: Number(mean((d) => d.mentalImagery).toFixed(1)),
    mentalImageryP10: q(imgs, 0.1),
    mentalImageryMedian: q(imgs, 0.5),
    mentalImageryP90: q(imgs, 0.9),
    vividImageryPct: Number(pct((d) => d.mentalImagery >= 75).toFixed(1)),
    weakImageryPct: Number(pct((d) => d.mentalImagery < 50).toFixed(1)),
    speechClarityMean: Number(mean((d) => d.speechClarity).toFixed(1)),
    speechClarityP10: q(sps, 0.1),
    speechClarityMedian: q(sps, 0.5),
    crossHomophonePct: Number(pct((d) => d.hasCrossHomophone).toFixed(1)),
    trickySpellingPct: Number(pct((d) => d.trickySpelling).toFixed(1)),
    avgWordLen: Number(mean((d) => d.avgLen).toFixed(2)),
    avgSyllables: Number(mean((d) => d.avgSyl).toFixed(2)),
    allLe8Pct: Number(pct((d) => d.allLe8).toFixed(1)),
    allLe7Pct: Number(pct((d) => d.allLe7).toFixed(1)),
    heavy2Ge8Pct: Number(pct((d) => d.heavy2Ge8).toFixed(1)),
    known95Pct: Number(((diags.reduce((a, d) => a + d.known95Count, 0) / (4 * n)) * 100).toFixed(1)),
    freq50Pct: Number(((diags.reduce((a, d) => a + d.freq50Count, 0) / (4 * n)) * 100).toFixed(1)),
    avgNounConc: Number(mean((d) => d.nounConcAvg).toFixed(2)),
    avgConcSd: Number(mean((d) => d.avgConcSd).toFixed(2)),
    animSubjPct: Number(pct((d) => d.isAnimSubj).toFixed(1)),
    animOrForceSubjPct: Number(pct((d) => d.isAnimSubj || d.isForceOrVehSubj).toFixed(1)),
    inanimateAgentClashPct: Number(pct((d) => d.inanimateAgentClash).toFixed(1)),
    predicativeAdjClashPct: Number(pct((d) => d.predicativeAdjClash).toFixed(1)),
    nonNpVerbClashPct: Number(pct((d) => d.nonNpVerbClash).toFixed(1)),
    abstractOrLeakPct: Number(pct((d) => d.abstractOrLeakClash).toFixed(1)),
    sameRootClashPct: Number(pct((d) => d.sameRootClash).toFixed(1)),
    clashFreePct: Number(pct((d) => !d.anyClash).toFixed(1)),
  };
}

/**
 * Compute Exact Tier 1A Top-K and Bottom-K valid sentences across ALL 4 POS-disjoint templates
 * inside the live NeuralFourTemplatePacker (`tier === 1`, exact 3-bit DP thresholds, N1 != N2).
 */
export function computeStructuralTopBottom(res, packer, { k = 1000, maxPerWord = 10 } = {}) {
  const nLim = packer.nT1A;

  // Per-word imagery + speech desirability score for selecting extreme candidates quickly
  const wordVal = (w, isNoun = false) => {
    const d = res.brys.get(w) || verbLookup(w, res.brys);
    const conc = d?.conc ?? (isNoun ? 3.5 : 3.2);
    const sd = d && Number.isFinite(d.concSd) ? d.concSd : 0.95;
    const syl = syllableCount(w, res.sylMap);
    const tricky = SPELLING_TRICKY_RE.test(w) && !SPELLING_EASY_PH_ALLOW.has(w) ? -12 : 0;
    const pk = (d?.pk ?? 0.94) >= 0.95 ? 4 : -4;
    return conc * 8 - sd * 8 - syl * 4 - Math.max(0, w.length - 5) * 1.5 + tricky + pk;
  };

  const nScores = new Float64Array(nLim);
  for (let i = 0; i < nLim; i++) nScores[i] = wordVal(res.nouns[i], true) + (i < 300 ? 6 : i < 480 ? 3 : 0);
  const aScores = new Float64Array(packer.aHab);
  for (let i = 0; i < packer.aHab; i++) aScores[i] = wordVal(res.adjs[i], false);
  const vScores = new Float64Array(packer.vHab);
  for (let i = 0; i < packer.vHab; i++) vScores[i] = wordVal(res.verbs[i], false);
  const viScores = new Float64Array(packer.viCnt);
  for (let i = 0; i < packer.viCnt; i++) viScores[i] = wordVal(res.verbsIntr[i], false);
  const advScores = new Float64Array(packer.advCnt);
  for (let i = 0; i < packer.advCnt; i++) advScores[i] = wordVal(res.advs[i], false);

  const sortIdx = (len, arr, desc, lo = 0) => {
    const out = [];
    for (let i = lo; i < len; i++) out.push(i);
    out.sort((x, y) => (desc ? arr[y] - arr[x] : arr[x] - arr[y]));
    return out;
  };

  function collectExtreme(desc) {
    const cands = [];
    const seen = new Set();
    const pushIfTier1 = (tup) => {
      if (tup.template !== 3 && tup.n1 === tup.n2) return;
      const cls = packer.classifyTuple(tup);
      if (cls.tier !== 1) return;
      const key =
        tup.template === 1
          ? `1:${tup.n1}:${tup.v}:${tup.a}:${tup.n2}`
          : tup.template === 2
            ? `2:${tup.n1}:${tup.adv}:${tup.v}:${tup.n2}`
            : tup.template === 3
              ? `3:${tup.a1}:${tup.a2}:${tup.n}:${tup.vi}`
              : `4:${tup.a}:${tup.n1}:${tup.p}:${tup.n2}`;
      if (seen.has(key)) return;
      seen.add(key);
      cands.push(diagnosePhrase(tup, res, packer));
    };

    // Extreme noun pools (include both Animate/Force & Object slices so ALL valid DP corners are explored!)
    const nPoolA = sortIdx(480, nScores, desc, 0).slice(0, 32);
    const nPoolO = sortIdx(nLim, nScores, desc, 480).slice(0, 48);
    const nPool = [...nPoolA, ...nPoolO];
    const n2Pool = sortIdx(nLim, nScores, desc, 0).slice(0, 64);

    const aR1Pool = sortIdx(packer.aR1, aScores, desc, 0).slice(0, 32);
    const aR2Pool = sortIdx(packer.aHab, aScores, desc, packer.aR1).slice(0, 32);
    const aPool = [...aR1Pool.slice(0, 22), ...aR2Pool.slice(0, 22)];
    const vPool = [...sortIdx(packer.vPhys, vScores, desc, 0).slice(0, 22), ...sortIdx(packer.vHab, vScores, desc, packer.vPhys).slice(0, 22)];
    const advPool = sortIdx(packer.advCnt, advScores, desc, 0).slice(0, 22);
    const viPool = sortIdx(packer.viCnt, viScores, desc, 0).slice(0, 28);

    // Template 1 (SVO-Adj)
    for (const v of vPool) {
      let addedV = 0;
      for (const n1 of nPool) {
        const s1 = packer.qNv[n1 * packer.vHab + v];
        if (s1 === 0) continue;
        if (desc && s1 < 6) continue;
        if (!desc && s1 > 4) continue;
        for (const n2 of n2Pool) {
          if (n1 === n2) continue;
          const s2 = packer.qVn[v * packer.nT1B + n2];
          if (s2 === 0) continue;
          if (desc && s2 < 6) continue;
          if (!desc && s1 + s2 > packer.t1aThresh[0] + 1) continue;
          for (const a of aPool) {
            const s3 = packer.qAn[a * packer.nT1B + n2];
            if (s3 === 0) continue;
            const sum = s1 + s2 + s3;
            if (sum < packer.t1aThresh[0]) continue;
            if (!desc && sum > packer.t1aThresh[0] + 1) continue;
            pushIfTier1({ template: 1, n1, v, a, n2 });
            addedV++;
            if (addedV >= 85) break;
          }
          if (addedV >= 85) break;
        }
        if (addedV >= 85) break;
      }
    }

    // Template 2 (SVO-Adv)
    for (const v of vPool.slice(0, 28)) {
      let addedV = 0;
      for (const n1 of nPool) {
        const s1 = packer.qNv[n1 * packer.vHab + v];
        if (s1 === 0) continue;
        if (desc && s1 < 6) continue;
        if (!desc && s1 > 4) continue;
        for (const n2 of n2Pool.slice(0, 48)) {
          if (n1 === n2) continue;
          const s2 = packer.qVn[v * packer.nT1B + n2];
          if (s2 === 0) continue;
          if (desc && s2 < 6) continue;
          for (const adv of advPool) {
            const s3 = packer.qAdvV[adv * packer.vHab + v];
            if (s3 === 0) continue;
            const sum = s1 + s2 + s3;
            if (sum < packer.t1aThresh[1]) continue;
            if (!desc && sum > packer.t1aThresh[1] + 1) continue;
            pushIfTier1({ template: 2, n1, adv, v, n2 });
            addedV++;
            if (addedV >= 45) break;
          }
          if (addedV >= 45) break;
        }
        if (addedV >= 45) break;
      }
    }

    // Template 3 (Royal-Intr)
    for (const n of nPool) {
      let addedN = 0;
      for (const vi of viPool) {
        const s3 = packer.qNvi[n * packer.viCnt + vi];
        if (s3 === 0) continue;
        if (desc && s3 < 6) continue;
        for (const a1 of aR1Pool.slice(0, 20)) {
          const s1 = packer.qAn[a1 * packer.nT1B + n];
          if (s1 === 0) continue;
          if (desc && s1 < 6) continue;
          for (const a2 of aR2Pool.slice(0, 20)) {
            const s2 = packer.qAn[a2 * packer.nT1B + n];
            if (s2 === 0) continue;
            const sum = s1 + s2 + s3;
            if (sum < packer.t1aThresh[2]) continue;
            if (!desc && sum > packer.t1aThresh[2] + 1) continue;
            pushIfTier1({ template: 3, a1, a2, n, vi });
            addedN++;
            if (addedN >= 35) break;
          }
          if (addedN >= 35) break;
        }
        if (addedN >= 35) break;
      }
    }

    // Template 4 (Spatial-Prep)
    for (let p = 0; p < packer.prepCnt; p++) {
      let addedP = 0;
      for (const n1 of nPool) {
        const s2 = packer.qN1p[n1 * packer.prepCnt + p];
        if (s2 === 0) continue;
        if (desc && s2 < 6) continue;
        for (const a of aPool.slice(0, 28)) {
          const s1 = packer.qAn[a * packer.nT1B + n1];
          if (s1 === 0) continue;
          if (desc && s1 < 6) continue;
          for (const n2 of n2Pool.slice(0, 48)) {
            if (n1 === n2) continue;
            const s3 = packer.qPn2[p * packer.nT1B + n2];
            if (s3 === 0) continue;
            const sum = s1 + s2 + s3;
            if (sum < packer.t1aThresh[3]) continue;
            if (!desc && sum > packer.t1aThresh[3] + 1) continue;
            pushIfTier1({ template: 4, a, n1, p, n2 });
            addedP++;
            if (addedP >= 75) break;
          }
          if (addedP >= 75) break;
        }
        if (addedP >= 75) break;
      }
    }

    cands.sort((x, y) => (desc ? y.score - x.score : x.score - y.score));

    // Diverse top-K selection (cap repeated words so Top/Bottom 1,000 span real diversity!)
    const out = [];
    const wordUsed = new Map();
    const pairUsed = new Map();
    for (const row of cands) {
      const pKey = `${row.words[0]}:${row.words[1]}`;
      if ((pairUsed.get(pKey) || 0) >= 6) continue;
      if (row.words.some((w) => (wordUsed.get(w) || 0) >= maxPerWord * 5)) continue;
      out.push(row);
      pairUsed.set(pKey, (pairUsed.get(pKey) || 0) + 1);
      for (const w of row.words) wordUsed.set(w, (wordUsed.get(w) || 0) + 1);
      if (out.length >= k) break;
    }
    // Relax caps if strictly needed to reach exact k
    if (out.length < k) {
      const picked = new Set(out.map((r) => r.phrase));
      for (const row of cands) {
        if (picked.has(row.phrase)) continue;
        out.push(row);
        picked.add(row.phrase);
        if (out.length >= k) break;
      }
    }
    return out;
  }

  return {
    top1000: collectExtreme(true),
    bottom1000: collectExtreme(false),
  };
}
