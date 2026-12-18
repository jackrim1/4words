/**
 * v0.3 Mental Imagery, Speech Clarity & Sentence-ness Metrics + Exact 5-Template Top-1000 / Bottom-1000 Calculator
 *
 * Pure ES module (zero external dependencies) for fast integration into `npm test`,
 * designed to run alongside the neural GPT-2 sentence-ness & visual-caption evaluator
 * (`scripts/eval_habited_sentences.py`).
 *
 * Supports ALL 5 adverb-free storybook POS-disjoint v0.3 templates:
 *   T1 (SVO-ObjAdj)  : N1 + V_tr + Adj + N2         (fox found warm cabin)
 *   T2 (SubjAdj-SVO) : Adj + N1 + V_tr + N2         (golden owl watched harbor)
 *   T3 (Royal-Intr)  : Adj1(R1) + Adj2(R2) + N + Vi (warm amber candle glowed)
 *   T4 (Spatial-L)   : Adj + N1 + Prep + N2         (copper lantern under bridge)
 *   T5 (Spatial-R)   : N1 + Prep + Adj + N2         (otter beside mossy pond)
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

export const PLURAL_ONLY_PREPS = new Set(['amid', 'among', 'between']);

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
    return fs.existsSync(p) ? fs.readFileSync(p, 'utf8').trim().split('\n').filter(Boolean) : [];
  };

  const preps = readOpt('prep.txt');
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

  // Supplement verified concrete animals absent from 2014 Brysbaert concreteness using
  // 4-dataset psycholinguistic norms (WordNet + SUBTLEX-UK + Kuperman AoA + Brysbaert 2019 Prevalence)
  const animalsTsvPath = path.join(genDir, 'animals_scored.tsv');
  if (fs.existsSync(animalsTsvPath)) {
    const aLines = fs.readFileSync(animalsTsvPath, 'utf8').split(/\r?\n/);
    const aHdr = aLines[0].split('\t');
    const iWord = aHdr.indexOf('word');
    const iPrev = aHdr.indexOf('prev_pk');
    const iKids = aHdr.indexOf('kids_freq');
    for (let i = 1; i < aLines.length; i++) {
      if (!aLines[i]) continue;
      const cols = aLines[i].split('\t');
      const w = cols[iWord];
      if (!w || brys.has(w)) continue;
      const prevPk = cols[iPrev] ? Number(cols[iPrev]) : 0.94;
      const kidsFreq = cols[iKids] ? Number(cols[iKids]) : 25;
      brys.set(w, {
        conc: 4.75,
        concSd: 0.55,
        pk: Number.isFinite(prevPk) ? Math.max(prevPk, 0.90) : 0.94,
        freq: Math.max(30, kidsFreq),
        pos: 'Noun',
      });
    }
  }

  // Supplement verified concrete verbs absent from 2014 Brysbaert concreteness using
  // 6-dataset + Lancaster Sensorimotor norms (`verbs_scored.tsv`)
  const verbsTsvPath = path.join(genDir, 'verbs_scored.tsv');
  if (fs.existsSync(verbsTsvPath)) {
    const vLines = fs.readFileSync(verbsTsvPath, 'utf8').split(/\r?\n/);
    const vHdr = vLines[0].split('\t');
    const iWord = vHdr.indexOf('word');
    const iPrev = vHdr.indexOf('prev_pk');
    const iKids = vHdr.indexOf('kids_freq');
    const iConc = vHdr.indexOf('conc_m');
    for (let i = 1; i < vLines.length; i++) {
      if (!vLines[i]) continue;
      const cols = vLines[i].split('\t');
      const w = cols[iWord];
      if (!w || brys.has(w)) continue;
      const prevPk = cols[iPrev] ? Number(cols[iPrev]) : 0.95;
      const kidsFreq = cols[iKids] ? Number(cols[iKids]) : 25;
      const concM = cols[iConc] ? Number(cols[iConc]) : 3.6;
      brys.set(w, {
        conc: Number.isFinite(concM) ? Math.max(concM, 3.2) : 3.6,
        concSd: 0.85,
        pk: Number.isFinite(prevPk) ? Math.max(prevPk, 0.92) : 0.95,
        freq: Math.max(25, kidsFreq),
        pos: 'Verb',
      });
    }
  }

  // Supplement verified concrete adjectives absent from 2014 Brysbaert concreteness using
  // 6-dataset + Lancaster Sensorimotor norms (`adjs_scored.tsv`)
  const adjsTsvPath = path.join(genDir, 'adjs_scored.tsv');
  if (fs.existsSync(adjsTsvPath)) {
    const jLines = fs.readFileSync(adjsTsvPath, 'utf8').split(/\r?\n/);
    const jHdr = jLines[0].split('\t');
    const iWord = jHdr.indexOf('word');
    const iPrev = jHdr.indexOf('prev_pk');
    const iKids = jHdr.indexOf('kids_freq');
    const iConc = jHdr.indexOf('conc_m');
    const iLanc = jHdr.indexOf('lanc_ext_p');
    for (let i = 1; i < jLines.length; i++) {
      if (!jLines[i]) continue;
      const cols = jLines[i].split('\t');
      const w = cols[iWord];
      if (!w || brys.has(w)) continue;
      const prevPk = cols[iPrev] ? Number(cols[iPrev]) : 0.95;
      const kidsFreq = cols[iKids] ? Number(cols[iKids]) : 25;
      const concM = cols[iConc] ? Number(cols[iConc]) : null;
      const lancP = cols[iLanc] ? Number(cols[iLanc]) : 3.5;
      const estConc = Number.isFinite(concM) ? concM : Math.min(4.6, Math.max(3.2, lancP));
      brys.set(w, {
        conc: estConc,
        concSd: 0.85,
        pk: Number.isFinite(prevPk) ? Math.max(prevPk, 0.92) : 0.95,
        freq: Math.max(25, kidsFreq),
        pos: 'Adjective',
      });
    }
  }

  // Supplement verified concrete nouns absent from 2014 Brysbaert concreteness using
  // 6-dataset + WordNet Supersense + Lancaster Sensorimotor norms (`nouns_scored.tsv`)
  const nounsTsvPath = path.join(genDir, 'nouns_scored.tsv');
  if (fs.existsSync(nounsTsvPath)) {
    const nLines = fs.readFileSync(nounsTsvPath, 'utf8').split(/\r?\n/);
    const nHdr = nLines[0].split('\t');
    const iWord = nHdr.indexOf('word');
    const iPrev = nHdr.indexOf('prev_pk');
    const iKids = nHdr.indexOf('kids_freq');
    const iConc = nHdr.indexOf('conc_m');
    const iLanc = nHdr.indexOf('lanc_vis');
    for (let i = 1; i < nLines.length; i++) {
      if (!nLines[i]) continue;
      const cols = nLines[i].split('\t');
      const w = cols[iWord];
      if (!w || brys.has(w)) continue;
      const prevPk = cols[iPrev] ? Number(cols[iPrev]) : 0.95;
      const kidsFreq = cols[iKids] ? Number(cols[iKids]) : 25;
      const concM = cols[iConc] ? Number(cols[iConc]) : null;
      const lancV = cols[iLanc] ? Number(cols[iLanc]) : 4.2;
      const estConc = Number.isFinite(concM) ? concM : Math.min(4.85, Math.max(4.0, lancV + 0.4));
      brys.set(w, {
        conc: estConc,
        concSd: 0.70,
        pk: Number.isFinite(prevPk) ? Math.max(prevPk, 0.92) : 0.95,
        freq: Math.max(25, kidsFreq),
        pos: 'Noun',
      });
    }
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

  // Detect any US or UK-RP homophones across ALL 5 active wordlists
  const allWordSlots = [
    ['prep', preps],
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

  return { preps, adjs, verbs, verbsIntr, nouns, brys, sylMap, pronMap, crossHomophoneWords };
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
 * across all 5 adverb-free storybook templates.
 */
export function evaluateImageryAndSpeech(
  {
    words,
    template = 1,
    nounIndices = [],
    adjWords = [],
    verbWord = null,
    inanimateAgentClash = false,
    predicativeAdjClash = false,
    nonNpVerbClash = false,
    pluralPrepClash = false,
    abstractOrLeakClash = false,
    sameRootClash = false,
    isAnimSubj = false,
    isForceOrVehSubj = false,
  },
  res
) {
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
  if (template === 4 || template === 5) {
    relationPts = pluralPrepClash ? 4 : 12; // Singular-grammatical spatial preposition is directly drawable!
  } else if (template === 3) {
    relationPts = 12; // Intransitive visual state/action is directly drawable!
  } else {
    if (inanimateAgentClash) relationPts -= 9;
    if (nonNpVerbClash) relationPts -= 8;
    if (verbWord && res.brys.get(verbWord)?.conc < 2.8) relationPts -= 3;
  }
  relationPts = Math.max(0, relationPts);

  let modPts = 13;
  const nonVisualCnt = adjWords.filter((w) => NON_VISUAL_ADJS.has(w)).length;
  if (predicativeAdjClash) modPts -= 9;
  modPts -= nonVisualCnt * 5;
  modPts = Math.max(0, modPts);

  // 4. Vivid Scene Unity & Working-Memory Memorability (0..25)
  let unityPts = 0;
  if (template === 4 || template === 5) unityPts += 10; // Spatial Method-of-Loci scene!
  else if (template === 3) unityPts += 10; // Single-subject visual state/action!
  else if (isAnimSubj) unityPts += 10;
  else if (isForceOrVehSubj) unityPts += 8;
  else if (!inanimateAgentClash) unityPts += 6;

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
 * Evaluate full structural, Mental Imagery & Speech Clarity diagnostics on ANY v0.3 5-template tuple.
 */
export function diagnosePhrase(indices, res, packer = null) {
  const t = indices.template ?? 1;
  const vPhysEnd = packer?.vPhys ?? 80;
  const nAnimEnd = 345;
  const nAgentEnd = 480;

  let words, nounIndices, adjWords;
  let verbWord = null;
  let isAnimSubj = false;
  let isForceOrVehSubj = false;
  let inanimateVerbSubj = false;
  let inanimateAgentClash = false;
  let predicativeAdjClash = false;
  let nonNpVerbClash = false;
  let pluralPrepClash = false;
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
    inanimateVerbSubj = n1 >= nAgentEnd;
    inanimateAgentClash = n1 >= nAgentEnd && v >= vPhysEnd;
    predicativeAdjClash = PREDICATIVE_OR_AWKWARD_ADJS.has(wA);
    nonNpVerbClash = NON_CONCRETE_NP_VERBS.has(wV);
    const st = verbStems(wV);
    sameRootClash = st.has(wN1) || st.has(wN2);
  } else if (t === 2) {
    const { a, n1, v, n2 } = indices;
    const wA = res.adjs[a], wN1 = res.nouns[n1], wV = res.verbs[v], wN2 = res.nouns[n2];
    words = [wA, wN1, wV, wN2];
    nounIndices = [n1, n2];
    adjWords = [wA];
    verbWord = wV;
    isAnimSubj = n1 < nAnimEnd;
    isForceOrVehSubj = n1 >= nAnimEnd && n1 < nAgentEnd;
    inanimateVerbSubj = n1 >= nAgentEnd;
    inanimateAgentClash = n1 >= nAgentEnd && v >= vPhysEnd;
    predicativeAdjClash = PREDICATIVE_OR_AWKWARD_ADJS.has(wA);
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
  } else if (t === 4) {
    const { a, n1, p, n2 } = indices;
    const wA = res.adjs[a], wN1 = res.nouns[n1], wP = res.preps[p], wN2 = res.nouns[n2];
    words = [wA, wN1, wP, wN2];
    nounIndices = [n1, n2];
    adjWords = [wA];
    isAnimSubj = n1 < nAnimEnd;
    isForceOrVehSubj = n1 >= nAnimEnd && n1 < nAgentEnd;
    predicativeAdjClash = PREDICATIVE_OR_AWKWARD_ADJS.has(wA);
    pluralPrepClash = PLURAL_ONLY_PREPS.has(wP);
  } else {
    const { n1, p, a, n2 } = indices;
    const wN1 = res.nouns[n1], wP = res.preps[p], wA = res.adjs[a], wN2 = res.nouns[n2];
    words = [wN1, wP, wA, wN2];
    nounIndices = [n1, n2];
    adjWords = [wA];
    isAnimSubj = n1 < nAnimEnd;
    isForceOrVehSubj = n1 >= nAnimEnd && n1 < nAgentEnd;
    predicativeAdjClash = PREDICATIVE_OR_AWKWARD_ADJS.has(wA);
    pluralPrepClash = PLURAL_ONLY_PREPS.has(wP);
  }

  if (packer) {
    const cls = packer.classifyTuple({ ...indices, template: t });
    dpScoreSum = cls.score ?? cls.scoreSum ?? null;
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
    pluralPrepClash ||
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
      pluralPrepClash,
      abstractOrLeakClash,
      sameRootClash,
      isAnimSubj,
      isForceOrVehSubj,
    },
    res
  );

  // Composite Sentence-ness + Imagery + Speech quality score (normalized for 4-bit 0..45 DP sums)
  const dpPts = dpScoreSum !== null ? (dpScoreSum / 45) * 30 : 15;
  let score = imgSpeech.mentalImagery * 0.55 + imgSpeech.speechClarity * 0.25 + dpPts;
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
    inanimateVerbSubj,
    predicativeAdjClash,
    inanimateAgentClash,
    nonNpVerbClash,
    pluralPrepClash,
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

  const templateCounts = { 1: 0, 2: 0, 3: 0, 4: 0, 5: 0 };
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
    inanimateVerbSubjPct: Number(pct((d) => d.inanimateVerbSubj).toFixed(1)),
    inanimateAgentClashPct: Number(pct((d) => d.inanimateAgentClash).toFixed(1)),
    predicativeAdjClashPct: Number(pct((d) => d.predicativeAdjClash).toFixed(1)),
    nonNpVerbClashPct: Number(pct((d) => d.nonNpVerbClash).toFixed(1)),
    pluralPrepClashPct: Number(pct((d) => d.pluralPrepClash).toFixed(1)),
    abstractOrLeakPct: Number(pct((d) => d.abstractOrLeakClash).toFixed(1)),
    sameRootClashPct: Number(pct((d) => d.sameRootClash).toFixed(1)),
    clashFreePct: Number(pct((d) => !d.anyClash).toFixed(1)),
  };
}

/**
 * Compute Exact Tier 1 Prime Top-K and Bottom-K valid sentences across ALL 5 storybook templates
 * inside the live NeuralStorybookPacker (`tier === 1`, exact 4-bit DP thresholds, N1 != N2).
 */
export function computeStructuralTopBottom(res, packer, { k = 1000, maxPerWord = 10 } = {}) {
  const nPrime = Math.min(2300, packer.nCore);
  const nAgentEnd = 480;
  const vPrime = Math.min(280, packer.vHab);
  const viPrime = Math.min(150, packer.viCnt);
  const prepPrime = Math.min(23, packer.prepCnt);

  const wordVal = (w, isNoun = false) => {
    const d = res.brys.get(w) || verbLookup(w, res.brys);
    const conc = d?.conc ?? (isNoun ? 3.5 : 3.2);
    const sd = d && Number.isFinite(d.concSd) ? d.concSd : 0.95;
    const syl = syllableCount(w, res.sylMap);
    const tricky = SPELLING_TRICKY_RE.test(w) && !SPELLING_EASY_PH_ALLOW.has(w) ? -12 : 0;
    const pk = (d?.pk ?? 0.94) >= 0.95 ? 4 : -4;
    return conc * 8 - sd * 8 - syl * 4 - Math.max(0, w.length - 5) * 1.5 + tricky + pk;
  };

  const nScores = new Float64Array(nPrime);
  for (let i = 0; i < nPrime; i++) nScores[i] = wordVal(res.nouns[i], true) + (i < 345 ? 6 : i < 480 ? 3 : 0);
  const aScores = new Float64Array(packer.aHab);
  for (let i = 0; i < packer.aHab; i++) aScores[i] = wordVal(res.adjs[i], false);
  const vScores = new Float64Array(vPrime);
  for (let i = 0; i < vPrime; i++) vScores[i] = wordVal(res.verbs[i], false);
  const viScores = new Float64Array(viPrime);
  for (let i = 0; i < viPrime; i++) viScores[i] = wordVal(res.verbsIntr[i], false);

  const sortIdx = (lo, hi, arr, desc) => {
    const out = [];
    for (let i = lo; i < hi; i++) out.push(i);
    out.sort((x, y) => (desc ? arr[y] - arr[x] : arr[x] - arr[y]));
    return out;
  };

  // Exact Prime adjective slices matching semantic_classes.py (v0.3.3/v0.3.4: 405 Prime adjs)
  const primeR1 = [
    ...sortIdx(0, 175, aScores, true),
    ...sortIdx(205, 260, aScores, true),
  ];
  const primeR2 = [
    ...sortIdx(270, 415, aScores, true),
    ...sortIdx(445, 475, aScores, true),
  ];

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
            ? `2:${tup.a}:${tup.n1}:${tup.v}:${tup.n2}`
            : tup.template === 3
              ? `3:${tup.a1}:${tup.a2}:${tup.n}:${tup.vi}`
              : tup.template === 4
                ? `4:${tup.a}:${tup.n1}:${tup.p}:${tup.n2}`
                : `5:${tup.n1}:${tup.p}:${tup.a}:${tup.n2}`;
      if (seen.has(key)) return;
      seen.add(key);
      cands.push(diagnosePhrase(tup, res, packer));
    };

    const nPoolAgent = sortIdx(0, nAgentEnd, nScores, desc).slice(0, 42);
    const nPoolObj = sortIdx(nAgentEnd, nPrime, nScores, desc).slice(0, 56);
    const nPoolAll = [...nPoolAgent.slice(0, 28), ...nPoolObj];
    const n2Pool = sortIdx(0, nPrime, nScores, desc).slice(0, 72);

    const aR1Pool = [...primeR1].sort((x, y) => (desc ? aScores[y] - aScores[x] : aScores[x] - aScores[y])).slice(0, 30);
    const aR2Pool = [...primeR2].sort((x, y) => (desc ? aScores[y] - aScores[x] : aScores[x] - aScores[y])).slice(0, 30);
    const aPool = [...aR1Pool.slice(0, 22), ...aR2Pool.slice(0, 22)];
    const vPool = sortIdx(0, vPrime, vScores, desc).slice(0, 42);
    const viPool = sortIdx(0, viPrime, viScores, desc).slice(0, 32);

    const hiS = 13;
    const loMaxS = Math.min(15, Math.max(12, Math.max(...packer.t1Thresh) - 22));

    // Template 1 (SVO-ObjAdj): N1 + V_tr + Adj + N2
    for (const v of vPool) {
      let addedV = 0;
      for (const n1 of nPoolAgent) {
        const s1 = packer.qNv[n1 * packer.vHab + v];
        if (s1 < 9) continue;
        if (desc && s1 < hiS) continue;
        if (!desc && s1 > loMaxS) continue;
        for (const n2 of n2Pool) {
          if (n1 === n2) continue;
          const s2 = packer.qVn[v * packer.nCore + n2];
          if (s2 < 9) continue;
          if (desc && s2 < hiS) continue;
          if (!desc && s2 > loMaxS + 1) continue;
          for (const a of aPool) {
            const s3 = packer.qAn[a * packer.nCore + n2];
            if (s3 < 9) continue;
            const sum = s1 + s2 + s3;
            if (sum < packer.t1Thresh[0]) continue;
            if (!desc && sum > packer.t1Thresh[0] + 2) continue;
            pushIfTier1({ template: 1, n1, v, a, n2 });
            addedV++;
            if (addedV >= 55) break;
          }
          if (addedV >= 55) break;
        }
        if (addedV >= 55) break;
      }
    }

    // Template 2 (SubjAdj-SVO): Adj + N1 + V_tr + N2
    for (const v of vPool) {
      let addedV = 0;
      for (const n1 of nPoolAgent) {
        const s2 = packer.qNv[n1 * packer.vHab + v];
        if (s2 < 9) continue;
        if (desc && s2 < hiS) continue;
        if (!desc && s2 > loMaxS) continue;
        for (const a of aPool) {
          const s1 = packer.qAn[a * packer.nCore + n1];
          if (s1 < 9) continue;
          if (desc && s1 < hiS) continue;
          if (!desc && s1 > loMaxS + 1) continue;
          for (const n2 of n2Pool) {
            if (n1 === n2) continue;
            const s3 = packer.qVn[v * packer.nCore + n2];
            if (s3 < 9) continue;
            const sum = s1 + s2 + s3;
            if (sum < packer.t1Thresh[1]) continue;
            if (!desc && sum > packer.t1Thresh[1] + 2) continue;
            pushIfTier1({ template: 2, a, n1, v, n2 });
            addedV++;
            if (addedV >= 55) break;
          }
          if (addedV >= 55) break;
        }
        if (addedV >= 55) break;
      }
    }

    // Template 3 (Royal-Intr): Adj1 + Adj2 + N + V_intr
    for (const n of nPoolAll) {
      let addedN = 0;
      for (const vi of viPool) {
        const s3 = packer.qNvi[n * packer.viCnt + vi];
        if (s3 < 9) continue;
        if (desc && s3 < hiS) continue;
        if (!desc && s3 > loMaxS) continue;
        for (const a1 of aR1Pool.slice(0, 20)) {
          const s1 = packer.qAn[a1 * packer.nCore + n];
          if (s1 < 9) continue;
          if (desc && s1 < hiS) continue;
          for (const a2 of aR2Pool.slice(0, 20)) {
            const s2 = packer.qAn[a2 * packer.nCore + n];
            if (s2 < 9) continue;
            const sum = s1 + s2 + s3;
            if (sum < packer.t1Thresh[2]) continue;
            if (!desc && sum > packer.t1Thresh[2] + 2) continue;
            pushIfTier1({ template: 3, a1, a2, n, vi });
            addedN++;
            if (addedN >= 32) break;
          }
          if (addedN >= 32) break;
        }
        if (addedN >= 32) break;
      }
    }

    // Template 4 (Spatial-L): Adj + N1 + Prep + N2
    for (let p = 0; p < prepPrime; p++) {
      let addedP = 0;
      for (const n1 of nPoolAll) {
        const s2 = packer.qN1p[n1 * packer.prepCnt + p];
        if (s2 < 9) continue;
        if (desc && s2 < hiS) continue;
        if (!desc && s2 > loMaxS) continue;
        for (const a of aPool.slice(0, 28)) {
          const s1 = packer.qAn[a * packer.nCore + n1];
          if (s1 < 9) continue;
          if (desc && s1 < hiS) continue;
          for (const n2 of n2Pool.slice(0, 50)) {
            if (n1 === n2) continue;
            const s3 = packer.qPn2[p * packer.nCore + n2];
            if (s3 < 9) continue;
            const sum = s1 + s2 + s3;
            if (sum < packer.t1Thresh[3]) continue;
            if (!desc && sum > packer.t1Thresh[3] + 2) continue;
            pushIfTier1({ template: 4, a, n1, p, n2 });
            addedP++;
            if (addedP >= 55) break;
          }
          if (addedP >= 55) break;
        }
        if (addedP >= 55) break;
      }
    }

    // Template 5 (Spatial-R): N1 + Prep + Adj + N2
    for (let p = 0; p < prepPrime; p++) {
      let addedP = 0;
      for (const n1 of nPoolAll) {
        const s1 = packer.qN1p[n1 * packer.prepCnt + p];
        if (s1 < 9) continue;
        if (desc && s1 < hiS) continue;
        if (!desc && s1 > loMaxS) continue;
        for (const n2 of n2Pool.slice(0, 50)) {
          if (n1 === n2) continue;
          const s2 = packer.qPn2[p * packer.nCore + n2];
          if (s2 < 9) continue;
          if (desc && s2 < hiS) continue;
          for (const a of aPool.slice(0, 28)) {
            const s3 = packer.qAn[a * packer.nCore + n2];
            if (s3 < 9) continue;
            const sum = s1 + s2 + s3;
            if (sum < packer.t1Thresh[4]) continue;
            if (!desc && sum > packer.t1Thresh[4] + 2) continue;
            pushIfTier1({ template: 5, n1, p, a, n2 });
            addedP++;
            if (addedP >= 55) break;
          }
          if (addedP >= 55) break;
        }
        if (addedP >= 55) break;
      }
    }

    cands.sort((x, y) => (desc ? y.score - x.score : x.score - y.score));

    // Diverse top-K selection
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
