import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const GEN_DIR = path.resolve(__dirname, '../data/generated');
const RAW_DIR = path.resolve(__dirname, '../data/raw');

function loadList(name) {
  const p = path.join(GEN_DIR, name);
  assert.ok(fs.existsSync(p), `Missing generated wordlist: ${name}`);
  return fs.readFileSync(p, 'utf8').trim().split('\n');
}

function loadCmuDict() {
  const lines = fs.readFileSync(path.join(RAW_DIR, 'cmudict.dict'), 'utf8').split(/\r?\n/);
  const map = new Map();
  for (const line of lines) {
    if (!line || line.startsWith(';;;')) continue;
    const clean = line.split('#')[0].trim();
    const parts = clean.split(/\s+/);
    if (parts.length < 2) continue;
    const word = parts[0].replace(/\(\d+\)$/, '').toLowerCase();
    const phones = parts
      .slice(1)
      .map((p) => p.replace(/[012]$/, ''))
      .join(' ');
    if (!map.has(word)) map.set(word, []);
    map.get(word).push(phones);
  }
  return map;
}

const adjs = loadList('adj.txt');
const nouns = loadList('noun.txt');
const verbs = loadList('verb.txt');

test('wordlists have exact specification counts (750 Adj, 8500 Noun, 600 Verb)', () => {
  assert.equal(adjs.length, 750);
  assert.equal(nouns.length, 8500);
  assert.equal(verbs.length, 600);
});

test('all words obey strict lowercase ASCII [a-z]{3,12} and slot grammar', () => {
  const asciiRe = /^[a-z]{3,12}$/;
  for (const w of adjs) {
    assert.match(w, asciiRe, `Bad adj orthography: ${w}`);
    assert.ok(!w.endsWith('ed'), `Adj ends with -ed: ${w}`);
    assert.ok(!w.endsWith('ing'), `Adj ends with -ing: ${w}`);
    assert.ok(!w.endsWith('s'), `Adj ends with -s: ${w}`);
  }
  for (const w of nouns) {
    assert.match(w, asciiRe, `Bad noun orthography: ${w}`);
    assert.ok(!w.endsWith('ed'), `Noun ends with -ed: ${w}`);
    assert.ok(!w.endsWith('ing'), `Noun ends with -ing: ${w}`);
  }
  const IRREG_PAST = new Set([
    'found', 'built', 'caught', 'bought', 'brought', 'held', 'kept', 'made',
    'sold', 'took', 'gave', 'sent', 'wore', 'drew', 'threw', 'hid', 'dug',
    'fed', 'wrote', 'chose', 'broke', 'shook', 'drove', 'flew', 'paid',
    'taught', 'won', 'knew', 'grew', 'heard', 'lent', 'spent', 'swept',
    'stole', 'froze', 'wove', 'flung', 'swung', 'rode', 'tore', 'struck',
    'drank', 'sank', 'rang', 'sang', 'forgot', 'forgave', 'began', 'met',
    'ate', 'blew', 'told', 'rebuilt', 'remade', 'outgrew', 'overtook',
  ]);
  for (const w of verbs) {
    assert.match(w, asciiRe, `Bad verb orthography: ${w}`);
    assert.ok(w.endsWith('ed') || IRREG_PAST.has(w), `Verb is neither -ed nor whitelisted irregular past: ${w}`);
  }
});

test('wordlists have zero internal duplicates and zero cross-slot overlaps', () => {
  const adjSet = new Set(adjs);
  const nounSet = new Set(nouns);
  const verbSet = new Set(verbs);

  assert.equal(adjSet.size, adjs.length, 'Duplicate adjectives found');
  assert.equal(nounSet.size, nouns.length, 'Duplicate nouns found');
  assert.equal(verbSet.size, verbs.length, 'Duplicate verbs found');

  for (const w of adjSet) {
    assert.ok(!nounSet.has(w), `Adj/Noun overlap: ${w}`);
    assert.ok(!verbSet.has(w), `Adj/Verb overlap: ${w}`);
  }
  for (const w of nounSet) {
    assert.ok(!verbSet.has(w), `Noun/Verb overlap: ${w}`);
  }
});

test('merit-scored example words appear in their expected Light Option A semantic block ranges', () => {
  const univAdjs = new Set(adjs.slice(0, 552));
  const moodAdjs = new Set(adjs.slice(552, 675));
  const tasteAdjs = new Set(adjs.slice(675, 700));
  const animNouns = new Set(nouns.slice(0, 350));
  const foodNouns = new Set(nouns.slice(350, 690));
  const otherHabNouns = new Set(nouns.slice(690, 4250));
  const nonInhabitedNouns = new Set(nouns.slice(4250, 8500));
  const genVerbs = new Set(verbs.slice(0, 366));
  const sentVerbs = new Set(verbs.slice(366, 520));

  for (const w of ['nice', 'warm', 'tiny', 'golden']) {
    assert.ok(univAdjs.has(w), `Expected universal adj in [0..551]: ${w}`);
  }
  for (const w of ['sleepy', 'brave', 'happy', 'hungry']) {
    assert.ok(moodAdjs.has(w), `Expected animate-mood adj in [552..674]: ${w}`);
  }
  for (const w of ['tasty', 'spicy', 'crispy', 'ripe']) {
    assert.ok(tasteAdjs.has(w), `Expected food-taste adj in [675..699]: ${w}`);
  }
  for (const w of ['dog', 'cat', 'fox', 'owl', 'otter', 'parrot']) {
    assert.ok(animNouns.has(w), `Expected animate creature in [0..349]: ${w}`);
  }
  for (const w of ['apple', 'pizza', 'pie', 'lemon']) {
    assert.ok(foodNouns.has(w), `Expected food/plant noun in [350..689]: ${w}`);
  }
  for (const w of ['teapot', 'kayak', 'boat', 'hat']) {
    assert.ok(otherHabNouns.has(w), `Expected concrete object noun in [690..4249]: ${w}`);
  }
  for (const w of ['sextant', 'courtyard']) {
    assert.ok(nonInhabitedNouns.has(w), `Expected formal/technical noun in Non-inhabited[4250..8499]: ${w}`);
  }
  for (const w of ['found', 'made', 'took', 'balanced']) {
    assert.ok(genVerbs.has(w), `Expected general verb in [0..365]: ${w}`);
  }
  for (const w of ['guessed', 'wanted', 'loved', 'knew', 'baked']) {
    assert.ok(sentVerbs.has(w), `Expected sentient-only verb in [366..519]: ${w}`);
  }
});

test('zero safety-banned or UK/US divergent words appear in any wordlist', () => {
  const all = new Set([...adjs, ...nouns, ...verbs]);
  const banned = [
    'child', 'vicar', 'nurse', 'judge', 'king', 'queen', 'farmer', 'clown',
    'rifle', 'dagger', 'bomb', 'axe', 'coffin', 'poison', 'stabbing', 'shooting',
    'moist', 'stiff', 'juicy', 'horny', 'naughty', 'banging', 'rubbing', 'stroking',
    'beaver', 'knob', 'sausage', 'shaft', 'hose', 'pipe', 'nut', 'melon', 'wood', 'booby', 'tit',
    'crazy', 'mad', 'blind', 'deaf', 'fat', 'ugly', 'dumb', 'sick', 'lame', 'broken',
    'colour', 'color', 'grey', 'gray', 'tyre', 'tire', 'plough', 'plow', 'doughnut', 'donut',
    'hogtie', 'teenage', 'racy', 'panty', 'pelvic', 'negro', 'redskin', 'ganja', 'squaw', 'threesome',
    // Sexual organs, reproductive anatomy, internal organs, drugs, slurs, morbid terms
    'hymen', 'foreskin', 'cervix', 'placenta', 'urethra', 'prostate', 'ovum', 'gonad',
    'clitoris', 'vulva', 'vagina', 'penis', 'scrotum', 'testicle', 'embryo', 'cleavage',
    'colon', 'cranium', 'vertebra', 'aorta', 'bicep', 'enema', 'catheter', 'morphine',
    'valium', 'swastika', 'asshole', 'wanker', 'retard', 'molester', 'pedophile', 'sodomy',
    'bondage', 'erotica', 'switchblade', 'bazooka', 'landmine', 'crematorium', 'funeral',
    'cocky', 'secreting', 'sharpshooter', 'jogger',
    // Adult / porn-site search terms & innuendo
    'threesome', 'foursome', 'twosome', 'blowjob', 'intercourse', 'foreplay', 'bordello',
    'striptease', 'burlesque', 'lube', 'lubricant', 'penetrator', 'aphrodisiac', 'swinger',
    'hookup', 'bikini', 'underwear', 'pantyhose', 'camisole', 'garter', 'pegged', 'edged',
    'coupled', 'stuffed', 'exposed', 'collared', 'plugged', 'tooled', 'sucker', 'milf',
    'twink', 'sissy', 'bimbo', 'vixen', 'hustler', 'playmate', 'penthouse', 'curvy', 'petite',
    'ebony', 'blond', 'furry', 'frisky', 'stepsister', 'stepmother', 'stepdaughter',
    // Round 2-5 scrubs: awkward denominal verbs, human roles, profanity/medical compounds
    'sided', 'roofed', 'windowed', 'tabled', 'zoned', 'canned', 'willed',
    'magistrate', 'shitty', 'negligee', 'bloodbath', 'vasectomy', 'decapitation',
    'deathtrap', 'cremation', 'blackface', 'salmonella', 'straitjacket',
  ];
  for (const w of banned) {
    assert.ok(!all.has(w), `Banned word leaked into wordlist: ${w}`);
  }

  const sexualOrganRe = /(hymen|clit|vulv|vagin|cervi|uterus|ovar|placen|foreskin|penis|phall|scrot|testic|prostat|urethra|gonad|sperm|semen|orgasm|sodomy|pedoph|molest|swastika|asshole|wanker|bondage|erotic|threesome|foursome|twosome|blowjob|handjob|intercours|foreplay|bordello|stripteas|aphrodis|penetrat|porn|hentai)/;
  for (const w of all) {
    assert.ok(!sexualOrganRe.test(w), `Safety regex matched word in wordlist: ${w}`);
  }
});

test('zero CMUdict exact homophone collisions within each slot', () => {
  const cmu = loadCmuDict();
  for (const [slotName, list] of [
    ['adj', adjs],
    ['noun', nouns],
    ['verb', verbs],
  ]) {
    const seenPron = new Map();
    for (const w of list) {
      const prons = cmu.get(w);
      if (!prons) continue;
      for (const p of prons) {
        assert.ok(
          !seenPron.has(p),
          `Homophone collision in ${slotName}: "${w}" collides with "${seenPron.get(p)}" (${p})`
        );
      }
      for (const p of prons) {
        seenPron.set(p, w);
      }
    }
  }
});
