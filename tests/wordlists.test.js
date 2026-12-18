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

const VOWELS = new Set(['AA', 'AE', 'AH', 'AO', 'AW', 'AY', 'EH', 'ER', 'EY', 'IH', 'IY', 'OW', 'OY', 'UH', 'UW']);

function loadCmuDict() {
  const lines = fs.readFileSync(path.join(RAW_DIR, 'cmudict.dict'), 'utf8').split(/\r?\n/);
  const map = new Map();
  for (const line of lines) {
    if (!line || line.startsWith(';;;')) continue;
    const clean = line.split('#')[0].trim();
    const parts = clean.split(/\s+/);
    if (parts.length < 2) continue;
    const word = parts[0].replace(/\(\d+\)$/, '').toLowerCase();
    const phones = parts.slice(1).map((p) => p.replace(/[012]$/, ''));
    if (!map.has(word)) map.set(word, []);
    map.get(word).push(phones);
  }
  return map;
}

function rpCodaKey(phones) {
  const out = [];
  for (let i = 0; i < phones.length; i++) {
    if (phones[i] === 'R' && (i + 1 === phones.length || !VOWELS.has(phones[i + 1]))) continue;
    out.push(phones[i]);
  }
  return out.join(' ');
}

const preps = loadList('prep.txt');
const adjs = loadList('adj.txt');
const verbs = loadList('verb.txt');
const verbsIntr = loadList('verb_intr.txt');
const nouns = loadList('noun.txt');

test('all 5 adverb-free POS-disjoint v0.3 wordlists have exact specification counts', () => {
  assert.equal(preps.length, 26);
  assert.equal(adjs.length, 600);
  assert.equal(verbs.length, 600);
  assert.equal(verbsIntr.length, 180);
  assert.equal(nouns.length, 8600);
  assert.equal(fs.existsSync(path.join(GEN_DIR, 'adv.txt')), false, 'v0.3 must NOT ship clunky -ly adv.txt');
});

test('all words obey strict lowercase ASCII [a-z]{3,12} and slot grammar', () => {
  const asciiRe = /^[a-z]{3,12}$/;
  for (const w of preps) {
    assert.match(w, asciiRe, `Bad prep orthography: ${w}`);
  }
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
    'ate', 'blew', 'told', 'rebuilt', 'remade', 'outgrew', 'overtook', 'lit',
    'hung', 'cast', 'spun',
  ]);
  for (const w of verbs) {
    assert.match(w, asciiRe, `Bad verb orthography: ${w}`);
    assert.ok(w.endsWith('ed') || IRREG_PAST.has(w), `Verb is neither -ed nor whitelisted irregular past: ${w}`);
  }
  const IRREG_INTR = new Set([
    'rose', 'fell', 'swam', 'slept', 'sat', 'stood', 'shone', 'sprang',
    'slid', 'crept', 'leapt', 'woke', 'awoke', 'shrank', 'burst', 'clung',
    'knelt', 'fled', 'sung', 'dove', 'arose', 'wept', 'sank', 'ran', 'came',
    'went', 'grew', 'sunk', 'spun',
  ]);
  for (const w of verbsIntr) {
    assert.match(w, asciiRe, `Bad verb_intr orthography: ${w}`);
    assert.ok(w.endsWith('ed') || IRREG_INTR.has(w), `Intransitive verb not past tense: ${w}`);
  }
});

test('all 5 wordlists have zero internal duplicates and ZERO cross-slot overlaps', () => {
  const slots = [
    ['prep', preps],
    ['adj', adjs],
    ['verb', verbs],
    ['verb_intr', verbsIntr],
    ['noun', nouns],
  ];
  const globalSeen = new Map();
  for (const [slotName, list] of slots) {
    const localSet = new Set(list);
    assert.equal(localSet.size, list.length, `Duplicate words found inside ${slotName}`);
    for (const w of list) {
      assert.ok(
        !globalSeen.has(w),
        `Cross-slot word overlap: "${w}" appears in both ${globalSeen.get(w)} and ${slotName}`
      );
      globalSeen.set(w, slotName);
    }
  }
});

test('v0.3 semantic blocks place vivid animals, genuine forces, foods, storybook objects, physical verbs, singular preps, and Royal Order adjs cleanly', () => {
  const prepPrime = new Set(preps.slice(0, 23));
  for (const pluralPrep of ['amid', 'among', 'between']) {
    assert.ok(!prepPrime.has(pluralPrep), `Plural-only prep "${pluralPrep}" must NOT be in Tier 1 Prime preps[0..22]`);
  }

  const r1Univ = new Set(adjs.slice(0, 170));
  const r1Mood = new Set(adjs.slice(170, 220));
  const r2Univ = new Set(adjs.slice(220, 410));
  const r2Taste = new Set(adjs.slice(410, 440));

  const vPhys = new Set(verbs.slice(0, 100));
  const vAgent = new Set(verbs.slice(100, 440));

  const animNouns = new Set(nouns.slice(0, 345));
  const forceNouns = new Set(nouns.slice(345, 460));
  const foodNouns = new Set(nouns.slice(460, 780));
  const primeObjNouns = new Set(nouns.slice(780, 2200));

  for (const w of ['warm', 'tiny', 'tall', 'round']) {
    assert.ok(r1Univ.has(w), `Expected R1 universal adj in [0..169]: ${w}`);
  }
  for (const w of ['brave', 'happy', 'shy', 'proud']) {
    assert.ok(r1Mood.has(w), `Expected R1 animate-mood adj in [170..219]: ${w}`);
  }
  for (const w of ['amber', 'wooden', 'copper', 'mossy']) {
    assert.ok(r2Univ.has(w) || r1Univ.has(w), `Expected vivid visual adj in Core: ${w}`);
  }
  for (const w of ['tasty', 'spicy', 'crispy', 'ripe']) {
    assert.ok(r2Taste.has(w), `Expected R2 food-taste adj in [410..439]: ${w}`);
  }
  // Comprehensive 10-year-old-recognizable animal spot-checks (WordNet + SUBTLEX-UK CBBC + Kuperman AoA + Brysbaert Prevalence)
  for (const w of [
    'dog', 'cat', 'fox', 'owl', 'otter', 'parrot', 'lamb', 'toad', 'spider',
    'dinosaur', 'marlin', 'robin', 'minnow', 'kingfisher', 'tarantula', 'bulldog',
    'platypus', 'narwhal', 'capybara', 'meerkat', 'dragonfly', 'seahorse', 'orca',
    'dalmatian', 'clownfish', 'wildebeest', 'corgi', 'budgie', 'wallaby', 'wombat',
    'chameleon', 'alpaca', 'toucan', 'lemur', 'magpie', 'kestrel', 'osprey', 'wren',
  ]) {
    assert.ok(animNouns.has(w), `Expected 10yo-verified animate creature in [0..344]: ${w}`);
  }
  // Confirm zero verified 10yo animals from animals_scored.tsv leaked into N_OBJ [780..8600)
  const animalsTsv = fs.readFileSync(path.join(GEN_DIR, 'animals_scored.tsv'), 'utf8').trim().split('\n');
  const verifiedAnimalSet = new Set(animalsTsv.slice(1).map((line) => line.split('\t')[1]));
  for (let i = 780; i < nouns.length; i++) {
    assert.ok(
      !verifiedAnimalSet.has(nouns[i]),
      `Verified animal "${nouns[i]}" leaked into inanimate N_OBJ at index ${i}`
    );
  }
  for (const w of ['boat', 'ship', 'train', 'moon', 'sun', 'comet']) {
    assert.ok(forceNouns.has(w), `Expected genuine force/vehicle noun in [345..459]: ${w}`);
  }
  // Stationary household appliances must NOT masquerade as verb-capable forces/vehicles!
  for (const stationary of ['lamp', 'clock', 'stove', 'fan', 'oven', 'toaster']) {
    assert.ok(!forceNouns.has(stationary), `Stationary object "${stationary}" must NOT be in Force/Vehicle block`);
  }
  for (const w of ['apple', 'pizza', 'pie', 'peach']) {
    assert.ok(foodNouns.has(w), `Expected food/plant noun in [460..779]: ${w}`);
  }
  for (const w of ['teapot', 'book', 'boot', 'tent']) {
    assert.ok(primeObjNouns.has(w), `Expected concrete object noun in Tier 1 Prime [780..2199]: ${w}`);
  }
  for (const w of ['covered', 'framed', 'mirrored', 'shaded']) {
    assert.ok(vPhys.has(w), `Expected strictly physical verb in V_PHYS[0..99]: ${w}`);
  }
  for (const w of ['built', 'found', 'cooked', 'baked']) {
    assert.ok(vAgent.has(w), `Expected agentive verb in V_AGENT[100..439]: ${w}`);
  }
  for (const bad of ['made', 'saved', 'gave', 'fed', 'brought', 'pulled', 'pushed']) {
    assert.ok(!vPhys.has(bad), `Agentive verb "${bad}" should NOT be in V_PHYS`);
  }
});

test('zero safety-banned, gross-verb, human-role, brand, predicative, or UK/US divergent words appear in any wordlist', () => {
  const all = new Set([...preps, ...adjs, ...verbs, ...verbsIntr, ...nouns]);
  const banned = [
    // Classic safety bans
    'child', 'vicar', 'nurse', 'judge', 'king', 'queen', 'farmer', 'clown',
    'rifle', 'dagger', 'bomb', 'axe', 'coffin', 'poison', 'stabbing', 'shooting',
    'moist', 'stiff', 'juicy', 'horny', 'naughty', 'banging', 'rubbing', 'stroking',
    'beaver', 'knob', 'sausage', 'shaft', 'hose', 'pipe', 'nut', 'melon', 'wood', 'booby', 'tit',
    'crazy', 'mad', 'blind', 'deaf', 'fat', 'ugly', 'dumb', 'sick', 'lame', 'broken',
    'colour', 'color', 'grey', 'gray', 'tyre', 'tire', 'plough', 'plow', 'doughnut', 'donut',
    'hymen', 'foreskin', 'cervix', 'placenta', 'urethra', 'prostate', 'ovum', 'gonad',
    'clitoris', 'vulva', 'vagina', 'penis', 'scrotum', 'testicle', 'embryo', 'cleavage',
    'colon', 'cranium', 'vertebra', 'aorta', 'bicep', 'enema', 'catheter', 'morphine',
    'valium', 'swastika', 'asshole', 'wanker', 'retard', 'molester', 'pedophile', 'sodomy',
    'bondage', 'erotica', 'switchblade', 'bazooka', 'landmine', 'crematorium', 'funeral',
    'threesome', 'foursome', 'blowjob', 'intercourse', 'foreplay', 'bordello',
    // Stage 1 + v0.3 audit scrubs
    'behead', 'townspeople', 'gypsy', 'floozy', 'grandmamma', 'ghetto', 'racism',
    'poo', 'yodeler', 'halfback', 'climber', 'commando', 'teamster', 'quitter',
    'nonsmoker', 'meddler', 'pundit', 'baptizer', 'klutz', 'dunce', 'madame',
    'detainee', 'inductee', 'pregnancy', 'infirmary', 'strep', 'crime',
    'eyebath', 'reword', 'fended', 'alone', 'alive', 'asleep', 'awake', 'ahead',
    'streetwalker', 'slumlord', 'warlord', 'anthrax', 'hashish', 'coroner',
    'chaplain', 'clergy', 'informer', 'towhead', 'youtube', 'wikipedia',
    'facebook', 'stepparent', 'pothead', 'milkmaid', 'shipmate',
    'stillborn', 'smutty', 'perverse', 'terrorist', 'coital', 'deviant',
    'indecent', 'satanic', 'uterine', 'bubonic', 'bulimic',
    'billfold', 'stagehand', 'redial', 'visited',
    'colostomy', 'colonoscopy', 'mammography', 'mastectomy', 'hysterectomy',
    'appendectomy', 'glaucoma', 'lymphoma', 'hematoma', 'frostbite',
    // v0.3 gross/violent verb scrubs
    'puked', 'barfed', 'vomited', 'burped', 'farted', 'belched', 'peed', 'pooped',
    'stabbed', 'strangled', 'murdered', 'killed', 'maimed', 'choked',
  ];
  for (const w of banned) {
    assert.ok(!all.has(w), `Banned word leaked into wordlist: ${w}`);
  }
  assert.ok(!adjs.includes('canopy'), 'Noun "canopy" leaked into adj.txt');

  const sexualOrganRe = /(hymen|clit|vulv|vagin|cervi|uterus|ovar|placen|foreskin|penis|phall|scrot|testic|prostat|urethra|gonad|sperm|semen|orgasm|sodomy|pedoph|molest|swastika|asshole|wanker|bondage|erotic|threesome|foursome|twosome|blowjob|handjob|intercours|foreplay|bordello|stripteas|aphrodis|penetrat|porn|hentai)/;
  for (const w of all) {
    assert.ok(!sexualOrganRe.test(w), `Safety regex matched word in wordlist: ${w}`);
  }
});

test('ZERO global CMUdict US & UK-RP homophone collisions WITHIN or ACROSS all 5 slots', () => {
  const cmu = loadCmuDict();
  const seenPron = new Map();
  const slots = [
    ['prep', preps],
    ['adj', adjs],
    ['verb', verbs],
    ['verb_intr', verbsIntr],
    ['noun', nouns],
  ];

  for (const [slotName, list] of slots) {
    for (const w of list) {
      const prons = cmu.get(w);
      if (!prons) continue;
      const keys = new Set();
      for (const phones of prons) {
        keys.add(`US:${phones.join(' ')}`);
        keys.add(`RP:${rpCodaKey(phones)}`);
      }
      for (const k of keys) {
        assert.ok(
          !seenPron.has(k),
          `Global homophone collision: "${slotName}:${w}" collides with "${seenPron.get(k)}" (${k})`
        );
      }
      for (const k of keys) {
        seenPron.set(k, `${slotName}:${w}`);
      }
    }
  }
});
