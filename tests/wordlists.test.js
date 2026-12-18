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
    'hung', 'cast', 'spun', 'lost', 'led',
  ]);
  for (const w of verbs) {
    assert.match(w, asciiRe, `Bad verb orthography: ${w}`);
    assert.ok(w.endsWith('ed') || IRREG_PAST.has(w), `Verb is neither -ed nor whitelisted irregular past: ${w}`);
  }
  const IRREG_INTR = new Set([
    'rose', 'fell', 'swam', 'slept', 'sat', 'stood', 'shone', 'sprang',
    'slid', 'crept', 'leapt', 'woke', 'awoke', 'shrank', 'burst', 'clung',
    'knelt', 'fled', 'sung', 'dove', 'arose', 'wept', 'sank', 'ran', 'came',
    'went', 'grew', 'sunk', 'spun', 'sped',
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
  assert.ok(prepPrime.has('upon'), 'Expected crisp 10yo spatial prep "upon" in Tier 1 Prime preps[0..22]');
  assert.ok(!prepPrime.has('atop'), 'Archaic prep "atop" should not be in Tier 1 Prime preps[0..22]');

  const r1Univ = new Set(adjs.slice(0, 205));
  const r1Mood = new Set(adjs.slice(205, 270));
  const r2Univ = new Set(adjs.slice(270, 445));
  const r2Taste = new Set(adjs.slice(445, 480));
  const r1UnivPrime = new Set(adjs.slice(0, 175));
  const r1MoodPrime = new Set(adjs.slice(205, 260));
  const r2UnivPrime = new Set(adjs.slice(270, 415));
  const r2TastePrime = new Set(adjs.slice(445, 475));
  const adjPrime = new Set([...r1UnivPrime, ...r1MoodPrime, ...r2UnivPrime, ...r2TastePrime]);

  const vPhys = new Set(verbs.slice(0, 80));
  const vAgent = new Set(verbs.slice(80, 440));
  const vPrime = new Set(verbs.slice(0, 280));
  const viPrime = new Set(verbsIntr.slice(0, 150));

  const animNouns = new Set(nouns.slice(0, 345));
  const forceNouns = new Set(nouns.slice(345, 480));
  const foodNouns = new Set(nouns.slice(480, 825));
  const primeObjNouns = new Set(nouns.slice(825, 2300));

  for (const w of [
    'warm', 'tiny', 'tall', 'round', 'hot', 'new', 'straight', 'open', 'blank',
    'floppy', 'spooky', 'empty', 'massive', 'ancient', 'modern', 'comfy', 'bumpy',
    'pointy', 'beautiful', 'wonderful', 'magical', 'gigantic', 'fragile', 'stretchy',
    'bent', 'jumbo', 'chunky', 'tough', 'firm', 'squeaky', 'creaky', 'good', 'nice',
  ]) {
    assert.ok(r1UnivPrime.has(w), `Expected 10yo R1 universal adj in Prime [0..174]: ${w}`);
  }
  for (const w of [
    'brave', 'happy', 'shy', 'proud', 'funny', 'silly', 'cheeky', 'grumpy', 'clumsy',
    'goofy', 'adorable', 'chirpy', 'jumpy', 'watchful', 'friendly', 'healthy',
    'helpful', 'handsome', 'thirsty', 'playful', 'cheerful', 'heroic', 'energetic',
    'chatty', 'crafty', 'scruffy', 'wiggly',
  ]) {
    assert.ok(r1MoodPrime.has(w), `Expected 10yo R1 animate-mood adj in Prime [205..259]: ${w}`);
  }
  for (const w of [
    'amber', 'wooden', 'copper', 'mossy', 'plastic', 'iron', 'sticky', 'soggy',
    'spotty', 'waterproof', 'overgrown', 'underground', 'concrete', 'outdoor',
    'indoor', 'prickly', 'spiky', 'glittery', 'colorful', 'silvery', 'turquoise',
    'bubbly', 'metallic', 'flowery', 'twinkly', 'watery', 'frothy', 'splashy',
    'scaly', 'rubbery', 'shaggy', 'tropical', 'homemade', 'handmade', 'musical',
  ]) {
    assert.ok(r2UnivPrime.has(w) || r1UnivPrime.has(w), `Expected 10yo vivid visual adj in Prime: ${w}`);
  }
  for (const w of [
    'sweet', 'sour', 'bitter', 'salty', 'spicy', 'tasty', 'yummy', 'crispy',
    'crunchy', 'ripe', 'mushy', 'fizzy', 'crumbly', 'peppery', 'minty', 'tangy',
    'toasty', 'syrupy',
  ]) {
    assert.ok(r2TastePrime.has(w), `Expected 10yo R2 food-taste adj in Prime [445..474]: ${w}`);
  }
  // Verify 100% of all 405 Tier 1 Prime adjectives pass the 6-dataset 10-year-old gate in adjs_scored.tsv
  assert.equal(adjPrime.size, 405, 'Expected 405 Tier 1 Prime adjectives');
  const adjsTsv = fs.readFileSync(path.join(GEN_DIR, 'adjs_scored.tsv'), 'utf8').trim().split('\n');
  const aHdr = adjsTsv[0].split('\t');
  const iAWord = aHdr.indexOf('word');
  const iAPass10 = aHdr.indexOf('passes_10yo');
  const verified10yoAdjs = new Set();
  for (let i = 1; i < adjsTsv.length; i++) {
    const cols = adjsTsv[i].split('\t');
    if (cols[iAPass10] === '1') verified10yoAdjs.add(cols[iAWord]);
  }
  for (const w of adjPrime) {
    assert.ok(verified10yoAdjs.has(w), `Tier 1 Prime adj "${w}" did not pass 10yo gate in adjs_scored.tsv`);
  }
  for (const stiff of ['russet', 'spry', 'cobalt', 'tranquil', 'robust', 'musky', 'balmy', 'mauve', 'topaz', 'meek', 'dewy', 'homey', 'bland', 'dull', 'fond', 'spun']) {
    assert.ok(!adjPrime.has(stiff), `Stiff/archaic adj "${stiff}" leaked into Tier 1 Prime`);
  }
  const adjSetAll = new Set(adjs);
  for (const badAdj of ['fetal', 'mock', 'downward', 'pedestrian', 'roundabout', 'residential', 'molecular', 'duplex', 'frontal', 'lateral', 'communal', 'talkative', 'confident']) {
    assert.ok(!adjSetAll.has(badAdj), `Non-storybook adj "${badAdj}" leaked into adj.txt`);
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
  // Confirm zero verified 10yo animals from animals_scored.tsv leaked into N_OBJ [825..8600)
  const animalsTsv = fs.readFileSync(path.join(GEN_DIR, 'animals_scored.tsv'), 'utf8').trim().split('\n');
  const verifiedAnimalSet = new Set(animalsTsv.slice(1).map((line) => line.split('\t')[1]));
  for (let i = 825; i < nouns.length; i++) {
    assert.ok(
      !verifiedAnimalSet.has(nouns[i]),
      `Verified animal "${nouns[i]}" leaked into inanimate N_OBJ at index ${i}`
    );
  }
  for (const w of [
    'boat', 'ship', 'train', 'moon', 'sun', 'comet', 'cloud', 'storm', 'wind',
    'rain', 'snow', 'breeze', 'tram', 'tsunami', 'helicopter', 'motorcycle',
    'thunderstorm', 'spaceship', 'motorboat', 'skateboard', 'ambulance',
    'steamboat', 'lifeboat', 'houseboat', 'hovercraft',
  ]) {
    assert.ok(forceNouns.has(w), `Expected 10yo force/vehicle noun in [345..479]: ${w}`);
  }
  // Stationary household appliances must NOT masquerade as verb-capable forces/vehicles!
  for (const stationary of ['lamp', 'clock', 'stove', 'fan', 'oven', 'toaster', 'wheelbarrow']) {
    assert.ok(!forceNouns.has(stationary), `Stationary object "${stationary}" must NOT be in Force/Vehicle block`);
  }
  for (const w of [
    'apple', 'pizza', 'pie', 'peach', 'chocolate', 'cauliflower', 'wildflower',
    'bluebell', 'honey', 'milk', 'bread', 'cheese', 'soup', 'butter', 'rice',
    'coffee', 'corn', 'juice', 'sugar', 'jam', 'syrup', 'tea', 'flower',
  ]) {
    assert.ok(foodNouns.has(w), `Expected 10yo food/plant noun in [480..824]: ${w}`);
  }
  for (const w of [
    'teapot', 'book', 'boot', 'tent', 'water', 'ice', 'sand', 'mud', 'paper',
    'soap', 'chalk', 'clay', 'ocean', 'sea', 'sky', 'beach', 'telescope',
    'wheelbarrow', 'farmhouse', 'riverbank', 'candlestick', 'honeycomb',
    'skyscraper', 'xylophone', 'doghouse', 'birdcage', 'chalkboard', 'lampshade',
    'windowsill', 'slide', 'comb', 'sail', 'straw', 'home', 'airport',
  ]) {
    assert.ok(primeObjNouns.has(w), `Expected 10yo concrete object noun in Tier 1 Prime [825..2299]: ${w}`);
  }
  // Verify 100% of all 1,955 non-animal Tier 1 Prime nouns [345..2300) pass the 6-dataset 10yo gate in nouns_scored.tsv
  const nounsTsv = fs.readFileSync(path.join(GEN_DIR, 'nouns_scored.tsv'), 'utf8').trim().split('\n');
  const nHdr = nounsTsv[0].split('\t');
  const iNWord = nHdr.indexOf('word');
  const iNPass10 = nHdr.indexOf('passes_10yo');
  const verified10yoNouns = new Set();
  for (let i = 1; i < nounsTsv.length; i++) {
    const cols = nounsTsv[i].split('\t');
    if (cols[iNPass10] === '1') verified10yoNouns.add(cols[iNWord]);
  }
  for (let i = 345; i < 2300; i++) {
    assert.ok(verified10yoNouns.has(nouns[i]), `Tier 1 Prime noun "${nouns[i]}" (#${i}) did not pass 10yo gate in nouns_scored.tsv`);
  }
  const nounSetAll = new Set(nouns);
  for (const badNoun of [
    'hemlock', 'lesion', 'clot', 'plasma', 'serum', 'pimple', 'cognac', 'sherry',
    'keg', 'hemp', 'roulette', 'butane', 'propane', 'toner', 'platoon', 'auntie',
    'momma', 'vet', 'welder', 'courier', 'bellhop', 'nudge', 'bite', 'sip',
    'squat', 'limp', 'crouch', 'snort', 'smirk', 'golf', 'soccer', 'hockey',
    'rugby', 'judo', 'polo', 'scuba', 'jockstrap', 'spitball', 'hairball',
    'vaseline', 'velcro', 'lego', 'ipod', 'xbox',
  ]) {
    assert.ok(!nounSetAll.has(badNoun), `v0.3.4 banned leak "${badNoun}" appeared in noun.txt`);
  }
  for (const w of ['covered', 'framed', 'mirrored', 'shaded', 'lit', 'filled', 'blanketed', 'reflected']) {
    assert.ok(vPhys.has(w), `Expected strictly physical verb in V_PHYS[0..79]: ${w}`);
  }
  for (const w of ['built', 'found', 'cooked', 'baked', 'chased', 'hugged', 'kicked', 'poured', 'planted', 'polished', 'knitted', 'decorated', 'delivered', 'unwrapped', 'cuddled', 'nibbled', 'munched', 'squished', 'paddled', 'sketched', 'repaired', 'hung', 'fed']) {
    assert.ok(vAgent.has(w), `Expected 10yo concrete agentive verb in V_AGENT[80..439]: ${w}`);
    assert.ok(vPrime.has(w), `Expected 10yo concrete agentive verb in V_PRIME[0..279]: ${w}`);
  }
  for (const w of ['jumped', 'walked', 'ran', 'smiled', 'laughed', 'danced', 'swam', 'galloped', 'sparkled', 'glittered', 'purred', 'quacked', 'chirped', 'soared', 'rumbled', 'stumbled', 'chuckled', 'stomped', 'cycled', 'darted', 'blossomed', 'perched', 'knelt', 'wiggled', 'foamed', 'fluttered', 'pranced']) {
    assert.ok(viPrime.has(w), `Expected 10yo vivid intransitive verb in VI_PRIME[0..149]: ${w}`);
  }
  for (const bad of ['made', 'saved', 'gave', 'fed', 'brought', 'pulled', 'pushed', 'dropped', 'lifted']) {
    assert.ok(!vPhys.has(bad), `Agentive verb "${bad}" should NOT be in V_PHYS`);
  }
  // Verify 100% of V_PRIME[0..280) and VI_PRIME[0..150) pass the 6-dataset 10-year-old gate in verbs_scored.tsv
  const verbsTsv = fs.readFileSync(path.join(GEN_DIR, 'verbs_scored.tsv'), 'utf8').trim().split('\n');
  const vHdr = verbsTsv[0].split('\t');
  const iWord = vHdr.indexOf('word');
  const iPass10 = vHdr.indexOf('passes_10yo');
  const verified10yoVerbs = new Set();
  for (let i = 1; i < verbsTsv.length; i++) {
    const cols = verbsTsv[i].split('\t');
    if (cols[iPass10] === '1') verified10yoVerbs.add(cols[iWord]);
  }
  for (const w of vPrime) {
    assert.ok(verified10yoVerbs.has(w), `V_PRIME verb "${w}" did not pass 10yo gate in verbs_scored.tsv`);
  }
  for (const w of viPrime) {
    assert.ok(verified10yoVerbs.has(w), `VI_PRIME verb "${w}" did not pass 10yo gate in verbs_scored.tsv`);
  }
  // Confirm zero participial-adjective, rare-jargon, or intransitive-only leaks in verb.txt
  const verbSetAll = new Set(verbs);
  for (const partAdj of ['striped', 'speckled', 'curved', 'arched', 'angled', 'padded', 'scented', 'perfumed', 'terraced', 'tiered']) {
    assert.ok(!verbSetAll.has(partAdj), `Participial adjective "${partAdj}" leaked into verb.txt`);
  }
  for (const jargon of ['bridged', 'bolstered', 'gilded', 'spanned', 'flanked', 'embossed', 'adorned', 'veiled', 'cloaked', 'tethered', 'latched', 'sifted', 'pried']) {
    assert.ok(!vPrime.has(jargon), `Rare/stiff adult verb "${jargon}" leaked into V_PRIME`);
  }
  for (const intrOnly of ['jumped', 'walked', 'ran', 'slept', 'smiled', 'laughed', 'galloped', 'sparkled']) {
    assert.ok(!verbSetAll.has(intrOnly), `Intransitive-only verb "${intrOnly}" leaked into transitive verb.txt`);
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
    // v0.3 gross/violent verb scrubs + v0.3.2 slang/innuendo/typo verb scrubs
    'puked', 'barfed', 'vomited', 'burped', 'farted', 'belched', 'peed', 'pooped',
    'stabbed', 'strangled', 'murdered', 'killed', 'maimed', 'choked',
    'fingered', 'squirted', 'blacked', 'tinkled', 'sprained', 'bloodied',
    'severed', 'clobbered', 'mummified', 'infested', 'catched', 'cutted',
    'cuted', 'pated', 'bended',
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
