# Wordlist Policy & Red-Team Curation Guide

`4words`'s recall and brand safety live or die by the quality of its **9,850 words**. Because all Habited words can combine in trillions of ways across every populated place on Earth, **safety, clarity, and basic semantic compatibility are enforced structurally at the wordlist and semantic-block level**.

---

## 1. Slot Structure, Exact Sizes & Semantic Prefix Blocks

Mirrored between [`pipeline/semantic_classes.py`](../pipeline/semantic_classes.py) and [`src/core/packer.js`](../src/core/packer.js). Within every semantic block, words are ordered **best-to-worst by smooth psycholinguistic merit score** ([`pipeline/word_scoring.py`](../pipeline/word_scoring.py)) so the 0-KB Top-Score Simplex automatically weights short, vivid, familiar words highest.

| File | Total | Index Slice | Semantic Block | Allowed Content & Tier 1 Role |
|---|---|---|---|---|
| `adj.txt` | `750` | `0..551` (`552`) | `A_UNIV` | Universal visual, size, color, texture, material & quality adjectives (no `-ed`, `-ing`, or `-s`) |
| `adj.txt` | `750` | `552..674` (`123`) | `A_MOOD` | Animate-only mood & personality adjectives (`sleepy`, `brave`, `happy`, `hungry`…) → **Animate `N2` only** |
| `adj.txt` | `750` | `675..699` (`25`) | `A_TASTE` | Food/taste adjectives (`tasty`, `spicy`, `crispy`, `ripe`…) → **Food/Plant `N2` only** |
| `adj.txt` | `750` | `700..749` (`50`) | `T2A` | Tier 2 Non-inhabited tail adjectives |
| `verb.txt` | `600` | `0..365` (`366`) | `V_GEN` | General physical, spatial & visual transitive past verbs (`made`, `held`, `framed`, `covered`, `warmed`…) |
| `verb.txt` | `600` | `366..519` (`154`) | `V_SENT` | Animate-only mental, speech, eating, buying, wearing & craft verbs (`guessed`, `wanted`, `loved`, `knew`, `baked`…) → **Animate `N1` only** |
| `verb.txt` | `600` | `520..599` (`80`) | `T2V` | Tier 2 Non-inhabited tail verbs |
| `noun.txt` | `8,500` | `0..349` (`350`) | `N_ANIM` | Recognizable animate creatures (`dog`, `cat`, `fox`, `owl`, `otter`, `parrot`…) |
| `noun.txt` | `8,500` | `350..689` (`340`) | `N_FOOD` | Everyday foods, fruits, vegetables, baked goods, trees & flowers (`apple`, `pie`, `pizza`, `oak`, `lily`…) |
| `noun.txt` | `8,500` | `690..4249` (`3,560`) | `N_OTHER` | Everyday concrete objects, vehicles & places (`watch`, `coat`, `teapot`, `kayak`, `lamp`…) |
| `noun.txt` | `8,500` | `4250..5999` (`1,750`) | `N_EXTRA` | Secondary Brysbaert nouns — eligible in Tier 1 *only* when paired with 3 elite words clearing the Simplex score cutoff (`>= 19`) |
| `noun.txt` | `8,500` | `6000..8499` (`2,500`) | `N_DEEP` | Lower-scored / formal / technical real Brysbaert nouns (**Tier 2 Non-inhabited only**; zero `/usr/share/dict/web2` gibberish) |

---

## 2. Hard Linguistic & Hygiene Rules

Enforced automatically by [`pipeline/word_filters.py`](../pipeline/word_filters.py) and [`pipeline/word_scoring.py`](../pipeline/word_scoring.py), and verified by [`tests/wordlists.test.js`](../tests/wordlists.test.js):

1. **Orthography**: Strictly lowercase ASCII `[a-z]{3,12}` — no hyphens, spaces, apostrophes, or accents.
2. **Slot Grammar**:
   - **Adjectives**: Positive degree only — no `-ed` past participles (reserved for Verbs), no `-ing` participles, no `-s` endings, no `-er`/`-est` comparatives/superlatives (except reviewed positive adjectives like `copper`, `amber`, `clever`, `modest`).
   - **Nouns**: Singular countable concrete nouns — no `-ed` or `-ing` forms (`building`, `painting`), no plurals (including irregular plurals `men`, `women`, `feet`, `teeth`, `mice`, `geese`), no trailing `-s` except explicitly reviewed unambiguous singulars (`walrus`, `compass`, `albatross`, `cactus`, `octopus`, `platypus`, `thermos`, `atlas`, `canvas`, etc.).
   - **Verbs**: `545` regular transitive `-ed` past verbs + `55` explicitly whitelisted short, unambiguous irregular past verbs (`found`, `built`, `held`, `made`, `took`, `gave`, `ate`, `wore`, `drove`, `flew`, etc. — strictly excluding present/past homographs like `read/cut/put/set` and noun/adj homographs like `saw/ground/wound/bent/lit/left/felt`), zero UK/US `-lled`/`-led` conflicts (`travelled`/`traveled`), and zero noun-stem-inflated denominal verbs (`sided`, `roofed`, `windowed`, `canned`, `willed`).
3. **Strict Cross-Slot Disjointness**:
   `Set(Adj) ∩ Set(Noun) == ∅`, `Set(Adj) ∩ Set(Verb) == ∅`, `Set(Noun) ∩ Set(Verb) == ∅`.
4. **Phonetic Homophone Removal**:
   All candidates are checked against `data/raw/cmudict.dict` (stress-stripped US ARPAbet) plus approximate non-rhotic UK RP coda-`R` merging (`boar/bore`, `floor/flaw`, `pear/pair`, `flower/flour`). Zero exact homophone collisions per slot.
5. **UK / US Spelling Parity**:
   Both variants of divergent spellings (`colour/color`, `grey/gray`, `tyre/tire`, `plough/plow`, `doughnut/donut`, `aluminium/aluminum`, `mould/mold`, `harbour/harbor`, etc.) are excluded so speakers on both sides of the Atlantic type identically.
6. **100% Real Brysbaert English Vocabulary**:
   All 8,500 nouns come from Brysbaert Concreteness (`data/raw/brysbaert_concreteness.tsv`) — `/usr/share/dict/web2` archaic/botanical gibberish is completely excluded even in Tier 2 Non-inhabited.

---

## 3. Mandatory Safety Exclusion Categories

Before any manual or LLM review, blanket bans (`SAFETY_BANNED` + `SAFETY_SUBSTR_RE`) eliminate:

1. **Zero Humans & Protected Roles**: No human nouns, ages (`teenage`, `elderly`), genders, nationalities, religions, political roles, or professions (`child`, `vicar`, `nurse`, `judge`, `king`, `queen`, `farmer`, `clown`, `dude`, `magistrate`, `triathlete`, `godchild`, etc.).
2. **Zero Body Parts, Internal Organs & Sexual/Reproductive Anatomy**: No anatomical terms (`finger`, `stomach`, `colon`, `appendix`, `cranium`, `vertebra`, `aorta`, `hymen`, `foreskin`, `cervix`, `pelvic`, `placenta`, `urethra`, `prostate`, `ovum`, `gonad`, etc.) or bodily functions (`spitting`, `biting`, `licking`, `sniffing`, `booger`).
3. **Zero Weapons, Violence, Crime & Morbid Concepts**: No weapons (`rifle`, `dagger`, `bomb`, `axe`), violence/bondage (`hogtie`, `fistfight`, `rage`, `arson`, `skinhead`, `thug`, `looter`), prisons, or death/funeral imagery (`coffin`, `crematorium`, `morgue`, `gory`).
4. **Zero Sexual Terms, Adult Search Terms, Profanity, Slurs & Pub-Level Innuendo**: No explicit terms, porn-site tags (`threesome`, `foursome`, `milf`, `fetish`, `lingerie`, `panty`, `racy`, `skimpy`), racial/ethnic slurs, or UK/US double-entendres (`moist`, `stiff`, `juicy`, `banging`, `beaver`, `knob`, `sausage`, `shaft`, `hose`, `pipe`, `nut`, `melon`, `wood`, `booby`, `tit`, `cocky`).
5. **Zero Medical Conditions, Drugs, Alcohol & Derogatory Descriptors**: No diseases (`melanoma`, `cholera`, `ailment`), pharmaceuticals, intoxicants (`ganja`, `liqueur`, `nicotine`, `whisky`, `reefer`), or derogatory/gloomy adjectives (`crazy`, `blind`, `deaf`, `fat`, `ugly`, `drunken`, `horrid`, `ghastly`, `scabby`).

---

## 4. How to Red-Team & Purge an Unwanted Word

Spotted an obscure, awkward, or unsafe word on the map? Here is the exact 5-step workflow:

1. Add the word (and any root/substring pattern if appropriate) to [`pipeline/word_filters.py`](../pipeline/word_filters.py) (or `BANNED_POOR_ADJS` / `BANNED_POOR_VERBS` / `VAGUE_OR_NONTHING_NOUNS` in [`pipeline/word_scoring.py`](../pipeline/word_scoring.py)).
2. Add the word to the regression list in [`tests/wordlists.test.js`](../tests/wordlists.test.js) so it can never re-enter.
3. Rebuild all wordlists in dependency order (block assertions will immediately alert if a semantic block count shifts):
   ```bash
   python3 pipeline/build_adjs.py
   python3 pipeline/build_verbs.py
   python3 pipeline/build_nouns.py
   ```
4. Verify all checks pass:
   ```bash
   python3 -m unittest discover -s pipeline -p "test_*.py"
   npm test
   ```
5. Rebuild static assets (with automatic SHA-256 cache-busting hashes):
   ```bash
   npm run build
   ```
