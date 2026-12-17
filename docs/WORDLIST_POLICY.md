# Wordlist Policy & Red-Team Curation Guide (`v0.2-alpha`)

`4words`'s mental imagery, spoken clarity, and brand safety live or die by the quality of its **10,290 unique words across 6 strictly pairwise-disjoint slots**. Safety, clarity, global homophone exclusion, and core semantic compatibility are enforced structurally by [`pipeline/build_lexicon.py`](../pipeline/build_lexicon.py) and [`pipeline/build_neural_tables.py`](../pipeline/build_neural_tables.py).

---

## 1. 6-Slot Structure, Exact Sizes & Semantic Prefix Blocks

Mirrored between [`pipeline/semantic_classes.py`](../pipeline/semantic_classes.py) and the `FWPK` v1 binary header read by [`src/core/packer.js`](../src/core/packer.js):

| File | Total | Index Slice | Semantic Block | Allowed Content & Hard Guardrail Role |
|---|---|---|---|---|
| `prep.txt` | `26` | `0..25` | `PREP` | Crisp spatial prepositions (`above`, `beneath`, `inside`, `under`, …) for T4 `Spatial-Prep` |
| `adv.txt` | `84` | `0..83` | `ADV` | Strictly physical/visual/motion `-ly` manner adverbs (`slowly`, `gently`, `neatly`, `silently`…; zero human-emotion/epistemic adverbs) for T2 `SVO-Adv` |
| `adj.txt` | `600` | `0..199` (`200`) | `A_R1_UNIV` | **100% curated** Royal Order 1 universal size/age/shape/visual adjectives |
| `adj.txt` | `600` | `200..254` (`55`) | `A_R1_MOOD` | **100% curated** Royal Order 1 animate-mood adjectives (`brave`, `happy`, `shy`…) → **Animate `N` only** |
| `adj.txt` | `600` | `255..489` (`235`) | `A_R2_UNIV` | **100% curated** Royal Order 2 color/material/texture/weather adjectives |
| `adj.txt` | `600` | `490..519` (`30`) | `A_R2_TASTE` | **100% curated** Royal Order 2 culinary/taste adjectives (`crispy`, `spicy`, `ripe`…) → **Food/Plant `N` only** |
| `adj.txt` | `600` | `520..599` (`80`) | `A_T3` | Curated Tier 3 Wilderness/Ocean tail adjectives (**zero raw Brysbaert sweep**) |
| `verb.txt` | `600` | `0..99` (`100`) | `V_PHYS` | Strictly spatial/optical/contact transitive verbs (`covered`, `framed`, `mirrored`, `shaded`, `bridged`…) valid for inanimate OR agent `N1` |
| `verb.txt` | `600` | `100..479` (`380`) | `V_AGENT` | Agentive action/craft/eating/movement verbs (`built`, `found`, `baked`, `ate`…) → **Animate & Force/Vehicle `N1 < 480` ONLY** |
| `verb.txt` | `600` | `480..599` (`120`) | `V_T3` | Tier 3 tail transitive past verbs |
| `verb_intr.txt` | `180` | `0..179` | `V_INTR` | Vivid drawable intransitive past verbs (`fell`, `glowed`, `vanished`, `creaked`…) for T3 `Royal-Intr` (animate-only & plant-only verbs hard-gated in `Q_nvi`) |
| `noun.txt` | `8,800` | `0..299` (`300`) | `N_ANIM` | Recognizable animate creatures (`dog`, `cat`, `fox`, `bear`, `owl`, `otter`…) |
| `noun.txt` | `8,800` | `300..479` (`180`) | `N_FORCE` | Natural forces, celestial bodies, vehicles & machines (`boat`, `ship`, `train`, `lamp`, `bell`, `moon`…) |
| `noun.txt` | `8,800` | `480..839` (`360`) | `N_FOOD` | Concrete foods, fruits, vegetables, baked goods, trees & flowers (`apple`, `pie`, `peach`, `oak`…) |
| `noun.txt` | `8,800` | `840..4,299` (`3,460`) | `N_OBJ_T1A` | Ultra-concrete (`Conc.M >= 3.65`), CMUdict-verified everyday physical objects & places (Tier 1A core) |
| `noun.txt` | `8,800` | `4,300..7,499` (`3,200`) | `N_OBJ_T1B` | Concrete Brysbaert nouns for Tier 1B Rural Habited (`30–75 km`) |
| `noun.txt` | `8,800` | `7,500..8,799` (`1,300`) | `N_DEEP_T3` | Real Brysbaert nouns strictly for Tier 3 Wilderness & Oceans (zero `/usr/share/dict/web2` gibberish) |

---

## 2. Hard Linguistic, Mental-Imagery & Speech Hygiene Rules

Enforced automatically by [`pipeline/word_filters.py`](../pipeline/word_filters.py) and [`pipeline/build_lexicon.py`](../pipeline/build_lexicon.py), and verified by [`tests/wordlists.test.js`](../tests/wordlists.test.js) and [`tests/sentence_quality.test.js`](../tests/sentence_quality.test.js):

1. **Orthography**: Strictly lowercase ASCII `[a-z]{3,12}` — no hyphens, spaces, apostrophes, or accents.
2. **Global Cross-Slot Disjointness**: All 6 wordlists have `∅` pairwise intersection.
3. **ZERO Global US ARPAbet & UK-RP Homophones (Within OR Across All 6 Slots)**: Every word is checked against `data/raw/cmudict.dict` (stress-stripped US ARPAbet) plus non-rhotic UK RP coda-`R` merging (`boar/bore`, `floor/flaw`, `pear/pair`, `new/knew`, `blew/blue`, `plain/plane`). Zero collisions exist anywhere across all `10,290` words.
4. **Mental-Imagery-First Ranking**: Scores reward high Brysbaert `Conc.M`, low `Conc.SD` (strong inter-rater visual consensus), `Percent_known >= 0.95`, 1–2 syllable brevity, spelling transparency, and 100% CMUdict coverage in Tier 1A.
5. **100% Curated Visual Adjectives**: All `600` adjectives come strictly from audited visual/sensory/mood/taste lists; predicative-only adjectives (`alive`, `alone`, `ahead`, `asleep`, `awake`) and raw Brysbaert adjective sweeps are banned.
6. **UK / US Spelling Parity**: Both variants of divergent spellings (`colour/color`, `grey/gray`, `tyre/tire`, `plough/plow`, `doughnut/donut`, `travelled/traveled`, etc.) are excluded.
7. **Zero Same-Root Echoes**: Pair tables hard-zero any `(Noun, Verb)` or `(Noun, VerbIntr)` pair sharing a lemma stem.

---

## 3. Mandatory Safety Exclusion Categories

Blanket bans (`SAFETY_BANNED`, `SAFETY_SUBSTR_RE`, and medical-suffix rules in [`pipeline/word_filters.py`](../pipeline/word_filters.py)) eliminate across ALL tiers:

1. **Zero Humans, Protected Roles & Family Compounds**: No professions, roles, ages, nationalities, religions, or human compounds (`child`, `coroner`, `chaplain`, `clergy`, `stepparent`, `milkmaid`, `shipmate`, `informer`, `townspeople`, etc.).
2. **Zero Body Parts, Internal Organs & Sexual/Reproductive Anatomy**.
3. **Zero Weapons, Violence, Crime, Slurs & Morbid Concepts**.
4. **Zero Sexual Terms, Adult Search Terms, Profanity & Pub-Level Innuendo**.
5. **Zero Medical/Surgical Procedures, Conditions, Drugs & Alcohol**: Includes automatic suffix blocking (`*ostomy`, `*ectomy`, `*oscopy`, `*plasty`, `*emia`, `*uria`, `*rrhea`) banning `colostomy`, `colonoscopy`, `mastectomy`, `hysterectomy`, `appendectomy`, `mammography`, etc., plus pharmaceuticals and intoxicants.
6. **Zero Consumer/Social Brands**: No `youtube`, `facebook`, `wikipedia`, `photoshop`, `nike`, `ebay`, `xbox`, `rolex`, etc.

---

## 4. How to Red-Team & Purge an Unwanted Word

Spotted an awkward, abstract, or unsafe word? Run this exact workflow:

1. Add the word (and any root/suffix pattern if appropriate) to [`pipeline/word_filters.py`](../pipeline/word_filters.py) (or `BAD_ADJS_STAGE1` / `BAD_VERBS_STAGE1` in [`pipeline/semantic_classes.py`](../pipeline/semantic_classes.py)).
2. Add the word to the regression list in [`tests/wordlists.test.js`](../tests/wordlists.test.js).
3. Rebuild the lexicon, neural tables, control groups, and GPT-2 benchmark:
   ```bash
   python3 pipeline/build_lexicon.py
   /Users/j/code/paint-outline/.venv/bin/python pipeline/build_neural_tables.py
   npm run build:control:habited
   npm run eval:sentences
   ```
4. Verify all checks pass and rebuild static production assets:
   ```bash
   python3 -m unittest discover -s pipeline -p "test_*.py"
   npm test
   npm run build
   ```
