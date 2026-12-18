"""Build a Comprehensive, Psycholinguistically Grounded + GPT-2 Probed Lexicon of
10-Year-Old-Recognizable Single-Word Concrete Past-Tense English Verbs.

6-Dataset + 4-Axis Neural Methodology (parallel to `pipeline/build_animals_lexicon.py`):
  1. Princeton WordNet 3.1 (`data.verb`, `index.verb`, `verb.exc`, `lexnames`)
       - Exhaustive verb lemma universe, 15 supersenses (lexnames), exact SemCor sense
         ordering, and all 35 syntactic subcategorization frames (#1/#2/#4 intransitive,
         #8/#9 agentive transitive, #10/#11 physical inanimate-subject transitive, #26-#33 clausal).
  2. SUBTLEX-UK (van Heuven et al., 2014) (`data/cache/norms/subtlex_uk_slim.tsv`)
       - Real attested English past-tense surface forms + CBBC (ages 6-12) and CBeebies (<6)
         children's TV frequency, episode dispersion (CD), Zipf scores, and `DomPoS`/`DomPoSLemma`.
  3. Kuperman et al. (2012) Age of Acquisition (`kuperman_aoa_51715.csv`)
       - Direct crowdsourced AoA (years) across surface & lemma forms.
  4. Brysbaert et al. (2019) English Word Prevalence (`brysbaert_prevalence_2019.txt`)
       - Native-speaker `Pknown` & US Zipf across 62k lemmas.
  5. Brysbaert et al. (2014) Concreteness (`data/raw/brysbaert_concreteness.tsv`)
       - Concreteness ratings (`Conc.M`, `Conc.SD`) + US Zipf.
  6. Lancaster Sensorimotor Norms (Lynott et al., 2020) (`lancaster_sensorimotor.csv`)
       - 11 perceptual & bodily-action effector ratings (`Visual`, `Haptic`, `Auditory`,
         `Gustatory`, `Olfactory`, `Hand_arm`, `Foot_leg`, `Mouth`, `Torso`, `Head`),
         quantifying verb visual/kinetic depictability directly!
  7. Offline 4-Axis GPT-2 Syntactic & Semantic Prober (cached in `data/cache/norms/`):
       - Axis 1: Active finite verb vs. participial `-ed` adjective (`striped`, `speckled`,
                 `curved`, `arched`, `angled`, `padded`, `scented` vs. `baked`, `roasted`, `covered`).
       - Axis 2: Direct concrete NP object vs. intransitive sentence-end vs. oblique preposition
                 vs. clause-taking (`that`/`to`) AND concrete vs. abstract object ratio.
       - Axis 3: Inanimate physical subject (`V_PHYS`) vs. force/vehicle subject vs. strictly
                 animate subject (`ANIMATE_ONLY_TRANS_VERBS` / `ANIMATE_ONLY_INTRANS_VERBS`).
       - Axis 4: Object-class affinity (`food_only`, `inanim_only`, `anim_friendly`, `general`).

Outputs:
  - data/cache/norms/gpt2_verb_probes_<hash>.npz   (cached offline GPT-2 probe scores)
  - data/generated/verbs_scored.tsv                (full auditable table of ranked verbs + norms)

Usage:
  /Users/j/code/paint-outline/.venv/bin/python pipeline/build_verbs_lexicon.py
"""
from __future__ import annotations

import csv
import hashlib
import math
import re
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))

from build_animals_lexicon import (
    build_or_load_subtlex_uk,
    load_brysbaert_prevalence_2019,
    load_kuperman_aoa,
)
from word_filters import (
    BANNED_SEXUAL_PROFANITY_INNUENDO,
    BANNED_WEAPONS_AND_VIOLENCE,
    is_safe,
    is_spelling_tricky,
    is_uk_us_divergent,
    is_valid_orthography,
    load_cmudict,
    uk_rp_keys,
)
from word_scoring import load_brysbaert, syllable_count

NORMS_DIR = ROOT / "data/cache/norms"
RAW_DIR = ROOT / "data/raw"
GEN_DIR = ROOT / "data/generated"

WN_ZIP = NORMS_DIR / "wordnet.zip"
LANCASTER_CSV = NORMS_DIR / "lancaster_sensorimotor.csv"

ASCII_VERB_RE = re.compile(r"^[a-z]{3,11}$")

# WordNet concrete visual/physical/action supersenses (vs abstract cognition/stative/social/communication/emotion)
CONCRETE_LEXNAMES = frozenset({
    "verb.motion",
    "verb.contact",
    "verb.creation",
    "verb.consumption",
    "verb.perception",
    "verb.change",
    "verb.body",
    "verb.weather",
    "verb.possession",
    "verb.competition",
})
ABSTRACT_LEXNAMES = frozenset({
    "verb.cognition",
    "verb.stative",
    "verb.social",
    "verb.communication",
    "verb.emotion",
})

# WordNet subcategorization frame groups
WN_TRANS_FRAMES = frozenset({8, 9, 10, 11, 15, 21, 31})
WN_PHYS_SUBJ_FRAMES = frozenset({10, 11})
WN_INTR_FRAMES = frozenset({1, 2, 4, 22})
WN_CLAUSE_FRAMES = frozenset({24, 25, 26, 28, 29, 30, 32, 33, 34, 35})

# Clean, unambiguous irregular past-tense verbs mapped to their WordNet lemma.
# Strictly excludes:
#   - present/past homographs (cut, put, set, hit, let, bet, cast, cost, hurt, shut, split, spread, read, beat)
#   - noun/adj homographs (saw, ground, wound, bent, bound, bore, left, felt, bit, shot, dove, rose?)
#     Note: `rose` is included for intransitive (not in noun.txt — wait: let's check if `rose` is in noun.txt!).
#   - past-participle-only forms (done, gone, known, grown, born, drawn, shown, blown, begun, thrown, worn, sung, flown, torn)
#   - UK/US irregular splits (learnt, burnt, smelt, spelt, dreamt, spoilt)
#   - auxiliaries/modals/abstract communication/violence (did, had, said, told, thought, meant, fought, spoke, bled, shot, slew, smote)
IRREGULAR_PAST_TO_LEMMA: dict[str, str] = {
    # Core concrete transitive irregulars
    "found": "find",
    "built": "build",
    "caught": "catch",
    "bought": "buy",
    "brought": "bring",
    "held": "hold",
    "kept": "keep",
    "made": "make",
    "sold": "sell",
    "took": "take",
    "gave": "give",
    "sent": "send",
    "wore": "wear",
    "drew": "draw",
    "threw": "throw",
    "hid": "hide",
    "dug": "dig",
    "fed": "feed",
    "wrote": "write",
    "chose": "choose",
    "broke": "break",
    "shook": "shake",
    "drove": "drive",
    "flew": "fly",
    "grew": "grow",
    "heard": "hear",
    "swept": "sweep",
    "stole": "steal",
    "froze": "freeze",
    "wove": "weave",
    "flung": "fling",
    "swung": "swing",
    "rode": "ride",
    "tore": "tear",
    "struck": "strike",
    "drank": "drink",
    "sank": "sink",
    "rang": "ring",
    "sang": "sing",
    "ate": "eat",
    "blew": "blow",
    "lit": "light",
    "hung": "hang",
    "spun": "spin",
    "stuck": "stick",
    "lost": "lose",
    "won": "win",
    "met": "meet",
    "led": "lead",
    "rebuilt": "rebuild",
    "remade": "remake",
    "overtook": "overtake",
    # Core vivid intransitive irregulars
    "ran": "run",
    "swam": "swim",
    "fell": "fall",
    "rose": "rise",
    "stood": "stand",
    "sat": "sit",
    "slept": "sleep",
    "shone": "shine",
    "woke": "wake",
    "awoke": "awake",
    "crept": "creep",
    "slid": "slide",
    "leapt": "leap",
    "sprang": "spring",
    "shrank": "shrink",
    "clung": "cling",
    "knelt": "kneel",
    "fled": "flee",
    "sped": "speed",
    "burst": "burst",
}

# Lemmas whose true past tense is irregular (so child/typo `-ed` forms like `catched`, `cutted`, `runned` are NEVER valid!)
IRREGULAR_ONLY_LEMMAS = frozenset({
    "catch", "cut", "eat", "take", "run", "buy", "teach", "bring", "sink",
    "drink", "hide", "dig", "feed", "build", "keep", "hold", "send", "spend",
    "lend", "wear", "tear", "break", "shake", "drive", "ride", "write",
    "choose", "steal", "freeze", "speak", "grow", "blow", "throw", "fly",
    "draw", "know", "swim", "fall", "rise", "stand", "sit", "sleep", "sweep",
    "creep", "slide", "spring", "shrink", "cling", "flee", "come", "go",
    "make", "give", "find", "sell", "tell", "pay", "win", "meet", "lead",
    "stick", "spin", "strike", "lose", "hear", "put", "set", "hit", "let",
    "shut", "split", "spread", "read", "beat", "bite", "fight", "think",
    "say", "see", "feel", "leave", "shoot", "bleed", "breed", "fling",
    "swing", "burst", "hurt", "cost", "bet", "cast", "kneel", "leap",
    "weave", "sing", "ring", "hang", "light", "wake", "awake",
})

# Non-past-tense words ending in -ed (nouns, adjectives, present stems)
NON_PAST_ED_WORDS = frozenset({
    "embed", "shed", "sled", "shred", "bred", "pled", "need", "feed",
    "seed", "reed", "deed", "creed", "bleed", "speed", "greed", "tweed", "steed",
    "red", "bed", "wed", "med", "ted", "zed", "ped", "ced", "hed",
    "coed", "moped", "biped", "quadruped", "hundred", "kindred", "hatred",
    "sacred", "wicked", "naked", "ragged", "rugged", "jagged", "crooked",
    "wretched", "beloved", "blessed", "cursed", "aged", "learned", "dogged",
    "winged", "horned", "striped", "spotted_adj", "speckled", "checkered",
    "patterned", "textured", "multicolored", "colored", "coloured", "bearded",
    "haired", "eyed", "eared", "legged", "footed", "handed_adj", "armed", "headed",
    "necked", "backed", "bellied", "tailed", "clawed", "hoofed", "feathered",
    "furred", "scaled_adj", "shelled", "peaked", "domed", "roofed", "walled",
    "fenced", "wooded", "forested", "grassed", "terraced", "tiered", "stepped",
    "arched", "curved", "angled", "sloped", "slanted", "tilted_adj", "tapered",
    "pointed", "rounded", "squared", "beveled", "fluted", "grooved", "ribbed",
    "ridged", "notched", "serrated", "scalloped", "pleated", "ruffled", "frilled",
    "laced", "beaded", "jeweled", "studded", "spiked", "barbed", "hooked",
    "forked", "branched", "knotted", "braided_adj", "plaited", "quilted",
    "tufted", "padded", "upholstered", "lined", "rimmed", "edged",
    "bordered", "fringed", "hemmed", "cuffed", "collared", "hooded", "cloaked",
    "veiled", "masked", "capped", "crowned", "ringed", "banded", "belted",
    "strapped", "buckled", "zipped_adj", "buttoned_adj", "hinged", "latched",
    "jointed", "linked", "chained", "caged", "penned", "potted", "canned",
    "bottled_adj", "boxed", "crated", "bagged", "sacked", "barreled", "jarred",
    "salted_adj", "spiced_adj", "sweetened_adj", "scented", "perfumed",
    "flavored", "candied", "honeyed", "buttered_adj", "frosted_adj", "glazed_adj",
    "iced_adj", "chilled_adj", "charred", "parched", "withered", "wilted_adj",
    "bloated", "cramped", "crowded", "cluttered", "tangled_adj", "matted",
    "faded_adj", "tarnished", "rusted", "weathered", "eroded", "cracked_adj",
    "chipped_adj", "dented_adj", "warped", "twisted_adj", "gnarled", "stunted",
    "shrunken", "swollen", "bloated", "poised", "perched_adj", "seated",
    "stranded", "marooned", "abandoned", "deserted", "haunted", "cursed",
    "doomed", "damned", "hallowed", "fabled", "storied", "renowned", "famed",
    "celebrated", "acclaimed", "esteemed", "beloved", "cherished", "treasured",
    "prized", "valued", "favored", "preferred", "chosen", "selected", "featured",
    "limited", "restricted", "reserved", "dedicated", "devoted", "committed",
    "engaged", "married", "divorced", "widowed", "orphaned", "retired",
    "employed", "unemployed", "skilled", "trained", "educated", "learned",
    "gifted", "talented", "experienced", "seasoned", "cultured", "refined",
    "sophisticated", "polished_adj", "civilized", "mannered", "tempered",
    "natured", "minded", "hearted", "spirited", "willed", "witted", "tongued",
    "faced", "skinned", "complexioned", "blooded", "boned", "muscled",
    "bodied", "sized", "shaped", "styled", "themed", "based", "powered",
    "driven", "fueled", "operated", "controlled", "guided_adj", "assisted",
    "mounted", "fitted", "equipped", "armed", "armored", "shielded_adj",
    "protected_adj", "guarded_adj", "secured", "insured",
    "certified", "licensed", "registered", "patented", "branded", "trademarked",
    "copyrighted", "authorized", "approved", "verified", "confirmed",
    "validated", "authenticated", "accredited", "chartered", "incorporated",
    "united", "allied", "federated", "associated", "affiliated", "related",
    "connected", "linked", "coupled", "paired", "matched_adj", "mated",
    "mixed_adj", "blended_adj", "assorted", "varied", "diversified",
    "specialized", "customized", "personalized", "tailored", "detailed",
    "complicated", "complex", "involved", "advanced", "developed", "evolved",
    "established", "settled", "fixed_adj", "determined", "decided", "resolved",
    "assured", "guaranteed", "promised", "destined", "fated", "intended",
    "planned", "scheduled", "timed", "dated", "outdated", "antiquated",
    "aged", "matured", "fermented", "distilled", "processed",
    "manufactured", "fabricated", "crafted_adj", "forged_adj", "molded",
    "casted", "printed_adj", "published", "recorded_adj", "filmed", "televised",
    "broadcasted", "wired", "corded", "cordless", "unplugged", "disconnected",
    # Emotional/mental past-participle adjectives (NOT physical actions!)
    "amazed", "amused", "annoyed", "ashamed", "astonished", "astounded",
    "baffled", "bewildered", "bored", "charmed", "confused", "contented",
    "convinced", "delighted", "depressed", "disappointed", "disgusted",
    "dismayed", "distressed", "disturbed", "embarrassed", "enchanted",
    "encouraged", "entertained", "enthused", "excited", "exhausted",
    "fascinated", "fatigued", "flattered", "flustered", "frightened",
    "frustrated", "gratified", "horrified", "humiliated", "impressed",
    "infuriated", "inspired", "interested", "intimidated", "intrigued",
    "irritated", "jaded", "mortified", "moved", "mystified", "offended",
    "outraged", "overwhelmed", "panicked", "perplexed", "perturbed", "pleased",
    "puzzled", "refreshed", "relaxed", "relieved", "repulsed", "revived",
    "satisfied", "scared", "shocked", "sickened", "soothed", "startled",
    "stressed", "stunned", "surprised", "terrified", "thrilled", "tired",
    "touched", "troubled", "unnerved", "unsettled", "upset", "vexed",
    "wearied", "worried", "wound", "alarmed", "agitated", "appalled",
    "bemused", "captivated", "comforted", "concerned", "crushed_adj",
    "dazed", "devastated", "disheartened", "disillusioned", "disoriented",
    "distracted", "drained_adj", "elated", "emboldened", "energized",
    "enraged", "enraptured", "enticed", "entranced", "exasperated",
    "exhilarated", "floored", "galvanized", "gripped_adj", "heartened",
    "humbled", "incensed", "inflamed", "irked", "jolted", "maddened",
    "mesmerized", "miffed", "mollified", "nerved", "numbed", "pacified",
    "peeved", "petrified", "piqued", "placated", "rattled_adj", "reassured",
    "repelled", "riveted_adj", "ruffled_adj", "saddened", "sated", "shaken",
    "shamed", "sobered", "spooked", "staggered", "stifled", "stimulated",
    "stirred_adj", "stumped", "stymied", "subdued", "tempted", "tickled_adj",
    "tormented", "transfixed", "traumatized", "unmoved", "uplifted", "winded",
})

# Strict storybook safety / violence / gross / negative / non-vivid verb banlist
VERB_SAFETY_AND_MOOD_BANS = frozenset({
    # Violence, harm, weapons, death, crime, destruction
    "killed", "murdered", "stabbed", "strangled", "choked", "shot", "bombed",
    "assaulted", "attacked", "injured", "wounded", "tortured", "raped",
    "abused", "harmed", "died", "drowned", "bled", "suffocated", "poisoned",
    "slaughtered", "butchered", "executed", "hanged", "assassinated",
    "massacred", "maimed", "crippled", "mutilated", "beheaded", "decapitated",
    "impaled", "slashed", "hacked", "stabbed", "skewered", "pierced",
    "bludgeoned", "battered", "beaten", "whipped", "flogged", "lashed",
    "slapped", "punched", "slugged", "bashed", "smashed", "crashed", "clashed",
    "clubbed", "pummeled", "thrashed", "mauled", "mangled", "maimed",
    "wrecked", "ruined", "destroyed", "demolished", "obliterated", "devastated",
    "ravaged", "pillaged", "plundered", "looted", "robbed", "mugged",
    "burgled", "hijacked", "kidnapped", "abducted", "arrested", "jailed",
    "imprisoned", "detained", "handcuffed", "shackled", "chained", "caged",
    "convicted", "sentenced", "indicted", "prosecuted", "sued", "fined",
    "ambushed", "raided", "invaded", "conquered", "besieged", "occupied",
    "battled", "fought", "warred", "dueled", "brawled", "scuffled", "wrestled",
    "fired", "blasted", "exploded", "detonated", "torched", "burned", "burnt",
    "scorched", "scalded", "seared", "singed", "charred", "incinerated",
    "crushed", "trampled", "stomped_tr", "squashed", "flattened_tr",
    "hunted", "stalked", "snared", "poached", "skinned", "gutted", "flayed",
    "trapped_bad", "poisoned", "infected", "contaminated", "polluted",
    "bruised", "scarred", "scratched_bad", "bitten", "stung", "clawed",
    "bullied", "harassed", "threatened", "intimidated", "terrorized",
    "tormented", "taunted", "mocked", "teased", "insulted", "humiliated",
    "betrayed", "cheated", "scammed", "swindled", "deceived", "tricked",
    "lied", "forged_bad", "counterfeited", "smuggled", "bribed", "extorted",
    "blackmailed", "framed_bad", "blamed", "accused", "condemned", "cursed",
    "damned", "swore", "cussed", "scolded", "berated", "rebuked", "punished",
    "banished", "exiled", "expelled", "evicted", "fired", "sacked", "ditched",
    "abandoned", "deserted", "neglected", "ignored", "rejected", "refused",
    "denied", "forbade", "banned", "barred", "blocked_bad", "censored",
    "silenced_bad", "suppressed", "oppressed", "enslaved", "exploited",
    "hated", "despised", "loathed", "detested", "resented", "envied",
    "feared", "dreaded", "panicked", "freaked", "suffered", "agonized",
    "grieved", "mourned", "wept", "cried", "sobbed", "wailed", "moaned",
    "groaned", "whimpered", "whined", "complained", "grumbled", "muttered",
    "snarled", "growled", "hissed", "spat", "shrieked", "screamed", "yelled",
    "scowled", "frowned", "glared", "pouted", "sulked", "fumed", "raged",
    "stormed_bad", "ranted", "raved", "snapped_bad", "barked_bad",
    # Bodily / gross / medical / innuendo / awkward
    "puked", "barfed", "vomited", "burped", "farted", "belched", "peed",
    "pooped", "urinated", "defecated", "drooled", "slobbered", "sneezed",
    "coughed", "snored", "wheezed", "choked", "gagged", "retched", "heaved",
    "sweated", "perspired", "bled", "oozed", "seeped", "festered", "rotted",
    "decayed", "spoiled", "curdled", "soured", "stank", "reeked", "smelled_bad",
    "soiled", "stained_bad", "smeared", "muddied", "dirtied", "filthy",
    "shaved", "waxed_bad", "plucked_bad", "tweaked", "pinched_bad", "poked_bad",
    "jabbed", "prodded", "pricked", "gouged", "boned", "stoned", "cocked",
    "balled", "jawed", "keyed", "spiked", "tooted", "smoked", "vaped",
    "injected", "dosed", "drugged", "sedated", "medicated", "vaccinated",
    "operated", "amputated", "dissected", "examined_med", "diagnosed",
    "stripped", "undressed", "exposed", "flashed", "mooned", "groped",
    "fondled", "caressed", "stroked", "seduced", "flirted", "courted",
    "dated", "married", "divorced", "eloped", "mated", "bred", "spawned",
    "hatched_tr", "nursed", "suckled", "weaned", "spanked", "paddled_bad",
    "whipped", "mounted", "rode_bad", "humped", "pumped", "rammed", "thrust",
    "banged", "screwed", "nailed", "bolted_bad", "hammered_bad", "drilled_bad",
    "stuffed", "crammed", "jammed", "plugged", "poked", "rubbed", "licked",
    "sucked", "swallowed", "gobbled", "gulped", "chugged", "boozed",
    "kissed", "hugged_ok", "cuddled_ok", "snuggled_ok", "petted_bad",
    "bathed", "showered", "soaped", "lathered", "massaged", "pampered",
    "panted", "gasped", "heaved", "throbbing", "throbbed", "pulsed",
    "flushed", "blushed", "sweated", "shivered", "trembled", "quivered",
    "shuddered", "flinched", "winced", "cringed", "recoiled", "cowered",
    # Yield `towed` so iconic 10yo animal `toad` stays in N_ANIM!
    "towed",
    # Yield `waded`? Check homophone with `weighed` — keep whichever is stronger!
    # Abstract / bureaucratic / business / legal / mental / communicative / vague verbs
    "used", "tried", "needed", "wanted", "liked", "loved", "hated", "wished",
    "hoped", "expected", "believed", "thought", "knew", "realized", "noticed",
    "understood", "remembered", "forgot", "forgave", "imagined", "dreamed",
    "wondered", "doubted", "suspected", "guessed", "assumed", "supposed",
    "presumed", "figured", "reckoned", "considered", "pondered", "contemplated",
    "decided", "determined", "resolved", "concluded", "judged", "evaluated",
    "assessed", "estimated", "calculated", "computed", "analyzed", "studied",
    "researched", "investigated", "examined", "inspected", "reviewed", "audited",
    "surveyed", "monitored", "observed", "witnessed", "perceived", "sensed",
    "recognized", "identified", "distinguished", "compared", "contrasted",
    "preferred", "favored", "valued", "appreciated", "respected", "trusted",
    "admired", "envied", "pitied", "missed", "regretted", "resented",
    "enjoyed", "relished", "savored", "cherished", "adored", "worshiped",
    "celebrated", "honored", "praised", "commended", "applauded",
    "thanked", "blessed", "greeted", "welcomed", "invited", "hosted", "visited",
    "attended", "joined_social", "participated", "volunteered", "cooperated",
    "collaborated", "competed", "contested", "challenged", "opposed", "resisted",
    "protested", "objected", "argued", "debated", "disputed", "quarreled",
    "discussed", "talked", "spoke", "chatted", "conversed", "gossiped",
    "whispered", "mumbled", "murmured", "stuttered", "stammered", "shouted",
    "called", "asked", "inquired", "questioned", "quizzed", "interviewed",
    "answered", "replied", "responded", "explained", "described", "defined",
    "clarified", "illustrated", "demonstrated", "proved", "verified", "confirmed",
    "claimed", "stated", "declared", "announced", "proclaimed", "reported",
    "informed", "notified", "advised", "warned", "cautioned", "reminded",
    "suggested", "proposed", "recommended", "urged", "persuaded", "convinced",
    "coaxed", "tempted", "lured", "enticed", "begged", "pleaded", "implored",
    "demanded", "insisted", "ordered", "commanded", "instructed", "directed",
    "requested", "permitted", "allowed", "enabled", "authorized", "approved",
    "endorsed", "supported_abs", "backed_abs", "sponsored", "funded", "financed",
    "invested", "donated", "contributed", "paid", "owed", "earned", "spent",
    "cost", "priced", "charged", "billed", "taxed", "fined", "rented", "leased",
    "hired", "employed", "recruited", "promoted", "demoted", "transferred",
    "assigned", "appointed", "elected", "nominated", "voted", "campaigned",
    "governed", "ruled", "reigned", "managed", "operated", "administered",
    "supervised", "oversaw", "coordinated", "organized", "arranged_abs",
    "scheduled", "planned", "prepared", "designed_abs", "engineered",
    "developed", "produced", "manufactured", "supplied", "provided", "offered",
    "presented", "submitted", "filed", "logged", "recorded_abs", "documented",
    "listed", "ranked", "rated", "graded", "scored", "tallied", "summed",
    "totaled", "averaged", "counted", "calculated", "budgeted", "saved_money",
    "borrowed", "lent", "loaned", "owned", "possessed", "acquired", "obtained",
    "gained", "achieved", "accomplished", "attained", "fulfilled", "succeeded",
    "failed", "flunked", "lost_abs", "forfeited", "surrendered", "yielded",
    "quit", "resigned", "retired", "started", "began", "commenced", "initiated",
    "launched_abs", "continued", "persisted", "proceeded", "progressed",
    "advanced", "improved", "enhanced", "upgraded", "updated", "modernized",
    "reformed", "revised", "edited", "modified", "altered", "adapted",
    "adjusted", "converted", "transformed", "changed", "varied", "differed",
    "mattered", "counted_intr", "existed", "occurred", "happened", "took_place",
    "lasted", "endured", "remained", "stayed", "continued", "ceased", "ended",
    "finished", "completed", "concluded", "stopped", "halted", "paused_tr",
    "delayed", "postponed", "deferred", "canceled", "cancelled", "suspended",
    "resumed", "restarted", "repeated", "recurred", "cycled_abs",
    "caused", "created_abs", "generated", "triggered", "prompted", "provoked",
    "inspired", "motivated", "encouraged", "influenced", "affected", "impacted",
    "prevented", "avoided", "escaped_tr", "evaded", "eluded", "dodged_ok",
    "solved", "settled", "handled", "dealt", "coped", "managed", "treated",
    "served", "helped", "assisted", "aided", "benefited", "profited",
    "required", "demanded", "deserved", "merited", "warranted", "justified",
    "involved", "included", "contained_abs", "comprised", "consisted",
    "belonged", "depended", "relied", "trusted", "focused", "concentrated",
    "centered", "based", "founded", "established", "formed", "shaped_abs",
    "built_abs", "coded", "programmed", "typed", "emailed", "texted", "phoned",
    "dialed", "googled", "downloaded", "uploaded", "installed", "deleted",
    "clicked", "scrolled", "browsed", "streamed", "posted", "shared_soc",
    "liked_soc", "subscribed", "published", "printed", "copied", "pasted",
    "scanned", "faxed", "wired", "booked", "reserved", "ordered", "shipped",
    "signed", "endorsed", "certified", "registered", "licensed", "patented",
    "implied", "inferred", "deduced", "derived", "cited", "quoted", "referenced",
    "mentioned", "noted", "remarked", "commented", "recalled", "recapped",
    "summarized", "outlined_abs", "detailed", "specified", "indicated",
    "signified", "symbolized", "represented", "depicted", "portrayed",
    "expressed", "conveyed", "communicated", "translated", "interpreted",
    "practiced", "rehearsed", "performed", "acted", "posed", "pretended",
    "faked", "feigned", "mimicked", "imitated", "mocked", "copied",
    "learned", "studied", "taught", "trained", "coached", "tutored", "mentored",
    "educated", "schooled", "graduated", "tested", "quizzed", "checked",
    "verified", "proved", "disproved", "refuted", "debunked", "exposed",
    "revealed_abs", "disclosed", "confessed", "admitted", "acknowledged",
    "conceded", "agreed", "consented", "complied", "obeyed", "conformed",
    "followed_abs", "led_abs", "guided_abs", "ruled", "dominated", "controlled",
    "regulated", "restricted", "limited", "confined", "isolated", "separated",
    "divided_abs", "combined_abs", "integrated", "merged_abs", "united_abs",
    "linked_abs", "connected_abs", "associated", "correlated", "matched_abs",
    "paired_abs", "grouped", "sorted_ok", "classified", "categorized",
    "exceeded", "surpassed", "outgrew", "outnumbered", "outweighed",
    "increased", "decreased", "reduced", "lessened", "diminished", "expanded",
    "extended", "prolonged", "shortened_abs", "lengthened_abs", "multiplied",
    "doubled", "tripled", "halved", "quadrupled", "boosted", "bolstered",
    "strengthened", "weakened", "stabilized", "balanced_ok", "equalized",
    "leveled", "normalized", "standardized", "optimized", "maximized", "minimized",
    "ensured", "guaranteed", "promised", "vowed", "pledged", "swore",
    "dedicated", "devoted", "committed", "engaged", "occupied", "consumed_abs",
    "wasted", "squandered", "conserved", "preserved_ok", "maintained",
    "sustained", "retained", "kept_ok", "held_ok", "released_ok", "freed_ok",
    "removed", "eliminated", "erased", "deleted", "omitted", "excluded",
    "replaced", "substituted", "exchanged", "swapped", "traded", "bartered",
    "returned", "restored_ok", "recovered", "regained", "retrieved",
    "located", "detected", "identified", "discovered_ok", "invented",
    "devised", "formulated", "conceived", "originated", "pioneered",
    "attempted", "endeavored", "strived", "struggled", "labored", "toiled",
    "worked", "functioned", "acted", "behaved", "reacted", "responded",
    "expected", "anticipated", "prepared", "readied",
    # Incomplete deictic / unpleasant / aggressive / awkward / slang / innuendo verbs from audit
    "went", "came", "looked", "ached", "fainted", "limped", "leaked",
    "screeched", "huffed", "thinned", "trashed", "smacked", "damaged",
    "whacked", "chucked", "forced", "shredded", "slammed", "felled",
    "ripped", "breathed", "dressed", "aimed", "sounded", "stuck", "slowed",
    "bared", "bugged", "upped", "pated", "cuted", "cutted", "catched",
    "socked", "shirted", "egged", "cheesed", "corned", "kited", "bussed",
    "caked", "sandwiched", "spooned", "panned", "flagged", "starred",
    "flowered", "pooled", "pawed", "batted", "snaked", "booted", "viewed",
    "milked", "farmed", "drilled", "hammered", "shoved", "tackled",
    "pinched", "scratched", "landed_tr", "fished_intr", "mopped_ok",
    # Audit round 2 scrubs (innuendo, bathroom slang, body-part-only, stiff adult, destructive)
    "fingered", "squirted", "blacked", "tinkled", "inhaled", "greased",
    "bandaged", "downed", "nicked", "nabbed", "clocked", "zapped",
    "clenched", "flexed", "seized", "consumed", "shattered", "clouded",
    "dotted", "swiped", "pickled", "steeped", "sighted", "wagged",
    "collapsed", "stalled", "scrambled", "streaked", "tolled",
    "displayed", "consumed",
    "seemed", "appeared_abs", "looked_abs", "sounded_abs", "felt_abs",
    "became", "turned_abs", "grew_abs", "proved_abs", "remained",
    "faced", "confronted", "encountered", "experienced", "underwent",
    "endured", "tolerated", "bore", "withstood", "survived",
    "aged", "matured", "developed", "evolved", "progressed", "declined",
    "deteriorated", "worsened", "improved", "recovered", "healed", "cured",
    "fended", "rummaged", "vouched", "spaced", "paced", "toned", "spruced",
    "revoked", "repealed", "voided", "convened", "enlisted", "waged", "timed",
    "deducted", "deterred", "fathomed", "endowed", "qualified", "dictated",
    "upstaged", "exerted", "dispersed", "dispensed", "reopened", "starched",
    "cobbled", "diluted", "dissolved", "reclaimed", "targeted", "added",
    "minded", "adopted", "spared", "gifted", "gained", "won", "met", "heard",
    "sold", "bought", "sent", "paid", "lent", "spent", "gave_ok", "took_ok",
    "made_ok", "told", "asked", "named", "titled", "labeled", "tagged",
    "numbered", "lettered", "coded", "marked_ok", "stamped_ok", "signed",
    "bridged", "spanned", "flanked", "gilded", "embossed", "adorned", "graced",
    "veiled", "cloaked", "tethered", "straddled", "latched", "sifted", "pried",
    "etched", "inlaid", "burnished", "annealed", "tempered", "brazed", "caulked",
    "grouted", "mortared", "shingled", "slated", "planked", "decked", "floored",
    "winnowed", "threshed", "baled", "sheaved", "shocked", "casked", "kegged",
    "stoppered", "swaddled", "cinched", "girded", "yoked", "bridled", "haltered",
    "corralled", "paddocked", "stabled", "kenneled", "gaffed", "seined",
    "gleaned", "pared", "julienned", "basted", "decanted", "percolated",
    "muddled", "shimmed", "chocked", "honed", "whetted", "planed", "lathed",
    "coined", "minted", "shucked", "husked", "hulled", "podded", "pitted",
    "dredged", "quarried", "excavated", "trenched", "tunneled", "reaped",
    "soldered", "riveted", "welded", "clamped", "bolted", "fastened", "braced",
    "propped", "wedged", "buckled", "hinged", "hemmed", "rimmed", "banded",
    "jointed", "jotted", "feuded", "jeered", "sneered", "leer", "leered",
    "smirked", "glared", "scoffed", "snorted", "scowled", "balked", "flunked",
    "botched", "bungled", "goofed", "messed", "mucked", "fouled",
})

# Explicit iconic concrete overrides where WordNet sense #1 might be non-concrete
# or we explicitly confirm concrete vivid storybook action!
ICONIC_CONCRETE_VERBS = frozenset({
    "found", "built", "caught", "brought", "held", "kept", "made", "took",
    "gave", "wore", "drew", "hid", "dug", "fed", "wrote", "chose", "broke",
    "shook", "drove", "flew", "grew", "swept", "stole", "froze", "wove",
    "flung", "swung", "rode", "tore", "struck", "drank", "sank", "rang",
    "sang", "ate", "lit", "hung", "spun", "lost", "led", "rebuilt", "remade",
    "ran", "swam", "fell", "rose", "stood", "sat", "slept", "shone", "woke",
    "awoke", "crept", "slid", "leapt", "sprang", "shrank", "clung", "knelt",
    "fled", "came", "went",
    "chased", "followed", "carried", "lifted", "dropped", "pushed", "pulled",
    "rolled", "tossed", "flipped", "kicked", "climbed", "crossed", "jumped",
    "walked", "hopped", "skipped", "danced", "marched", "strolled", "sprinted",
    "dashed", "darted", "rushed", "hurried", "galloped", "trotted", "pranced",
    "bounded", "scampered", "scurried", "waddled", "tiptoed", "crawled",
    "slithered", "glided", "soared", "swooped", "dived", "plunged", "floated",
    "drifted", "bobbed", "swayed", "wobbled", "tumbled", "skidded", "stumbled",
    "tripped", "stomped", "cycled", "skated", "skied", "rowed", "paddled",
    "sailed", "steered", "piloted", "guided", "rescued", "guarded", "protected",
    "watched", "spotted", "spied", "peered", "peeked", "gazed", "stared",
    "glanced", "blinked", "winked", "nodded", "bowed", "waved", "clapped",
    "smiled", "grinned", "laughed", "giggled", "chuckled", "yawned", "sighed",
    "cheered", "whistled", "hummed", "chirped", "purred", "barked", "howled",
    "meowed", "quacked", "squawked", "croaked", "hooted", "oinked", "buzzed",
    "clicked", "ticked", "chimed", "jingled", "rattled", "rumbled", "roared",
    "boomed", "thundered", "crackled", "popped", "fizzed", "sizzled", "bubbled",
    "foamed", "splashed", "dripped", "trickled", "flowed", "streamed", "gushed",
    "poured", "spilled", "sprayed", "sprinkled", "watered", "soaked", "drenched",
    "flooded", "rinsed", "washed", "scrubbed", "mopped", "wiped", "cleaned",
    "dusted", "polished", "brushed", "combed", "tidied", "swept", "raked",
    "mowed", "planted", "picked", "plucked", "gathered", "collected", "harvested",
    "baked", "cooked", "roasted", "grilled", "fried", "toasted", "boiled",
    "steamed", "simmered", "stewed", "brewed", "melted", "thawed", "warmed",
    "heated", "cooled", "chilled", "iced", "glazed", "frosted", "buttered",
    "salted", "spiced", "peeled", "sliced", "chopped", "diced", "grated",
    "mashed", "kneaded", "stirred", "whisked", "mixed", "blended", "scooped",
    "nibbled", "munched", "chewed", "sipped", "tasted", "dipped", "dunked",
    "painted", "sketched", "carved", "sculpted", "crafted", "forged", "shaped",
    "molded", "knitted", "sewed", "stitched", "braided", "folded", "wrapped",
    "unwrapped", "unfolded", "packed", "unpacked", "stacked", "piled", "heaped",
    "bundled", "sorted", "arranged", "framed", "covered", "uncovered", "draped",
    "shaded", "mirrored", "reflected", "lit", "illuminated", "brightened",
    "dimmed", "darkened", "glowed", "gleamed", "sparkled", "shimmered",
    "twinkled", "flickered", "glittered", "glistened", "flashed", "flared",
    "blazed", "beamed", "faded", "vanished", "appeared", "emerged", "arrived",
    "bloomed", "blossomed", "sprouted", "ripened", "wilted", "rustled",
    "fluttered", "flapped", "wriggled", "wiggled", "squirmed", "twisted",
    "twirled", "whirled", "swirled", "spiraled", "bounced", "hopped", "juggled",
    "balanced", "cradled", "tucked", "nestled", "snuggled", "perched", "basked",
    "napped", "dozed", "snoozed", "rested", "lounged", "hugged", "cuddled",
    "tickled", "patted", "tapped", "knocked", "bumped", "nudged", "tugged",
    "yanked", "dragged", "hauled", "lugged", "hoisted", "heaved", "shoved",
    "opened", "closed", "locked", "unlocked", "sealed", "unsealed", "tied",
    "untied", "knotted", "zipped", "unzipped", "buttoned", "glued", "taped",
    "pinned", "clipped", "fixed", "repaired", "mended", "patched", "restored",
    "tuned", "strummed", "played", "measured", "weighed", "mapped", "charted",
    "traced", "stamped", "sealed", "bottled", "mailed", "delivered", "fetched",
    "handed", "showed", "offered", "shared", "stashed", "stored", "buried",
    "unearthed", "discovered", "explored", "tracked", "trailed", "trapped",
    "captured", "cornered", "rescued", "freed", "released", "dodged", "hurdled",
    "vaulted", "scaled", "leaped", "pounced", "squished", "squeezed", "pressed",
    "ironed", "flattened", "smoothed", "sanded", "trimmed", "pruned", "snipped",
    "cracked", "snapped", "split", "ripped", "crumpled", "crumbled", "dented",
    "tipped", "toppled", "tilted", "rocked", "rattled", "rang", "echoed",
    "muffled", "dazzled", "outlined", "bordered", "surrounded", "enclosed",
    "blocked", "shielded", "sheltered", "blanketed", "anchored", "moored",
    "docked", "parked", "landed", "sailed", "cruised", "coasted", "zoomed",
    "whizzed", "whooshed", "streaked", "scattered", "dumped", "emptied",
    "filled", "drained", "filtered", "strained", "planted", "uprooted",
    "trimmed", "decorated", "crowned", "capped", "wrapped", "coiled", "looped",
    "stretched", "widened", "narrowed", "raised", "lowered", "wagged", "sniffed",
    "tamed", "herded", "placed", "set", "planted", "waded", "roamed", "wandered",
    "rambled", "trekked", "hiked", "migrated", "flocked", "swarmed", "huddled",
    "clustered", "frolicked", "romped", "dawdled", "lingered", "paused",
    "rebounded", "ascended", "descended", "departed", "escaped", "surfaced",
    "hovered", "waved", "rippled", "swelled", "crinkled", "creaked", "squeaked",
    "clicked", "clattered", "tinkled", "tolled", "boomed", "hummed", "whirred",
    "puffed", "steamed", "smoked_bad", "melted", "froze", "thawed", "dried",
    "hardened", "softened", "thickened", "thinned", "ripened", "curled",
    "unfurled", "unrolled", "unhooked", "uncapped", "uncorked", "unloaded",
    "untangled", "snagged", "tangled", "grazed", "brushed", "swept",
    "waited", "crouched", "plopped", "peeped", "crowed", "towered",
    "gusted", "breezed", "teetered", "wafted", "surged", "basked",
    "gleamed", "frolicked", "romped", "cushioned", "sheltered",
    "contained", "supported", "connected", "linked", "bordered",
    "tinted", "shadowed", "stained", "revealed", "blended", "merged",
}) - {"set", "smoked_bad"}


def load_lancaster() -> dict[str, dict]:
    """Load Lancaster Sensorimotor Norms (Lynott et al., 2020) for 39,707 words."""
    out: dict[str, dict] = {}
    with LANCASTER_CSV.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            w = (row.get("Word") or "").strip().lower()
            if not w or " " in w:
                continue
            def fl(k: str) -> float:
                try:
                    return float(row[k])
                except (KeyError, ValueError, TypeError):
                    return 0.0
            vis = fl("Visual.mean")
            hap = fl("Haptic.mean")
            aud = fl("Auditory.mean")
            gust = fl("Gustatory.mean")
            olf = fl("Olfactory.mean")
            hand = fl("Hand_arm.mean")
            foot = fl("Foot_leg.mean")
            mouth = fl("Mouth.mean")
            torso = fl("Torso.mean")
            head = fl("Head.mean")
            max_p = fl("Max_strength.perceptual")
            max_a = fl("Max_strength.action")
            body_a = max(hand, foot, mouth, torso)
            out[w] = {
                "vis": vis,
                "hap": hap,
                "aud": aud,
                "gust": gust,
                "olf": olf,
                "hand": hand,
                "foot": foot,
                "mouth": mouth,
                "torso": torso,
                "head": head,
                "max_p": max_p,
                "max_a": max_a,
                "body_a": body_a,
                "vis_act": 0.55 * max_p + 0.45 * body_a,
                "dom_p": (row.get("Dominant.perceptual") or "").strip(),
                "dom_a": (row.get("Dominant.action") or "").strip(),
            }
    return out


def parse_wordnet_verbs() -> tuple[dict[str, dict], dict[str, list[str]]]:
    """Parse Princeton WordNet `data.verb`, `index.verb`, `verb.exc`, `lexnames`."""
    with zipfile.ZipFile(WN_ZIP) as zf:
        lex_lines = zf.read("wordnet/lexnames").decode("utf-8").splitlines()
        data_lines = zf.read("wordnet/data.verb").decode("utf-8").splitlines()
        index_lines = zf.read("wordnet/index.verb").decode("utf-8").splitlines()
        exc_lines = zf.read("wordnet/verb.exc").decode("utf-8").splitlines()

    lex_id_to_name: dict[str, str] = {}
    for line in lex_lines:
        parts = line.split()
        if len(parts) >= 2:
            lex_id_to_name[parts[0].zfill(2)] = parts[1]

    # Parse synset offsets -> lexname, words, exact frame IDs
    synsets: dict[str, dict] = {}
    for line in data_lines:
        if not line or line.startswith(" "):
            continue
        meta, _, gloss = line.partition("|")
        parts = meta.split()
        offset = parts[0]
        lex_num = parts[1].zfill(2)
        lexname = lex_id_to_name.get(lex_num, "verb.unknown")
        w_cnt = int(parts[3], 16)
        idx = 4
        words: list[str] = []
        for _ in range(w_cnt):
            words.append(parts[idx].lower())
            idx += 2
        p_cnt = int(parts[idx])
        idx += 1 + 4 * p_cnt
        frames_all: set[int] = set()
        frames_by_w: dict[int, set[int]] = {}
        if idx < len(parts):
            f_cnt = int(parts[idx])
            idx += 1
            for _ in range(f_cnt):
                # format: '+' f_num w_num
                if idx + 2 < len(parts) and parts[idx] == "+":
                    f_num = int(parts[idx + 1])
                    w_num = int(parts[idx + 2], 16)
                    if w_num == 0:
                        frames_all.add(f_num)
                    else:
                        frames_by_w.setdefault(w_num, set()).add(f_num)
                    idx += 3
                else:
                    idx += 1
        synsets[offset] = {
            "lex": lexname,
            "words": words,
            "frames_all": frames_all,
            "frames_by_w": frames_by_w,
            "gloss": gloss.strip(),
        }

    # Parse index.verb (senses are ordered by SemCor frequency!)
    lemma_data: dict[str, dict] = {}
    for line in index_lines:
        if not line or line.startswith(" "):
            continue
        parts = line.split()
        lemma = parts[0].lower()
        if "_" in lemma or "-" in lemma or not lemma.isalpha():
            continue
        synset_cnt = int(parts[2])
        p_cnt = int(parts[3])
        tagsense_cnt = int(parts[4 + p_cnt + 1])
        off_start = 4 + p_cnt + 2
        offs = parts[off_start : off_start + synset_cnt]

        top_k = max(3, min(len(offs), tagsense_cnt + 1))
        lexes: list[str] = []
        top_concrete_frames: set[int] = set()
        all_frames: set[int] = set()
        concrete_top_count = 0
        primary_gloss = ""

        for rank_i, off in enumerate(offs):
            s = synsets.get(off)
            if not s:
                continue
            if rank_i == 0:
                primary_gloss = s["gloss"][:120]
            try:
                w_idx = s["words"].index(lemma) + 1
            except ValueError:
                w_idx = 0
            fset = set(s["frames_all"]) | s["frames_by_w"].get(w_idx, set())
            all_frames |= fset
            if rank_i < top_k:
                lexes.append(s["lex"])
                if s["lex"] in CONCRETE_LEXNAMES:
                    concrete_top_count += 1
                    top_concrete_frames |= fset

        lemma_data[lemma] = {
            "lemma": lemma,
            "primary_lex": lexes[0] if lexes else "verb.unknown",
            "top_lexes": lexes,
            "concrete_top_count": concrete_top_count,
            "concrete_top_ratio": concrete_top_count / max(1, len(lexes)),
            "tagsense_cnt": tagsense_cnt,
            "synset_cnt": synset_cnt,
            "top_concrete_frames": top_concrete_frames,
            "all_frames": all_frames,
            "has_trans": bool(top_concrete_frames & WN_TRANS_FRAMES),
            "has_phys": bool(top_concrete_frames & WN_PHYS_SUBJ_FRAMES),
            "has_intr": bool(top_concrete_frames & WN_INTR_FRAMES),
            "gloss": primary_gloss,
        }

    # Parse verb.exc (inflected -> list of candidate lemmas)
    exc_map: dict[str, list[str]] = {}
    for line in exc_lines:
        parts = line.split()
        if len(parts) >= 2:
            exc_map.setdefault(parts[0].lower(), []).extend(p.lower() for p in parts[1:])

    return lemma_data, exc_map


def lemmatize_ed_to_wordnet(
    word: str,
    uk_dom_lemma: str,
    wn_verbs: dict[str, dict],
    exc_map: dict[str, list[str]],
) -> str | None:
    """Resolve an -ed past-tense verb to its exact WordNet verb lemma."""
    if uk_dom_lemma and uk_dom_lemma in wn_verbs and uk_dom_lemma != word:
        # Sanity check morphological kinship (same first 2 chars)
        if uk_dom_lemma[:2] == word[:2]:
            return uk_dom_lemma
    for lem in exc_map.get(word, []):
        if lem in wn_verbs:
            return lem
    if not word.endswith("ed") or len(word) < 4:
        return None
    cands: list[str] = []
    if word.endswith("ied") and len(word) >= 5:
        cands.append(word[:-3] + "y")
    stem = word[:-2]
    # Try silent-e and bare stem (prefer higher SemCor/synset count when both exist, e.g. taped -> tape vs tap)
    if len(stem) >= 3 and stem[-1] == stem[-2] and stem[-1] not in "aeiou":
        cands.append(stem[:-1])
    cands.append(stem + "e")
    cands.append(stem)
    # Check -cked -> -c (e.g. panicked -> panic, picnicked -> picnic)
    if word.endswith("cked"):
        cands.append(word[:-3])
    valid = [c for c in cands if c in wn_verbs]
    if not valid:
        return None
    if len(valid) == 1:
        return valid[0]
    # Disambiguate e.g. taped (tape vs tap? tapped has double p! So single consonant before -ed usually has silent -e: hoped->hope, striped->stripe, lined->line, tiled->tile, baked->bake, chased->chase)
    # If stem ends in single consonant preceded by single vowel (CVC + ed, e.g. baked, chased, hoped, taped, lined), prefer stem+"e"!
    if len(stem) >= 2 and stem[-1] not in "aeiouwyx" and stem[-2] in "aeiou":
        if (stem + "e") in valid:
            return stem + "e"
    # Otherwise pick the lemma with more SemCor tags / synsets
    valid.sort(key=lambda l: (wn_verbs[l]["tagsense_cnt"], wn_verbs[l]["synset_cnt"]), reverse=True)
    return valid[0]


@torch.no_grad()
def run_gpt2_4axis_verb_probes(words: list[str]) -> dict[str, dict[str, float]]:
    """Run fast, exact, batched 4-Axis GPT-2 diagnostic probes on all candidate verbs.

    Caches output to `data/cache/norms/gpt2_verb_probes_v2_<hash>.npz` (~12-18s on CPU first time).
    """
    sig = hashlib.sha256(("\n".join(words)).encode("utf-8")).hexdigest()[:12]
    cache_path = NORMS_DIR / f"gpt2_verb_probes_v3_{sig}.npz"
    if cache_path.exists():
        print(f"Loading cached GPT-2 4-axis verb probes from {cache_path.name}...")
        data = np.load(cache_path)
        keys = [k for k in data.files]
        out: dict[str, dict[str, float]] = {}
        for i, w in enumerate(words):
            out[w] = {k: float(data[k][i]) for k in keys}
        return out

    print(f"Running offline GPT-2 4-Axis verb prober on {len(words)} candidates...")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained("gpt2", local_files_only=True)
    model.eval()

    def single_tok_ids(strs: list[str]) -> list[int]:
        ids = []
        for s in strs:
            t = tok.encode(s, add_special_tokens=False)
            if len(t) == 1:
                ids.append(t[0])
        return ids

    # Exact single-token continuation vocab sets
    DET_OBJ_IDS = single_tok_ids([" a", " the", " an", " its", " his", " her", " some"])
    END_IDS = single_tok_ids([".", ",", " away", " down", " up", " out", " back", " around", " softly", " quickly", " loudly", " brightly", " gently", " slowly"])
    PREP_IDS = single_tok_ids([" at", " to", " into", " on", " onto", " over", " through", " across", " from", " with", " in", " by", " toward", " under", " beside", " behind", " near"])
    CLAUSE_IDS = single_tok_ids([" that", " whether", " if", " to"])

    FOOD_OBJ_IDS = single_tok_ids([" apple", " pie", " soup", " bread", " cake", " cheese", " fish", " peach", " pear", " honey", " berry", " cookie", " muffin", " butter", " water", " milk", " tea", " juice", " coffee"])
    INANIM_OBJ_IDS = single_tok_ids([" basket", " lantern", " cabin", " blanket", " book", " bridge", " boat", " box", " door", " hat", " rope", " stone", " cup", " bell", " lamp", " table", " bucket", " jar", " coat", " scarf", " garden", " fence", " window", " floor", " roof", " pillow", " room"])
    ANIM_OBJ_IDS = single_tok_ids([" rabbit", " owl", " frog", " mouse", " duck", " deer", " cat", " dog", " bird", " bear", " squirrel", " wolf", " fox", " puppy", " turtle", " horse"])
    ABS_OBJ_IDS = single_tok_ids([" idea", " plan", " truth", " problem", " rule", " deal", " offer", " price", " game", " fact", " issue", " policy", " claim", " theory", " law", " question", " answer", " message", " story"])
    PARTICIPLE_NOUN_IDS = single_tok_ids([" box", " basket", " table", " bridge", " pie", " hat", " cabin", " blanket", " boat", " wall", " wood", " cloth", " bird", " stone", " door", " cup", " bowl", " coat", " roof", " floor", " leaf", " rock", " pot", " bag", " bread"])

    def logsumexp_cols(lp: torch.Tensor, ids: list[int]) -> np.ndarray:
        return torch.logsumexp(lp[:, ids], dim=-1).numpy()

    def topk_mean_cols(lp: torch.Tensor, ids: list[int], k: int = 4) -> np.ndarray:
        sub = lp[:, ids]
        vals, _ = torch.topk(sub, k=min(k, sub.shape[1]), dim=-1)
        return vals.mean(dim=-1).numpy()

    # ------------------------------------------------------------------
    # PASS 1: Exact Prefix-Cached log P(" " + v | subject_prefix)
    #         across Animate, Force/Vehicle, Inanimate-Obj, and Det ("The")!
    # ------------------------------------------------------------------
    def score_prefix_to_words(prefixes: list[str], word_list: list[str]) -> np.ndarray:
        """Exact sum log P(token_i | prefix) for every prefix x word (multi-token safe!)."""
        w_toks = [tok.encode(" " + w, add_special_tokens=False) for w in word_list]
        max_len = max(len(t) for t in w_toks)
        by_len: dict[int, list[int]] = {}
        for idx, t in enumerate(w_toks):
            by_len.setdefault(len(t), []).append(idx)

        res = np.zeros((len(prefixes), len(word_list)), dtype=np.float32)
        for pi, pref in enumerate(prefixes):
            p_ids = tok.encode(pref, add_special_tokens=False)
            p_t = torch.tensor([p_ids], dtype=torch.long)
            out0 = model(input_ids=p_t, use_cache=True)
            lp0 = torch.log_softmax(out0.logits[0, -1, :], dim=-1)
            # 1-token words: instant lookup!
            if 1 in by_len:
                idxs = by_len[1]
                t0s = [w_toks[i][0] for i in idxs]
                res[pi, idxs] = lp0[t0s].numpy()
            # Multi-token words: batch with prefix
            for L, idxs in by_len.items():
                if L == 1:
                    continue
                bs = 128
                for s in range(0, len(idxs), bs):
                    chunk = idxs[s : s + bs]
                    seqs = [p_ids + w_toks[i] for i in chunk]
                    inp = torch.tensor(seqs, dtype=torch.long)
                    logits = model(input_ids=inp).logits
                    lps = torch.log_softmax(logits[:, len(p_ids) - 1 : len(p_ids) - 1 + L, :], dim=-1)
                    tgt = torch.tensor([w_toks[i] for i in chunk], dtype=torch.long).unsqueeze(-1)
                    tok_lp = lps.gather(-1, tgt).squeeze(-1).sum(dim=-1).numpy()
                    res[pi, chunk] = tok_lp
        return res

    anim_prefixes = ["The fox", "The bear", "The owl", "The otter", "The cat"]
    force_prefixes = ["The river", "The storm", "The wave", "The train", "The wind", "The moonlight"]
    inanim_prefixes = ["The blanket", "The lantern", "The curtain", "The bridge", "The mirror", "The fence", "The frost", "The shadow", "The roof", "The canopy"]
    intr_inanim_prefixes = ["The candle", "The lantern", "The stream", "The cloud", "The leaf", "The bell"]
    plant_prefixes = ["The flower", "The rose", "The peach", "The garden"]
    det_prefixes = ["The", "A"]

    all_prefs = anim_prefixes + force_prefixes + inanim_prefixes + intr_inanim_prefixes + plant_prefixes + det_prefixes
    p_scores = score_prefix_to_words(all_prefs, words)

    off = 0
    anim_v_lp = p_scores[off : off + len(anim_prefixes)].mean(axis=0); off += len(anim_prefixes)
    force_v_lp = p_scores[off : off + len(force_prefixes)].mean(axis=0); off += len(force_prefixes)
    # Top-3 inanimate subject match so optical/thermal/spatial physical verbs aren't diluted by mismatched nouns!
    inanim_block = p_scores[off : off + len(inanim_prefixes)]; off += len(inanim_prefixes)
    inanim_v_lp = np.sort(inanim_block, axis=0)[-3:].mean(axis=0)
    intr_inanim_block = p_scores[off : off + len(intr_inanim_prefixes)]; off += len(intr_inanim_prefixes)
    intr_inanim_v_lp = np.sort(intr_inanim_block, axis=0)[-2:].mean(axis=0)
    plant_v_lp = p_scores[off : off + len(plant_prefixes)].mean(axis=0); off += len(plant_prefixes)
    det_v_lp = p_scores[off : off + len(det_prefixes)].mean(axis=0); off += len(det_prefixes)

    # ------------------------------------------------------------------
    # Helper: batch forward pass returning final-token log_softmax for list of strings
    # ------------------------------------------------------------------
    def last_tok_logprobs(texts: list[str], batch_size: int = 96) -> torch.Tensor:
        out_chunks = []
        # Group by exact token length to avoid padding waste & guarantee exact unpadded positions!
        encoded = [tok.encode(t, add_special_tokens=False) for t in texts]
        by_len: dict[int, list[int]] = {}
        for i, seq in enumerate(encoded):
            by_len.setdefault(len(seq), []).append(i)
        vocab_sz = model.config.vocab_size
        full = torch.empty((len(texts), vocab_sz), dtype=torch.float32)
        for L, idxs in by_len.items():
            for s in range(0, len(idxs), batch_size):
                chunk = idxs[s : s + batch_size]
                inp = torch.tensor([encoded[i] for i in chunk], dtype=torch.long)
                logits = model(input_ids=inp).logits[:, -1, :]
                lps = torch.log_softmax(logits, dim=-1)
                for j, orig_i in enumerate(chunk):
                    full[orig_i] = lps[j]
        return full

    # ------------------------------------------------------------------
    # PASS 2: Continuation structure after "The fox {v}" & "The bear {v}"
    #         (Direct NP Object vs Intransitive End vs Oblique Prep vs Clause)
    # ------------------------------------------------------------------
    lp_fox_v = last_tok_logprobs([f"The fox {w}" for w in words])
    lp_bear_v = last_tok_logprobs([f"The bear {w}" for w in words])
    p_det_obj = 0.5 * (logsumexp_cols(lp_fox_v, DET_OBJ_IDS) + logsumexp_cols(lp_bear_v, DET_OBJ_IDS))
    p_end = 0.5 * (logsumexp_cols(lp_fox_v, END_IDS) + logsumexp_cols(lp_bear_v, END_IDS))
    p_prep = 0.5 * (logsumexp_cols(lp_fox_v, PREP_IDS) + logsumexp_cols(lp_bear_v, PREP_IDS))
    p_clause = 0.5 * (logsumexp_cols(lp_fox_v, CLAUSE_IDS) + logsumexp_cols(lp_bear_v, CLAUSE_IDS))
    del lp_fox_v, lp_bear_v

    # Also check inanimate sentence-end for weather/light/sound intransitives ("The lantern {v}.")
    lp_lamp_v = last_tok_logprobs([f"The lantern {w}" for w in words])
    p_inanim_end = logsumexp_cols(lp_lamp_v, END_IDS)
    p_inanim_det_obj = logsumexp_cols(lp_lamp_v, DET_OBJ_IDS)
    del lp_lamp_v

    # ------------------------------------------------------------------
    # PASS 3: Neutral Object-Class Affinity after "She {v} the" (prevents fox-predation bias on ate/tasted/drank!)
    # ------------------------------------------------------------------
    lp_she_v_the = last_tok_logprobs([f"She {w} the" for w in words])
    food_obj_lp = topk_mean_cols(lp_she_v_the, FOOD_OBJ_IDS, k=4)
    inanim_obj_lp = topk_mean_cols(lp_she_v_the, INANIM_OBJ_IDS, k=5)
    anim_obj_lp = topk_mean_cols(lp_she_v_the, ANIM_OBJ_IDS, k=4)
    abs_obj_lp = topk_mean_cols(lp_she_v_the, ABS_OBJ_IDS, k=4)
    del lp_she_v_the

    # ------------------------------------------------------------------
    # PASS 4: Participial Adjective Check ("The {v}" -> concrete noun)
    #         + Diverse Inanimate Physical SVO Check (blanket / lantern / mirror / frost)
    # ------------------------------------------------------------------
    lp_the_v = last_tok_logprobs([f"The {w}" for w in words])
    participle_noun_lp = logsumexp_cols(lp_the_v, PARTICIPLE_NOUN_IDS)
    del lp_the_v

    phys_obj_stack = []
    for subj in ["The blanket", "The lantern", "The mirror", "The frost"]:
        lp_s = last_tok_logprobs([f"{subj} {w} the" for w in words])
        phys_obj_stack.append(topk_mean_cols(lp_s, INANIM_OBJ_IDS, k=5))
        del lp_s
    phys_obj_lp = np.max(np.stack(phys_obj_stack, axis=0), axis=0)

    # Derived diagnostic metrics
    best_conc_obj_lp = np.maximum(np.maximum(food_obj_lp, inanim_obj_lp), anim_obj_lp)
    # Full active SVO score (Animate subj -> verb -> det -> best concrete obj)
    active_svo_lp = anim_v_lp + p_det_obj + best_conc_obj_lp
    # Full inanimate physical SVO score (Inanim subj -> verb -> det -> concrete inanim obj)
    phys_svo_lp = inanim_v_lp + p_inanim_det_obj + phys_obj_lp
    # Participial adjective score (Det -> adj-like v -> concrete noun)
    participle_total_lp = det_v_lp + participle_noun_lp
    # Active-verb vs participial-adjective delta (higher = cleaner active finite verb!)
    # Note: active_svo sums 3 steps while participle sums 2 steps; compare (anim_v_lp + p_det_obj) vs (det_v_lp + participle_noun_lp)
    # so both are 2-step log-probs on identical scale!
    active_vs_adj = (np.maximum(anim_v_lp, inanim_v_lp) + np.maximum(p_det_obj, p_end)) - (det_v_lp + participle_noun_lp)
    trans_vs_intr = p_det_obj - p_end
    trans_vs_prep = p_det_obj - p_prep
    trans_vs_clause = p_det_obj - p_clause
    conc_vs_abs_obj = best_conc_obj_lp - abs_obj_lp
    anim_vs_force = anim_v_lp - force_v_lp
    anim_vs_inanim_intr = (anim_v_lp + p_end) - (intr_inanim_v_lp + p_inanim_end)
    plant_vs_anim_intr = plant_v_lp - anim_v_lp

    arrays = {
        "anim_v_lp": anim_v_lp,
        "force_v_lp": force_v_lp,
        "inanim_v_lp": inanim_v_lp,
        "intr_inanim_v_lp": intr_inanim_v_lp,
        "plant_v_lp": plant_v_lp,
        "det_v_lp": det_v_lp,
        "p_det_obj": p_det_obj,
        "p_end": p_end,
        "p_prep": p_prep,
        "p_clause": p_clause,
        "p_inanim_end": p_inanim_end,
        "p_inanim_det_obj": p_inanim_det_obj,
        "food_obj_lp": food_obj_lp,
        "inanim_obj_lp": inanim_obj_lp,
        "anim_obj_lp": anim_obj_lp,
        "abs_obj_lp": abs_obj_lp,
        "participle_noun_lp": participle_noun_lp,
        "phys_obj_lp": phys_obj_lp,
        "active_svo_lp": active_svo_lp,
        "phys_svo_lp": phys_svo_lp,
        "active_vs_adj": active_vs_adj,
        "trans_vs_intr": trans_vs_intr,
        "trans_vs_prep": trans_vs_prep,
        "trans_vs_clause": trans_vs_clause,
        "conc_vs_abs_obj": conc_vs_abs_obj,
        "anim_vs_force": anim_vs_force,
        "anim_vs_inanim_intr": anim_vs_inanim_intr,
        "plant_vs_anim_intr": plant_vs_anim_intr,
    }
    np.savez_compressed(cache_path, **arrays)
    print(f"  GPT-2 4-Axis probes finished in {time.time() - t0:.1f}s -> cached at {cache_path.name}")

    out = {}
    for i, w in enumerate(words):
        out[w] = {k: float(v[i]) for k, v in arrays.items()}
    return out


def build_verbs_dataset() -> tuple[list[dict], dict[str, int]]:
    wn_verbs, exc_map = parse_wordnet_verbs()
    subtlex_uk = build_or_load_subtlex_uk()
    kuperman = load_kuperman_aoa()
    prevalence = load_brysbaert_prevalence_2019()
    brys = load_brysbaert(RAW_DIR / "brysbaert_concreteness.tsv")
    lancaster = load_lancaster()
    cmu = load_cmudict(RAW_DIR / "cmudict.dict")

    # Locked slots that verbs MUST NOT steal from:
    #   - prep.txt (26), adj.txt (600), and our 345 verified 10yo animals in noun.txt[0..344]!
    preps = (GEN_DIR / "prep.txt").read_text(encoding="utf-8").splitlines()
    adjs = (GEN_DIR / "adj.txt").read_text(encoding="utf-8").splitlines()
    nouns = (GEN_DIR / "noun.txt").read_text(encoding="utf-8").splitlines()
    v031_verbs = (GEN_DIR / "verb.txt").read_text(encoding="utf-8").splitlines()
    v031_intr = (GEN_DIR / "verb_intr.txt").read_text(encoding="utf-8").splitlines()
    v031_v_idx = {w: i for i, w in enumerate(v031_verbs)}
    v031_vi_idx = {w: i for i, w in enumerate(v031_intr)}

    locked_words = set(preps) | set(adjs) | set(nouns[:345])
    locked_prons: dict[str, str] = {}
    for slot_label, lst in [("prep", preps), ("adj", adjs), ("anim", nouns[:345])]:
        for w in lst:
            pr = cmu.get(w)
            if pr:
                for k in uk_rp_keys(pr):
                    locked_prons.setdefault(k, f"{slot_label}:{w}")

    # ------------------------------------------------------------------
    # Step 1: Assemble exhaustive candidate universe of real past-tense English verbs
    # ------------------------------------------------------------------
    cand_to_lemma: dict[str, str] = {}

    # 1a. All curated clean irregular past-tense verbs
    for w, lem in IRREGULAR_PAST_TO_LEMMA.items():
        if lem in wn_verbs:
            cand_to_lemma[w] = lem

    # 1b. Every attested -ed word in SUBTLEX-UK (uk_freq >= 10 OR kids_freq >= 1) mapping to WordNet data.verb
    for w, st in subtlex_uk.items():
        if not w.endswith("ed") or not ASCII_VERB_RE.match(w):
            continue
        kids_f = st["cbbc_freq"] + st["cbeebies_freq"]
        if st["uk_freq"] < 10 and kids_f < 1:
            continue
        lem = lemmatize_ed_to_wordnet(w, st["uk_dom_lemma"], wn_verbs, exc_map)
        if lem is not None:
            cand_to_lemma[w] = lem

    # 1c. Also include all existing v0.3.1 verb.txt & verb_intr.txt so audit tracks every existing word
    for w in v031_verbs + v031_intr:
        if w in cand_to_lemma:
            continue
        if w in IRREGULAR_PAST_TO_LEMMA and IRREGULAR_PAST_TO_LEMMA[w] in wn_verbs:
            cand_to_lemma[w] = IRREGULAR_PAST_TO_LEMMA[w]
        else:
            st = subtlex_uk.get(w, {})
            lem = lemmatize_ed_to_wordnet(w, st.get("uk_dom_lemma", ""), wn_verbs, exc_map)
            if lem is not None:
                cand_to_lemma[w] = lem

    print(f"Raw attested past-tense WordNet verb candidates: {len(cand_to_lemma)}")

    # ------------------------------------------------------------------
    # Step 2: Pre-filter by orthography, safety, locked-slot collisions & basic psycholinguistic viability
    #         (keeps GPT-2 probe pool focused on real ~1,600-2,200 candidates)
    # ------------------------------------------------------------------
    rejected: dict[str, int] = {}
    def rej(r: str) -> None:
        rejected[r] = rejected.get(r, 0) + 1

    pre_cands: list[tuple[str, str, dict]] = []
    for w, lem in sorted(cand_to_lemma.items()):
        in_v031 = (w in v031_v_idx) or (w in v031_vi_idx)
        if w in NON_PAST_ED_WORDS or w in VERB_SAFETY_AND_MOOD_BANS:
            rej("non_past_or_banned_mood_verb")
            continue
        if not ASCII_VERB_RE.match(w) or not is_valid_orthography(w):
            rej("orthography")
            continue
        if is_uk_us_divergent(w):
            rej("uk_us_divergent")
            continue
        # Reject fake regular -ed forms of irregular verbs (`catched`, `cutted`, `runned`),
        # while allowing genuine irregulars ending in -ed (`fed`, `fled`, `sped`, `led`)!
        if w not in IRREGULAR_PAST_TO_LEMMA and w.endswith("ed") and lem in IRREGULAR_ONLY_LEMMAS:
            rej("fake_regular_of_irregular")
            continue
        # Surface verb must be strictly safe; only check lemma for explicit violence/sexual stems (not role nouns like `cook`!)
        if not is_safe(w) or (lem in BANNED_WEAPONS_AND_VIOLENCE) or (lem in (BANNED_SEXUAL_PROFANITY_INNUENDO - {"ride"})):
            rej("safety_banned")
            continue
        if w in locked_words:
            rej("collides_locked_slot")
            continue
        # Check phonetic collision against locked slots (preps, adjs, 345 animals)
        pr = cmu.get(w)
        if pr:
            coll = next((locked_prons[k] for k in uk_rp_keys(pr) if k in locked_prons), None)
            if coll is not None:
                rej(f"homophone_{coll.split(':')[0]}")
                continue

        wn = wn_verbs[lem]
        # Require at least one concrete visual/physical supersense among top senses (unless iconic override)
        if wn["concrete_top_count"] == 0 and w not in ICONIC_CONCRETE_VERBS:
            rej("abstract_wn_lexname")
            continue

        # Gather multi-dataset norms (surface + lemma fusion!)
        uk_s = subtlex_uk.get(w, {})
        uk_l = subtlex_uk.get(lem, {})
        kup_s = kuperman.get(w, {})
        kup_l = kuperman.get(lem, {})
        prev_s = prevalence.get(w, {})
        prev_l = prevalence.get(lem, {})
        br_s = brys.get(w)
        br_l = brys.get(lem)
        lan_s = lancaster.get(w)
        lan_l = lancaster.get(lem)

        cbbc_f = uk_s.get("cbbc_freq", 0)
        cb_f = uk_s.get("cbeebies_freq", 0)
        kids_freq = cbbc_f + cb_f
        kids_cd = uk_s.get("cbbc_cd", 0) + uk_s.get("cbeebies_cd", 0)
        cbbc_zipf = uk_s.get("cbbc_zipf", 0.0)
        cb_zipf = uk_s.get("cbeebies_zipf", 0.0)
        kids_zipf = max(cbbc_zipf, cb_zipf)
        uk_zipf = uk_s.get("uk_zipf", 0.0)
        uk_dom_pos = uk_s.get("uk_dom_pos", "")

        lem_kids_cd = uk_l.get("cbbc_cd", 0) + uk_l.get("cbeebies_cd", 0)
        lem_kids_zipf = max(uk_l.get("cbbc_zipf", 0.0), uk_l.get("cbeebies_zipf", 0.0))

        # Principled Noun-Denominative Guard:
        # If the lemma is primarily a NOUN (e.g. shirt, sock, egg, cheese, kite, bus, cake, spoon, pan, flag, star),
        # NEVER let the obscure `-ed` verb inherit the noun's childhood AoA/Lancaster/kids_cd!
        # Require the surface past-verb itself to be genuinely attested on kids' TV (`kids_cd >= 15` or iconic)!
        lem_is_noun_dom = (
            (uk_l.get("uk_dom_pos") == "noun" or (br_l is not None and br_l["pos"] == "Noun"))
            and w not in ICONIC_CONCRETE_VERBS
        )
        if lem_is_noun_dom and (kids_cd < 15 or uk_dom_pos not in ("verb", "")):
            rej("rare_noun_denominative_verb")
            continue
        # Also require surface form to be a real attested English verb (in Brysbaert OR UK freq >= 60 OR iconic)
        if w not in brys and uk_s.get("uk_freq", 0) < 60 and w not in ICONIC_CONCRETE_VERBS and not in_v031:
            rej("rare_unattested_surface_verb")
            continue

        # AoA: when lemma is noun-dominant, prefer surface AoA; otherwise blend with verb lemma
        aoa_s = kup_s.get("aoa")
        aoa_l = kup_l.get("aoa")
        if lem_is_noun_dom:
            aoa = aoa_s if aoa_s is not None else (aoa_l + 2.0 if aoa_l is not None else None)
        elif aoa_s is not None and aoa_l is not None:
            aoa = min(aoa_s, aoa_l + 0.5)
        else:
            aoa = aoa_l if aoa_l is not None else aoa_s

        # Prevalence Pknown & US Zipf
        prev_pk_s = prev_s.get("prev_pk")
        prev_pk_l = prev_l.get("prev_pk")
        prev_pk = max(x for x in (prev_pk_s, prev_pk_l) if x is not None) if (prev_pk_s is not None or prev_pk_l is not None) else None
        us_zipf = max(prev_s.get("us_zipf", 0.0), prev_l.get("us_zipf", 0.0))

        # Brysbaert 2014 Concreteness
        br_eff = br_s if br_s is not None else br_l
        conc_m = br_eff["conc"] if br_eff else None
        conc_sd = br_eff["conc_sd"] if br_eff else None
        brys_pk = br_eff["pk"] if br_eff else None
        brys_pos = br_s["pos"] if br_s else (br_l["pos"] if br_l else "")

        # Lancaster Sensorimotor Norms:
        # When surface form exists, blend with lemma so noun-lemma homographs (e.g. 'bridge') don't inflate verb 'bridged'
        # while past forms absent from Lancaster ('chased', 'galloped', 'hugged') inherit exact verb-lemma ratings!
        if lan_s is not None and lan_l is not None:
            # Take conservative action strength so participial/stative -ed doesn't borrow noun action
            lanc_vis = 0.65 * lan_s["vis"] + 0.35 * lan_l["vis"]
            lanc_max_p = 0.65 * lan_s["max_p"] + 0.35 * lan_l["max_p"]
            lanc_body_a = 0.65 * lan_s["body_a"] + 0.35 * lan_l["body_a"]
            lanc_head = 0.65 * lan_s["head"] + 0.35 * lan_l["head"]
            lanc_vis_act = 0.55 * lanc_max_p + 0.45 * lanc_body_a
        elif lan_l is not None:
            lanc_vis = lan_l["vis"]
            lanc_max_p = lan_l["max_p"]
            lanc_body_a = lan_l["body_a"]
            lanc_head = lan_l["head"]
            lanc_vis_act = lan_l["vis_act"]
        elif lan_s is not None:
            lanc_vis = lan_s["vis"]
            lanc_max_p = lan_s["max_p"]
            lanc_body_a = lan_s["body_a"]
            lanc_head = lan_s["head"]
            lanc_vis_act = lan_s["vis_act"]
        else:
            lanc_vis = lanc_max_p = lanc_body_a = lanc_head = lanc_vis_act = 0.0

        strict_pk = prev_pk if prev_pk is not None else (brys_pk if brys_pk is not None else (kup_l.get("aoa_pk") or kup_s.get("aoa_pk") or 0.0))

        # 10-Year-Old Recognizability Gate (UK CBBC/CBeebies + US Kuperman AoA + Brysbaert Prevalence)
        path_a = (
            (aoa is not None and aoa <= 9.8 and strict_pk >= 0.88 and (kids_cd >= 2 or lem_kids_cd >= 10 or us_zipf >= 2.8))
            or (aoa is not None and aoa <= 10.6 and kids_cd >= 5 and strict_pk >= 0.85)
        )
        path_b = (
            (kids_cd >= 10 and strict_pk >= 0.84 and (aoa is None or aoa <= 11.4))
            or (kids_cd >= 4 and lem_kids_cd >= 20 and strict_pk >= 0.86 and (aoa is None or aoa <= 11.2))
            or (kids_cd >= 18 and strict_pk >= 0.78)
        )
        path_c = (
            strict_pk >= 0.94
            and lanc_vis_act >= 3.15
            and (aoa is None or aoa <= 11.0)
            and (kids_freq >= 2 or lem_kids_cd >= 8 or us_zipf >= 2.7 or uk_zipf >= 2.7)
        )

        # Keep existing v0.3.1 words into GPT-2 probing only if they pass a loose floor OR mark them for audit;
        # actually only pass real 10yo-viable or v0.3.1 words into GPT-2 so probe stays <15s!
        passes_10yo = path_a or path_b or path_c
        # Also allow a slightly wider Tier-2/3/4 tail (strict_pk >= 0.88, aoa <= 12.2, uk_zipf >= 2.2) so build_lexicon has 600 clean verbs!
        passes_tail = (
            strict_pk >= 0.88
            and (aoa is None or aoa <= 12.2)
            and (kids_cd >= 1 or lem_kids_cd >= 4 or uk_zipf >= 2.3 or us_zipf >= 2.5)
            and (lanc_max_p >= 2.4 or lanc_body_a >= 1.8 or (conc_m is not None and conc_m >= 3.0))
        )
        if not (passes_10yo or passes_tail or in_v031):
            rej("below_10yo_and_tail_threshold")
            continue

        # Minimum visual/sensorimotor concreteness gate (except in_v031 tracked for audit)
        sensorimotor_ok = (
            lanc_max_p >= 2.40
            or lanc_body_a >= 2.00
            or (conc_m is not None and conc_m >= 3.00)
            or w in ICONIC_CONCRETE_VERBS
        )
        if not sensorimotor_ok and not in_v031:
            rej("low_sensorimotor_imagery")
            continue

        # Reject strongly non-verb surface forms (nouns/names) unless iconic
        if uk_dom_pos in ("noun", "name", "adverb", "preposition", "conjunction") and w not in ICONIC_CONCRETE_VERBS:
            rej("non_verb_surface_pos")
            continue

        pre_cands.append((w, lem, {
            "word": w,
            "lemma": lem,
            "wn": wn,
            "in_v031": in_v031,
            "passes_10yo": passes_10yo,
            "paths": "".join(["A" if path_a else "", "B" if path_b else "", "C" if path_c else ""]),
            "aoa": aoa,
            "kids_freq": kids_freq,
            "kids_cd": kids_cd,
            "lem_kids_cd": lem_kids_cd,
            "cbbc_zipf": cbbc_zipf,
            "cbeebies_zipf": cb_zipf,
            "kids_zipf": kids_zipf,
            "lem_kids_zipf": lem_kids_zipf,
            "uk_zipf": uk_zipf,
            "uk_dom_pos": uk_dom_pos,
            "prev_pk": prev_pk,
            "strict_pk": strict_pk,
            "us_zipf": us_zipf,
            "conc_m": conc_m,
            "conc_sd": conc_sd,
            "brys_pos": brys_pos,
            "lanc_vis": lanc_vis,
            "lanc_max_p": lanc_max_p,
            "lanc_body_a": lanc_body_a,
            "lanc_head": lanc_head,
            "lanc_vis_act": lanc_vis_act,
            "in_cmu": w in cmu,
            "syl": syllable_count(w, cmu),
            "tricky": is_spelling_tricky(w),
            "v031_status": (
                f"v031_v_phys#{v031_v_idx[w]}" if (w in v031_v_idx and v031_v_idx[w] < 100)
                else f"v031_v_prime#{v031_v_idx[w]}" if (w in v031_v_idx and v031_v_idx[w] < 270)
                else f"v031_v_t2t4#{v031_v_idx[w]}" if w in v031_v_idx
                else f"v031_vi_prime#{v031_vi_idx[w]}" if (w in v031_vi_idx and v031_vi_idx[w] < 150)
                else f"v031_vi_tail#{v031_vi_idx[w]}" if w in v031_vi_idx
                else "new_discovery"
            ),
        }))

    print(f"Pre-filtered candidates sent to GPT-2 4-Axis Prober: {len(pre_cands)}")
    probe_words = [w for w, _, _ in pre_cands]
    gpt = run_gpt2_4axis_verb_probes(probe_words)

    # ------------------------------------------------------------------
    # Step 3: Classify each verb cleanly into V_PHYS / V_AGENT / V_INTR (or REJECT)
    #         using WordNet frames + Lancaster Sensorimotor + GPT-2 4-Axis Probes!
    # ------------------------------------------------------------------
    # Explicit curated anchors for tricky/iconic verbs whose classification is unambiguous:
    FORCE_TRANS_OVER_INTR = frozenset({
        # Cooking / thermal / physical-change / locomotion-with-object verbs that shine in SVO!
        "cooked", "boiled", "stewed", "roasted", "grilled", "fried", "baked",
        "toasted", "steamed", "simmered", "warmed", "cooled", "chilled",
        "melted", "froze", "thawed", "stirred", "climbed", "rode", "flew",
        "fed", "sailed", "paddled", "rowed", "poured", "grew", "washed",
        "dried", "cleaned", "polished", "swept", "brushed", "raked", "mowed",
        "painted", "carved", "knitted", "sewed", "stitched", "wove", "folded",
        "wrapped", "packed", "unpacked", "stacked", "piled", "opened", "closed",
        "locked", "unlocked", "filled", "emptied", "lit", "brightened",
        "darkened", "dimmed", "dazzled", "echoed", "rang", "sang", "played",
        "strummed", "tuned", "shook", "rattled", "rocked", "rolled", "bounced",
        "dropped", "lifted", "pushed", "pulled", "carried", "tossed", "flung",
        "swung", "kicked", "caught", "found", "built", "made", "held", "hid",
        "kept", "saved", "took", "gave", "brought", "wore", "drew", "dug",
        "wrote", "chose", "broke", "drove", "stole", "tore", "struck", "drank",
        "ate", "hung", "spun", "lost", "led", "covered", "framed", "shaded",
        "mirrored", "reflected", "sheltered", "enclosed", "contained", "blocked",
        "shielded", "surrounded", "blanketed", "draped", "cushioned", "supported",
        "cradled", "sealed", "matched", "outlined", "marked", "revealed",
        "splashed", "soaked", "drenched", "flooded", "frosted", "glazed",
        "coated", "dusted", "stained", "cracked", "dented", "bumped", "tipped",
        "toppled", "snagged", "tangled", "trapped", "tilted", "flattened",
        "widened", "softened", "hardened", "muffled", "joined", "connected",
        "divided", "parted", "merged", "blended", "mixed", "stretched",
        "twisted", "snapped", "turned", "raised", "lowered", "crossed",
        "circled", "launched", "balanced", "preserved", "refreshed", "guarded",
        "protected", "guided", "rescued", "watched", "spotted", "chased",
        "followed", "tracked", "trailed", "hugged", "cuddled", "tickled",
        "patted", "tapped", "nudged", "tugged", "yanked", "dragged", "hauled",
        "lugged", "hoisted", "planted", "watered", "picked", "plucked",
        "gathered", "collected", "harvested", "chopped", "sliced", "diced",
        "peeled", "grated", "mashed", "kneaded", "whisked", "scooped",
        "buttered", "salted", "spiced", "nibbled", "munched", "chewed",
        "sipped", "tasted", "dipped", "dunked", "sprayed", "sprinkled",
        "rinsed", "scrubbed", "mopped", "wiped", "combed", "tidied", "ironed",
        "sanded", "trimmed", "pruned", "snipped", "fixed", "repaired", "mended",
        "patched", "restored", "crafted", "sculpted", "forged", "sketched",
        "traced", "mapped", "measured", "weighed", "juggled", "showed",
        "handed", "fetched", "delivered", "mailed", "bottled", "stored",
        "stashed", "buried", "unearthed", "discovered", "explored", "captured",
        "freed", "released", "dodged", "decorated", "unwrapped", "unfolded",
        "untied", "tied", "zipped", "unzipped", "buttoned", "glued", "taped",
        "pinned", "clipped", "sniffed", "wagged", "tamed", "herded", "placed",
        "tucked", "squished", "squeezed", "pressed", "dumped", "scattered",
        "cleared", "shared", "parked", "boarded", "gripped", "grasped",
        "embraced", "petted", "knocked", "crunched", "heated", "fluffed",
        "smoothed", "pickled", "peppered", "sugared", "iced", "drained",
        "strained", "filtered", "brewed", "rebuilt", "remade", "overtook",
        "reached", "entered", "passed", "moved", "unsealed", "uncovered",
        "unrolled", "unloaded", "unhooked", "uncapped", "uncorked", "untangled",
        "spilled", "braided", "arranged", "sorted", "bundled", "heaped",
        "stamped", "chipped", "scraped", "grazed", "crumbled", "crumpled",
        "coiled", "looped", "steered", "piloted", "hurdled", "vaulted",
        "scaled", "sank", "loosened", "tightened", "narrowed", "illuminated",
    })

    FORCE_INTR_ONLY = frozenset({
        "jumped", "walked", "ran", "swam", "fell", "rose", "stood", "sat", "slept",
        "shone", "woke", "awoke", "crept", "slid", "leapt", "sprang", "shrank",
        "clung", "knelt", "fled", "sped", "glowed", "gleamed", "sparkled",
        "shimmered", "twinkled", "flickered", "glittered", "glistened",
        "flared", "blazed", "beamed", "faded", "vanished", "appeared", "disappeared",
        "emerged", "arrived", "departed", "soared", "galloped", "trotted", "pranced",
        "bounded", "hopped", "scampered", "scurried", "skittered", "scuttled",
        "waddled", "tiptoed", "crawled", "slithered", "waded", "dived", "plunged",
        "swooped", "glided", "skated", "skied", "coasted", "cruised", "drifted",
        "floated", "bobbed", "wobbled", "teetered", "leaned", "spiraled", "whirled",
        "tumbled", "skidded", "stumbled", "rebounded", "ascended", "descended",
        "rested", "paused", "lingered", "waited", "dozed", "napped", "snoozed",
        "yawned", "sighed", "smiled", "grinned", "laughed", "giggled", "chuckled",
        "clapped", "nodded", "bowed", "crouched", "peered", "peeked", "gazed",
        "stared", "glanced", "listened", "danced", "waltzed", "marched", "strolled",
        "sauntered", "roamed", "rambled", "wandered", "trekked", "hiked",
        "migrated", "flocked", "swarmed", "clustered", "huddled", "nestled",
        "snuggled", "lounged", "reclined", "sprawled", "perched", "roosted",
        "basked", "frolicked", "romped", "capered", "dawdled", "hurried", "rushed",
        "dashed", "darted", "sprinted", "raced", "fluttered", "flapped", "hovered",
        "wriggled", "wiggled", "squirmed", "stomped", "cycled", "flopped",
        "bloomed", "blossomed", "sprouted", "ripened", "wilted", "flourished",
        "thrived", "chirped", "purred", "quacked", "squawked", "barked", "howled",
        "meowed", "croaked", "hooted", "oinked", "honked", "crowed", "peeped",
        "buzzed", "hummed", "whistled", "chimed", "jingled", "tinkled", "tolled",
        "rumbled", "roared", "boomed", "thundered", "crackled", "popped", "fizzed",
        "sizzled", "bubbled", "foamed", "dripped", "trickled", "flowed", "streamed",
        "gushed", "rippled", "creaked", "squeaked", "clattered", "whirred",
        "rustled", "puffed", "whizzed", "whooshed", "zoomed", "streaked",
        "surfaced", "escaped", "skipped", "twirled", "swirled", "tripped",
        "cheered", "waved", "blinked", "winked", "pounced", "lunged", "plodded",
        "trudged", "burst", "crinkled", "curled", "slipped", "ducked", "hatched",
        "sneaked", "shrugged", "wafted", "skimmed", "surged", "gusted", "breezed",
        "plopped", "towered", "feasted", "journeyed", "scrambled",
    })

    # Canonical physical inanimate-capable transitive verbs (spatial / optical / thermal / wet / impact!)
    # Strictly excludes agentive actions (`pulled`, `pushed`, `dropped`, `lifted`, `locked`, `carried`, `reached`, `entered`, `passed`, `guarded`, `cradled`, `bounced`, `rolled`)!
    EXPLICIT_V_PHYS_ALLOW = frozenset({
        # Spatial containment / framing / shelter / attachment / separation
        "covered", "framed", "shaded", "sheltered", "enclosed", "contained",
        "blocked", "shielded", "surrounded", "bordered", "blanketed", "draped",
        "wrapped", "cushioned", "supported", "held", "hid", "filled", "sealed",
        "joined", "linked", "connected", "divided", "parted", "merged",
        "blended", "matched", "outlined", "revealed", "crossed", "circled",
        "balanced", "preserved", "protected",
        # Optical / acoustic
        "mirrored", "reflected", "lit", "illuminated", "brightened", "darkened",
        "dimmed", "dazzled", "echoed", "rang", "muffled", "shadowed", "tinted",
        # Thermal / wet / surface / weather-contact
        "warmed", "cooled", "chilled", "dried", "melted", "froze", "thawed",
        "splashed", "soaked", "drenched", "flooded", "frosted", "glazed",
        "coated", "dusted", "stained", "refreshed",
        # Physical motion / force / contact
        "shook", "rattled", "rocked", "struck", "cracked", "dented",
        "tipped", "toppled", "snagged", "tangled", "trapped", "tilted",
        "flattened", "widened", "narrowed", "softened", "hardened", "stretched",
        "twisted", "turned", "raised", "lowered", "loosened", "tightened",
        "scattered", "grazed",
    })

    # Strictly animate-agent verbs that must NEVER enter V_PHYS (disjoint from EXPLICIT_V_PHYS_ALLOW!)
    NEVER_V_PHYS = frozenset({
        "pulled", "pushed", "dropped", "lifted", "locked", "carried",
        "reached", "entered", "passed", "guarded", "cradled", "bounced",
        "rolled", "marked", "bumped", "brushed", "swept", "snapped", "launched",
        "ate", "drank", "baked", "cooked", "fried", "grilled", "roasted",
        "toasted", "peeled", "sliced", "chopped", "diced", "grated", "kneaded",
        "buttered", "salted", "spiced", "brewed", "nibbled", "munched",
        "chewed", "sipped", "tasted", "wore", "knitted", "sewed", "stitched",
        "wove", "braided", "built", "rebuilt", "crafted", "forged", "sculpted",
        "sketched", "wrote", "drew", "painted", "made", "remade", "found",
        "kept", "saved", "gave", "took", "brought", "fed", "stole", "dug",
        "planted", "harvested", "gathered", "collected", "picked", "plucked",
        "raked", "mowed", "mopped", "scrubbed", "washed", "rinsed",
        "wiped", "cleaned", "polished", "combed", "ironed", "sanded",
        "chased", "followed", "tracked", "trailed", "climbed", "kicked",
        "tossed", "flung", "swung", "rode", "drove", "flew", "rowed", "paddled",
        "sailed", "steered", "piloted", "guided", "rescued", "watched",
        "spotted", "hugged", "cuddled", "tickled", "patted", "tapped", "nudged",
        "tugged", "yanked", "dragged", "hauled", "lugged", "hoisted",
        "packed", "unpacked", "stacked", "piled", "sorted", "arranged", "folded",
        "unfolded", "unwrapped", "untied", "tied", "unlocked", "opened", "closed",
        "poured", "scooped", "stirred", "whisked", "drained", "bottled", "mailed",
        "delivered", "fetched", "handed", "showed", "shared", "stashed", "stored",
        "buried", "unearthed", "discovered", "explored", "captured", "freed",
        "released", "dodged", "fixed", "repaired", "mended", "patched", "tuned",
        "strummed", "played", "sang", "juggled", "measured", "weighed", "mapped",
        "traced", "stamped", "tamed", "herded", "sniffed", "placed",
        "tucked", "squished", "squeezed", "pressed", "trimmed", "pruned",
        "snipped", "tore", "broke", "dumped", "emptied", "sprayed", "sprinkled",
        "watered", "decorated", "carved", "taped", "glued", "pinned", "clipped",
        "zipped", "unzipped", "buttoned", "chose", "lost", "caught", "threw",
        "dipped", "dunked", "stewed", "boiled", "simmered", "steamed", "heated",
        "mixed", "fluffed", "smoothed", "peppered",
        "sugared", "iced", "gripped", "grasped", "embraced", "petted", "knocked",
        "crunched", "parked", "boarded", "cleared", "led", "hung", "spun",
    })

    # Duplicate past variants & audit-caught violent/medical/slang/awkward tail verbs (post-probe instant scrub!)
    DUPLICATE_VARIANT_BANS = frozenset({
        "weaved", "leaped", "kneeled", "lighted", "hanged", "shined", "waked",
        "awaked", "spinned", "shrinked", "clinged", "fleeing", "dreamt",
        "learnt", "burnt", "smelt", "spelt", "spoilt", "spilt", "dived_ok",
        "dove", "pled", "slayed", "slew", "strived", "strove", "throve",
        "hove", "clove", "smote", "bade", "forbade",
        # Round-3 line-by-line audit scrubs across V_AGENT #1..440 & V_INTR #1..190:
        "sprained", "severed", "clobbered", "bended", "bloodied", "jacked",
        "brained", "restrained", "inserted", "mummified", "smothered",
        "infested", "deformed", "busted", "disabled", "blinded", "congested",
        "unclogged", "rayed", "defeated", "evacuated", "ejected", "disarmed",
        "confiscated", "overpowered", "pranked", "bothered", "fooled", "nipped",
        "ticked", "rigged", "jiggled", "plumped", "damped", "cloned",
        "singled", "issued", "collided", "recaptured", "interrupted",
        "discarded", "dismantled", "plumbed", "muted", "twiddled",
    }) - {"dived_ok"}

    rows: list[dict] = []
    for w, lem, m in pre_cands:
        if w in DUPLICATE_VARIANT_BANS:
            rej("duplicate_past_variant")
            continue

        g = gpt[w]
        wn = m["wn"]

        # --------------------------------------------------------------
        # Filter 1: Participial `-ed` Adjective Leak Detector
        #   Rejects passive/adjectival `-ed` forms (`striped`, `speckled`, `curved`, `arched`,
        #   `angled`, `padded`, `scented`, `perfumed`, `sheltered`, `terraced`, `tiered`)
        #   whose prenominal adjective usage massively dominates active finite verb usage!
        # --------------------------------------------------------------
        if w.endswith("ed") and w not in ICONIC_CONCRETE_VERBS:
            if m["uk_dom_pos"] == "adjective" and g["active_vs_adj"] < -1.2:
                rej("participial_adjective")
                continue
            if g["active_vs_adj"] < -3.2:
                rej("participial_adjective")
                continue

        # --------------------------------------------------------------
        # Filter 2: Classify Intransitive vs Transitive (V_INTR vs V_PHYS / V_AGENT)
        # --------------------------------------------------------------
        is_intr = False
        if w in FORCE_TRANS_OVER_INTR:
            is_intr = False
        elif w in FORCE_INTR_ONLY:
            is_intr = True
        else:
            # Data-driven transitivity vs intransitivity split:
            # Pure intransitive if WordNet has NO transitive frame OR GPT-2 strongly prefers sentence-end over direct object!
            if (not wn["has_trans"] and wn["has_intr"]) or (g["trans_vs_intr"] < -0.8 and wn["has_intr"]):
                is_intr = True
            # Reject preposition-only / clause-only verbs that aren't good standalone intransitives either!
            elif g["trans_vs_clause"] < -1.2 and w not in ICONIC_CONCRETE_VERBS:
                rej("clause_taking_verb")
                continue
            elif g["trans_vs_prep"] < -1.8 and g["trans_vs_intr"] < 0.2 and w not in ICONIC_CONCRETE_VERBS:
                # Only keep as intransitive if it actually reads cleanly ending a sentence ("The fox {v}.")
                if wn["has_intr"] and max(g["p_end"], g["p_inanim_end"]) > -3.2 and max(g["anim_v_lp"], g["intr_inanim_v_lp"]) > -11.5:
                    is_intr = True
                else:
                    rej("prep_only_non_np_verb")
                    continue

        if is_intr:
            # Intransitive quality gate: MUST read cleanly at sentence-end ("The [adj] [adj] [N] [Vi].")
            best_intr_subj = max(g["anim_v_lp"], g["intr_inanim_v_lp"], g["plant_v_lp"])
            best_intr_end = max(g["p_end"], g["p_inanim_end"])
            if best_intr_subj < -12.5 and w not in FORCE_INTR_ONLY:
                rej("weak_intr_fluency")
                continue
            if best_intr_end < -4.2 and w not in FORCE_INTR_ONLY:
                rej("weak_intr_sentence_end")
                continue
            # Must have genuine visual/auditory/motion imagery!
            if m["lanc_max_p"] < 2.5 and m["lanc_body_a"] < 2.2 and w not in FORCE_INTR_ONLY:
                rej("low_intr_imagery")
                continue
            slot_class = "V_INTR"
            # Animate-only intransitive actions (prevent "wooden table smiled" / "glass cup jumped"!)
            INANIM_OK_INTR = frozenset({
                "glowed", "gleamed", "shone", "sparkled", "shimmered", "twinkled",
                "flickered", "glittered", "glistened", "flared", "blazed", "beamed",
                "faded", "vanished", "appeared", "disappeared", "emerged", "arrived",
                "departed", "floated", "drifted", "bobbed", "wobbled", "teetered",
                "leaned", "spiraled", "whirled", "twirled", "swirled", "tumbled",
                "slid", "skidded", "rebounded", "rose", "ascended", "descended",
                "fell", "popped", "burst", "crinkled", "curled", "slipped", "shrank",
                "chimed", "jingled", "rumbled", "roared", "boomed", "thundered",
                "crackled", "fizzed", "sizzled", "bubbled", "foamed", "dripped",
                "trickled", "flowed", "streamed", "gushed", "rippled", "creaked",
                "squeaked", "clattered", "whirred", "rustled", "puffed", "whizzed",
                "whooshed", "zoomed", "sped", "coasted", "cruised", "glided",
                "soared", "hovered", "fluttered", "wafted", "skimmed", "surged",
                "gusted", "breezed", "plopped", "towered", "bloomed", "blossomed",
                "sprouted", "ripened", "wilted", "flourished", "thrived", "buzzed",
                "hummed", "whistled", "surfaced", "swerved", "hatched", "clung",
                "rested", "paused", "lingered", "raced",
            })
            anim_only_subj = 0 if (w in INANIM_OK_INTR) else (1 if (g["anim_vs_inanim_intr"] > 0.25 or w not in INANIM_OK_INTR) else 0)
            plant_only_subj = 1 if (w in {"bloomed", "blossomed", "sprouted", "ripened", "wilted", "flourished", "thrived"}) else 0
            obj_class = "none"
        else:
            # Transitive quality gate: MUST take a concrete visual direct NP object cleanly!
            if not wn["has_trans"] and w not in ICONIC_CONCRETE_VERBS:
                rej("no_wn_trans_frame")
                continue
            if g["trans_vs_intr"] < -0.6 and w not in ICONIC_CONCRETE_VERBS:
                rej("weak_transitivity")
                continue
            if g["trans_vs_prep"] < -1.5 and w not in ICONIC_CONCRETE_VERBS:
                rej("prep_dominated_verb")
                continue
            # Concrete vs Abstract Object Ratio! Kills bureaucratic/mental verbs (`solved`, `proved`, `checked`, `signed`)
            if g["conc_vs_abs_obj"] < -1.0 and w not in ICONIC_CONCRETE_VERBS:
                rej("abstract_object_verb")
                continue
            if g["active_svo_lp"] < -23.0 and g["phys_svo_lp"] < -22.5 and w not in ICONIC_CONCRETE_VERBS:
                rej("low_svo_fluency")
                continue

            # Decide V_PHYS vs V_AGENT:
            # V_PHYS requires BOTH genuine inanimate-subject physical semantics AND crisp GPT-2 phys_svo_lp!
            is_v_phys = (
                w not in NEVER_V_PHYS
                and (
                    (w in EXPLICIT_V_PHYS_ALLOW and g["phys_svo_lp"] >= -22.0)
                    or (wn["has_phys"] and g["phys_svo_lp"] >= -16.8 and g["inanim_v_lp"] >= -9.5)
                )
            )
            slot_class = "V_PHYS" if is_v_phys else "V_AGENT"

            # Data-driven Animate-Only Subject flag (for V_AGENT: prevents "train.baked.pie" / "river.wore.hat")
            if slot_class == "V_PHYS":
                anim_only_subj = 0
            else:
                anim_only_subj = 1 if (g["anim_vs_force"] > 0.6 or g["force_v_lp"] < -9.8) else 0
            plant_only_subj = 0

            # Data-driven Object-Class Affinity (Food-Only / Inanim-Only / Anim-Friendly / General)
            food_lp = g["food_obj_lp"]
            inanim_lp = g["inanim_obj_lp"]
            anim_lp = g["anim_obj_lp"]
            if food_lp - max(inanim_lp, anim_lp) >= 1.2:
                obj_class = "food_only"
            elif inanim_lp - max(anim_lp, food_lp) >= 1.4:
                obj_class = "inanim_only"
            elif anim_lp - inanim_lp >= 1.4:
                obj_class = "anim_friendly"
            else:
                obj_class = "general"

        # --------------------------------------------------------------
        # Step 4: Composite 10-Year-Old Storybook Verb Score
        #   Balances:
        #     1. 10-Year-Old Recognizability (Kuperman AoA + CBBC/CBeebies CD/Zipf + Brysbaert Prevalence)
        #     2. Visual & Kinetic Mental Imagery (Lancaster Visual/Haptic/Auditory + Hand/Foot/Mouth + Brysbaert Conc)
        #     3. Speech Clarity (1-2 syllables, short, easy spelling, CMUdict present)
        #     4. GPT-2 Storybook Fluency (SVO or Intransitive sentence-end naturalness + concrete object ratio)
        # --------------------------------------------------------------
        eff_aoa = m["aoa"] if m["aoa"] is not None else (8.5 if m["kids_cd"] >= 15 else 10.2)
        aoa_pts = max(0.0, 12.2 - eff_aoa) * 2.8
        kids_pts = (
            min(15.0, max(m["kids_zipf"], m["lem_kids_zipf"] * 0.8) * 3.0)
            + min(10.0, math.log1p(m["kids_cd"]) * 2.4)
            + min(4.0, math.log1p(m["lem_kids_cd"]) * 0.9)
        )
        prev_pts = (m["strict_pk"] - 0.72) * 28.0
        # Lancaster Visual + Body-Effector Imagery (strong weight — mental imagery is #1!)
        lanc_pts = (m["lanc_vis_act"] - 2.2) * 8.5 + max(0.0, m["lanc_body_a"] - 2.0) * 3.0
        if m["lanc_head"] > m["lanc_body_a"] + 1.2 and m["lanc_vis"] < 3.0:
            lanc_pts -= 6.0  # Penalize head-only mental verbs!
        conc_pts = ((m["conc_m"] or 3.3) - 2.8) * 4.5
        syl_pts = 8.0 if m["syl"] == 1 else (5.0 if m["syl"] == 2 else (0.5 if m["syl"] == 3 else -8.0))
        len_pen = max(0, len(w) - 8) * 1.1 + (6.0 if m["tricky"] else 0.0) + (0.0 if m["in_cmu"] else 6.0)
        un_pen = 4.5 if (w.startswith("un") and len(w) >= 8) else 0.0

        if slot_class == "V_INTR":
            fluency_pts = max(-10.0, min(14.0, (max(g["anim_v_lp"], g["intr_inanim_v_lp"]) + 10.5) * 2.0 + (max(g["p_end"], g["p_inanim_end"]) + 3.5) * 2.5))
        elif slot_class == "V_PHYS":
            fluency_pts = max(-10.0, min(16.0, (g["phys_svo_lp"] + 17.5) * 2.2 + min(4.0, g["conc_vs_abs_obj"] * 1.5)))
        else:
            fluency_pts = max(-10.0, min(16.0, (g["active_svo_lp"] + 17.5) * 1.8 + min(5.0, g["conc_vs_abs_obj"] * 1.8) + min(4.0, g["trans_vs_intr"] * 1.2)))

        # Strong tier bonus for passing the 10-year-old recognizability gate (so Prime is 100% 10yo!)
        tier10_bonus = 18.0 if m["passes_10yo"] else -15.0
        # Penalize participial-leaning verbs mildly in V_PHYS/V_AGENT
        part_pen = max(0.0, -g["active_vs_adj"] - 0.5) * 3.0 if slot_class != "V_INTR" else 0.0

        score = (
            aoa_pts + kids_pts + prev_pts + lanc_pts + conc_pts
            + syl_pts + fluency_pts + tier10_bonus
            - len_pen - un_pen - part_pen
        )

        rows.append({
            "word": w,
            "lemma": lem,
            "slot_class": slot_class,
            "score": round(score, 2),
            "passes_10yo": 1 if m["passes_10yo"] else 0,
            "paths": m["paths"],
            "wn_lex": wn["primary_lex"].replace("verb.", ""),
            "wn_frames": ",".join(str(x) for x in sorted(wn["top_concrete_frames"]))[:24],
            "aoa": round(m["aoa"], 2) if m["aoa"] is not None else None,
            "kids_freq": m["kids_freq"],
            "kids_cd": m["kids_cd"],
            "lem_kids_cd": m["lem_kids_cd"],
            "cbbc_zipf": round(m["cbbc_zipf"], 2),
            "cbeebies_zipf": round(m["cbeebies_zipf"], 2),
            "prev_pk": round(m["prev_pk"], 3) if m["prev_pk"] is not None else None,
            "us_zipf": round(m["us_zipf"], 2),
            "uk_zipf": round(m["uk_zipf"], 2),
            "conc_m": round(m["conc_m"], 2) if m["conc_m"] is not None else None,
            "lanc_vis": round(m["lanc_vis"], 2),
            "lanc_max_p": round(m["lanc_max_p"], 2),
            "lanc_body_a": round(m["lanc_body_a"], 2),
            "lanc_vis_act": round(m["lanc_vis_act"], 2),
            "gpt_svo_lp": round(g["active_svo_lp"], 2),
            "gpt_active_vs_adj": round(g["active_vs_adj"], 2),
            "gpt_trans_vs_intr": round(g["trans_vs_intr"], 2),
            "gpt_trans_vs_prep": round(g["trans_vs_prep"], 2),
            "gpt_trans_vs_clause": round(g["trans_vs_clause"], 2),
            "gpt_conc_vs_abs": round(g["conc_vs_abs_obj"], 2),
            "gpt_phys_svo_lp": round(g["phys_svo_lp"], 2),
            "gpt_anim_vs_force": round(g["anim_vs_force"], 2),
            "obj_class": obj_class,
            "anim_only_subj": anim_only_subj,
            "plant_only_subj": plant_only_subj,
            "in_cmu": 1 if m["in_cmu"] else 0,
            "syl": m["syl"],
            "uk_dom_pos": m["uk_dom_pos"],
            "v031_status": m["v031_status"],
        })

    # Sort within each slot_class by descending score
    class_order = {"V_PHYS": 0, "V_AGENT": 1, "V_INTR": 2}
    rows.sort(key=lambda r: (class_order[r["slot_class"]], -r["score"], r["word"]))
    return rows, rejected


def main() -> None:
    t0 = time.time()
    rows, rejected = build_verbs_dataset()

    out_tsv = GEN_DIR / "verbs_scored.tsv"
    cols = [
        "rank", "word", "lemma", "slot_class", "score", "passes_10yo", "paths",
        "wn_lex", "wn_frames", "aoa", "kids_freq", "kids_cd", "lem_kids_cd",
        "cbbc_zipf", "cbeebies_zipf", "prev_pk", "us_zipf", "uk_zipf", "conc_m",
        "lanc_vis", "lanc_max_p", "lanc_body_a", "lanc_vis_act",
        "gpt_svo_lp", "gpt_active_vs_adj", "gpt_trans_vs_intr", "gpt_trans_vs_prep",
        "gpt_trans_vs_clause", "gpt_conc_vs_abs", "gpt_phys_svo_lp", "gpt_anim_vs_force",
        "obj_class", "anim_only_subj", "plant_only_subj", "in_cmu", "syl",
        "uk_dom_pos", "v031_status",
    ]
    lines = ["\t".join(cols)]
    by_class_rank: dict[str, int] = {}
    for r in rows:
        sc = r["slot_class"]
        by_class_rank[sc] = by_class_rank.get(sc, 0) + 1
        vals = [str(by_class_rank[sc])] + ["" if r[c] is None else str(r[c]) for c in cols[1:]]
        lines.append("\t".join(vals))
    out_tsv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    v_phys = [r for r in rows if r["slot_class"] == "V_PHYS"]
    v_agent = [r for r in rows if r["slot_class"] == "V_AGENT"]
    v_intr = [r for r in rows if r["slot_class"] == "V_INTR"]

    print(f"\n=== 10-YEAR-OLD CONCRETE VERB LEXICON AUDIT ({len(rows)} TOTAL in {time.time() - t0:.1f}s) ===")
    print("Rejection breakdown:", dict(sorted(rejected.items(), key=lambda x: -x[1])))
    print(f"  V_PHYS  : {len(v_phys):4d} total | {sum(r['passes_10yo'] for r in v_phys):4d} pass 10yo gate")
    print(f"  V_AGENT : {len(v_agent):4d} total | {sum(r['passes_10yo'] for r in v_agent):4d} pass 10yo gate")
    print(f"  V_INTR  : {len(v_intr):4d} total | {sum(r['passes_10yo'] for r in v_intr):4d} pass 10yo gate")

    print("\n--- TOP 100 V_PHYS (Physical Inanimate-Capable Transitive Verbs) ---")
    for i, r in enumerate(v_phys[:100], 1):
        print(f"  #{i:3d} {r['word']:12s} | sc={r['score']:5.1f} | 10yo={r['passes_10yo']} | AoA={str(r['aoa']):>5s} | cd={r['kids_cd']:4d} | VA={r['lanc_vis_act']:.2f} | physLP={r['gpt_phys_svo_lp']:6.2f} | act-adj={r['gpt_active_vs_adj']:+5.2f} | {r['v031_status']}")

    print("\n--- TOP 200 V_AGENT (10yo Concrete Agentive Transitive Verbs) ---")
    for i, r in enumerate(v_agent[:200], 1):
        print(f"  #{i:3d} {r['word']:12s} | sc={r['score']:5.1f} | 10yo={r['passes_10yo']} | AoA={str(r['aoa']):>5s} | cd={r['kids_cd']:4d} | VA={r['lanc_vis_act']:.2f} | obj={r['obj_class']:11s} | animOnly={r['anim_only_subj']} | {r['v031_status']}")

    print("\n--- TOP 160 V_INTR (10yo Vivid Intransitive Past Verbs) ---")
    for i, r in enumerate(v_intr[:160], 1):
        print(f"  #{i:3d} {r['word']:12s} | sc={r['score']:5.1f} | 10yo={r['passes_10yo']} | AoA={str(r['aoa']):>5s} | cd={r['kids_cd']:4d} | VA={r['lanc_vis_act']:.2f} | animOnly={r['anim_only_subj']} | {r['v031_status']}")

    # Audit what happened to old v0.3.1 V_PRIME (0..270) & VI_PRIME (0..150)
    v031_verbs = (GEN_DIR / "verb.txt").read_text(encoding="utf-8").splitlines()
    v031_intr = (GEN_DIR / "verb_intr.txt").read_text(encoding="utf-8").splitlines()
    new_v_map = {r["word"]: r for r in rows}
    dropped_v_prime = [w for w in v031_verbs[:270] if w not in new_v_map or new_v_map[w]["slot_class"] == "V_INTR"]
    dropped_vi_prime = [w for w in v031_intr[:150] if w not in new_v_map or new_v_map[w]["slot_class"] != "V_INTR"]
    print(f"\nOld v0.3.1 V_PRIME (270) dropped/reclassified ({len(dropped_v_prime)}):")
    print("  ", ", ".join(dropped_v_prime))
    print(f"\nOld v0.3.1 VI_PRIME (150) dropped/reclassified ({len(dropped_vi_prime)}):")
    print("  ", ", ".join(dropped_vi_prime))

    new_v_prime_discoveries = [r["word"] for r in (v_phys[:90] + v_agent[:200]) if r["v031_status"] == "new_discovery"]
    promoted_from_t2t4 = [r["word"] for r in (v_phys[:90] + v_agent[:200]) if r["v031_status"].startswith("v031_v_t2t4")]
    new_vi_discoveries = [r["word"] for r in v_intr[:150] if r["v031_status"] == "new_discovery"]
    print(f"\nBrand-new transitive verbs entering Top Prime ({len(new_v_prime_discoveries)}):")
    print("  ", ", ".join(new_v_prime_discoveries))
    print(f"\nExisting T2/T4 transitive verbs promoted into Top Prime ({len(promoted_from_t2t4)}):")
    print("  ", ", ".join(promoted_from_t2t4))
    print(f"\nBrand-new intransitive verbs entering Top VI_PRIME ({len(new_vi_discoveries)}):")
    print("  ", ", ".join(new_vi_discoveries))


if __name__ == "__main__":
    main()
