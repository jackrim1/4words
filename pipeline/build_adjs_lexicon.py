"""Build a Comprehensive, Expansion-First, Psycholinguistically Grounded + GPT-2 Probed Lexicon
of Simple, Vivid, 10-Year-Old-Understandable English Adjectives (`data/generated/adjs_scored.tsv`).

6-Dataset + 4-Axis Neural Methodology (parallel to `build_animals_lexicon.py` & `build_verbs_lexicon.py`):
  1. Princeton WordNet 3.1 (`index.adj`, `data.adj`) — full universe of 16,352 single-word adjectives.
  2. SUBTLEX-UK (van Heuven et al., 2014) — CBBC (ages 6-12) & CBeebies (<6) children's TV
     exposure, dispersion (CD), Zipf scores, and `uk_dom_pos`.
  3. Kuperman et al. (2012) Age of Acquisition (`kuperman_aoa_51715.csv`).
  4. Brysbaert et al. (2019) English Word Prevalence (`brysbaert_prevalence_2019.txt`).
  5. Brysbaert et al. (2014) Concreteness (`data/raw/brysbaert_concreteness.tsv`).
  6. Lancaster Sensorimotor Norms (Lynott et al., 2020) — perceptual strength across
     `Visual`, `Haptic`, `Auditory`, `Gustatory`, `Olfactory` modalities.
  7. Offline 4-Axis GPT-2 Adjective Prober (cached in `data/cache/norms/`):
     - Axis 1: Attributive vs. predicative-only (`"A {a} wooden box"` vs `"The box was {a}."`).
     - Axis 2: English Royal Order (`R1` Opinion/Size/Age/Shape/Mood vs `R2` Color/Material/Texture/Weather/Taste).
     - Axis 3: Semantic Scope (`R1_UNIV`, `R1_MOOD` animate-only, `R2_UNIV`, `R2_TASTE` food/drink-only).
     - Axis 4: Concrete vs. Abstract noun preference (`max(inanim, anim, food) - abstract`).

Outputs:
  - data/cache/norms/gpt2_adj_probes_v1_<hash>.npz
  - data/generated/adjs_scored.tsv

Usage:
  /Users/j/code/paint-outline/.venv/bin/python pipeline/build_adjs_lexicon.py
"""
from __future__ import annotations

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
from build_verbs_lexicon import load_lancaster
from semantic_classes import A_MOOD_ONLY, A_ROYAL_1_UNIV, A_TASTE_ONLY
from word_filters import (
    is_safe,
    is_spelling_tricky,
    is_uk_us_divergent,
    is_valid_adj,
    load_cmudict,
    uk_rp_keys,
)
from word_scoring import load_brysbaert, syllable_count

NORMS_DIR = ROOT / "data/cache/norms"
RAW_DIR = ROOT / "data/raw"
GEN_DIR = ROOT / "data/generated"
WN_ZIP = NORMS_DIR / "wordnet.zip"

ASCII_ADJ_RE = re.compile(r"^[a-z]{3,11}$")

# Strictly excluded: quantifiers, ordinals, determiners, predicative-only, bureaucratic/abstract,
# nationalities/religions/demographics, and gloomy/negative/gross/violent/medical adjectives!
ADJ_HARD_BANS = frozenset({
    # Predicative-only / postpositive / adverbial / non-attributive
    "alive", "alone", "ahead", "afloat", "adrift", "ablaze", "aglow", "asleep",
    "awake", "aware", "able", "unable", "glad", "sure", "ready", "absent",
    "immune", "okay", "just", "even", "far", "near", "outside", "upward",
    "prior", "past", "mere", "mid", "hind", "left", "still", "close", "sorry",
    "afraid", "upset", "alike", "apart", "aside", "awry", "aghast", "abreast",
    "ajar", "askew", "amiss", "aloud", "aloof", "amok", "akin", "ashamed",
    "content", "present", "due", "worth", "prone", "liable", "loath", "fraught",
    "devoid", "exempt", "rife", "fond", "ill", "well", "ok", "welcome", "opposite",
    # Quantifiers / ordinals / numbers / temporal-indexical / structural
    "many", "more", "most", "some", "such", "same", "other", "last", "next",
    "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth",
    "ninth", "tenth", "few", "several", "both", "each", "every", "either",
    "neither", "whole", "entire", "total", "single", "double", "triple",
    "dual", "extra", "final", "initial", "only", "sole", "lone", "own",
    "fifty", "forty", "thirty", "twenty", "sixty", "seventy", "eighty", "ninety",
    "hundred", "dozen", "half", "quarter", "multiple", "various", "numerous",
    "sundry", "certain", "particular", "specific", "general", "common", "usual",
    "normal", "regular", "standard", "typical", "average", "ordinary", "basic",
    "simple", "complex", "plain", "main", "chief", "prime", "major", "minor",
    "primary", "central", "real", "true", "false", "exact", "actual", "virtual",
    "literal", "correct", "right", "wrong", "proper", "direct", "equal",
    "similar", "different", "separate", "distinct", "parallel", "inverse",
    "possible", "likely", "probable", "obvious", "evident", "apparent", "clear_abs",
    "recent", "current", "late", "early", "brief", "sudden", "instant", "prompt",
    "daily", "weekly", "monthly", "yearly", "annual", "hourly", "timely",
    "future", "former", "latter", "previous", "subsequent", "recent", "overdue",
    "free", "available", "spare", "ready", "complete", "partial", "relative",
    "absolute", "ultimate", "maximum", "minimum", "minimal", "optimal", "ideal",
    "perfect", "valid", "random", "arbitrary", "serial", "binary", "decimal",
    "overall", "individual", "personal", "private", "public", "social", "civic",
    "local", "global", "national", "federal", "foreign", "domestic", "internal",
    "external", "inner", "outer", "upper", "lower", "middle", "front", "rear",
    "top", "bottom", "back", "side", "key", "core", "net", "gross", "raw",
    # Abstract / bureaucratic / academic / corporate / legal / medical / political
    "official", "legal", "illegal", "lawful", "fiscal", "financial", "economic",
    "commercial", "industrial", "corporate", "retail", "wholesale", "professional",
    "amateur", "technical", "scientific", "academic", "cultural", "political",
    "military", "naval", "nuclear", "atomic", "chemical", "biological", "medical",
    "clinical", "surgical", "dental", "optical", "acoustic", "thermal", "kinetic",
    "static", "dynamic", "digital", "analog", "electronic", "electrical",
    "magnetic", "automotive", "mechanical", "manual", "mental", "verbal", "oral",
    "vocal", "visual", "physical", "spatial", "sensory", "tactile", "audible",
    "visible", "invisible", "logical", "rational", "practical", "useful",
    "helpful_no", "important", "crucial", "vital", "essential", "necessary",
    "relevant", "notable", "significant", "famous", "popular", "familiar",
    "favorite", "favourite", "successful", "effective", "efficient", "productive",
    "capable", "worthy", "valuable", "precious_ok", "expensive", "cheap", "costly",
    "affordable", "priceless", "difficult", "hard", "easy", "tricky", "risky",
    "dangerous", "safe_ok", "secure", "stable_ok", "steady_ok", "active_ok", "passive",
    "positive", "negative", "neutral", "mutual", "reciprocal", "equivalent",
    "identical", "accurate", "precise", "concise", "thorough", "adequate",
    "suitable", "usable", "sensible", "reasonable", "fair", "unfair", "honest_ok",
    "genuine", "authentic", "fake", "phony", "artificial", "synthetic",
    "traditional", "conventional", "unusual", "rare", "scarce", "ample", "sparse",
    "vacant", "intact", "profound", "subtle", "potent", "intense", "extreme",
    "severe", "harsh", "strict", "rigid", "lenient", "lax", "vague", "obscure",
    "abstract", "explicit", "implicit", "formal", "casual", "informal",
    "secular", "sacred", "divine", "holy", "religious", "spiritual", "moral",
    "ethical", "virtuous", "noble_ok", "royal_ok", "eternal", "mortal", "immortal",
    "earthly", "worldly", "heavenly", "alien", "human", "inhuman", "male", "female",
    "feminine", "masculine", "maternal", "paternal", "parental", "bridal", "nuptial",
    "marital", "adult", "juvenile", "childish", "elderly", "senior", "junior",
    "teenage", "preteen", "pregnant", "newborn", "infant", "racial", "ethnic",
    "tribal", "roman", "greek", "french", "english", "british", "spanish", "german",
    "italian", "russian", "chinese", "japanese", "indian", "african", "american",
    "european", "asian", "irish", "scottish", "welsh", "dutch", "swiss", "polish",
    "canine", "feline", "bovine", "equine", "ovine", "porcine", "avian", "amphibian",
    "reptilian", "aquatic_ok", "marine_ok", "pro", "binocular", "chewable",
    "overweight", "vulnerable", "dramatic", "comic", "romantic", "poetic", "lyric",
    "epic", "iconic", "ironic", "mundane", "tactful", "wishful", "prudent",
    "earnest", "sincere", "candid", "shrewd", "astute", "fluent", "adept",
    "benign", "salient", "transient", "defiant", "adamant", "stringent", "radial",
    "payable", "soluble", "fixable", "doable", "worthwhile", "widespread",
    "elusive", "adjacent", "almighty", "eminent", "pivotal", "movable", "gradual",
    "everyday", "seasonal", "definite", "manmade", "heartfelt", "rightful",
    "orderly", "steadfast", "forthright", "carefree", "stalwart", "footloose",
    "headstrong", "merciful", "princely", "lordly", "suave", "tardy", "wordy",
    "lengthy", "glitzy", "artful", "flyaway", "shrunken", "handy", "blank_ok",
    "wee", "glam", "catchy", "showy", "funky", "toothy", "starchy", "shapely",
    "tasteful", "zestful", "homelike", "likable", "lovable", "inmost", "healthful",
    "homegrown", "robotic", "dreamlike", "stealthy", "temperate", "flexible",
    "excellent", "transverse", "sizable", "impressive", "stylish",
    "fashionable", "attractive", "groovy", "nifty", "dandy", "swell", "posh",
    "chic", "classy", "swanky", "snazzy", "spiffy", "ritzy", "wacky", "quirky",
    "cutesy", "zany", "whimsy", "offbeat", "snoopy", "tacky", "dressy",
    # Non-storybook / medical / bureaucratic / directional / abstract T4 leaks banned
    "fetal", "mock", "downward", "pedestrian", "roundabout", "residential",
    "molecular", "duplex", "frontal", "lateral", "communal", "continental",
    "ceremonial", "collective", "selective", "objective", "permanent",
    "convenient", "reliable", "prominent", "eventful", "protective",
    "realistic", "inventive", "cooperative", "readable", "supportive",
    "attentive", "respectful", "confident", "optimistic", "imaginative",
    "talkative", "decorative", "spun", "runaway", "migratory", "neolithic",
    "suburban", "ramshackle", "botanical", "northerly", "comical", "plentiful",
    "vigilant", "miniscule", "delightful", "magnificent",
    # Negative / gloomy / scary / gross / violent / sad / unpleasant / body-shaming
    "bad", "evil", "wicked", "cruel", "mean", "nasty", "horrible", "terrible",
    "awful", "dreadful", "ghastly", "horrid", "grisly", "gruesome", "gory",
    "bloody", "dead", "deadly", "fatal", "lethal", "mortal", "toxic", "poisonous",
    "venomous", "violent", "brutal", "savage", "fierce_ok", "vicious", "hostile",
    "angry", "mad", "furious", "enraged", "bitter_ok", "jealous", "envious",
    "greedy", "selfish", "rude", "impolite", "bossy", "pushy", "snobby", "snobbish",
    "arrogant", "vain", "smug", "petty", "stingy", "cheap", "poor", "broke",
    "needy", "helpless", "hopeless", "useless", "worthless", "pointless", "futile",
    "sad", "unhappy", "miserable", "gloomy", "dreary", "bleak", "dismal", "grim",
    "somber", "sombre", "lonely", "lonesome", "homesick", "heartbroken", "weary",
    "tired", "sleepy_ok", "drowsy_ok", "exhausted", "fatigued", "weak", "feeble",
    "frail", "sick", "sickly", "sore", "painful", "hurt", "aching", "dizzy",
    "nauseous", "queasy", "itchy", "scratchy", "teary", "weepy", "anxious",
    "nervous", "tense", "stressed", "worried", "panicky", "frantic", "desperate",
    "scary", "creepy", "freaky", "eerie", "spooky_ok", "weird", "strange", "odd",
    "bizarre", "crazy", "insane", "nuts", "loony", "silly_ok", "dumb", "stupid",
    "foolish", "idiotic", "moronic", "ignorant", "naive", "guilty", "sinful",
    "shameful", "ashamed", "embarrassed", "awkward", "clumsy_ok", "sloppy",
    "messy", "untidy", "unclean", "dirty", "filthy", "grimy", "grubby", "mucky",
    "dingy", "seedy", "shabby", "ratty", "ragged", "raggedy", "tattered", "worn",
    "smelly", "stinky", "foul", "fetid", "putrid", "rancid", "rotten", "stale",
    "moldy", "mouldy", "musty", "wormy", "buggy", "slimy", "gooey", "oily",
    "greasy", "sweaty", "clammy", "snotty", "gassy", "yucky", "icky", "gross",
    "ugly", "hideous", "grotesque", "homely", "plain", "dull", "boring", "drab",
    "bland", "dreary", "burnt", "charred", "scorched", "scalding", "lukewarm",
    "tepid", "runny", "drippy", "leaky", "soggy_ok", "mushy_ok", "soggy_no",
    "fat", "fatty", "obese", "chubby", "plump", "skinny", "scrawny", "gaunt",
    "bony", "boney", "bald", "naked", "nude", "bare", "blind", "deaf", "mute",
    "lame", "crippled", "disabled", "handicapped", "deformed", "scarred",
    "bruised", "broken", "cracked", "shattered", "ruined", "wrecked", "damaged",
    "unlucky", "unfortunate", "tragic", "fatal", "dire", "grave", "critical",
    "urgent", "severe", "abrupt", "clumsy_no", "puny", "scrawny", "stubby",
    "squat", "tubby", "gangly", "lanky", "stocky", "portly", "rotund", "brawny",
    "muscular", "hairy", "beady", "holey", "squinty", "scrubby", "throaty",
    "smallish", "newish", "grayish", "greyish", "bluish", "reddish", "greenish",
    "yellowish", "pinkish", "brownish", "whitish", "blackish", "purplish",
    "orangish", "darkish", "lightish", "tallish", "shortish", "oldish", "youngish",
    "warmish", "coolish", "coldish", "sweetish", "sourish", "saltish",
    # Noun/name-primary leaks & awkward words
    "cymbal", "soybean", "timber", "fawn", "ocean", "berry", "roast", "cream",
    "august", "frank", "minute", "fleet", "level", "novel", "ginger", "olive",
    "horsey", "grizzly", "foxy", "shaven", "punchy", "soulful", "tearful",
    "beastly", "prim", "darn", "canopy", "cardboard", "mountain", "orchid",
    "tangerine", "burgundy", "heirloom", "flush", "fishy", "potty", "nappy",
    "cheesy_ok", "nutty_ok", "peachy_ok", "flashy", "saucy", "sassy", "spunky",
    "pesky", "gruff", "brash", "surly", "boastful", "flighty", "pensive",
    "wistful", "folksy", "sluggish", "grungy", "graven", "feudal", "staunch",
    "haywire", "rampant", "errant", "dormant", "willful", "devout", "adverse",
    "latent", "decent", "pacific", "genial", "lifelike", "heady", "fruitful",
    "forceful", "foremost", "acrylic", "secular", "cosmetic", "bionic", "droll",
    "dour", "gaudy", "garish", "crass", "curt", "tart_ok", "glib", "blase",
    "coy", "sly", "wry", "taut", "lax", "apt", "wan", "staid", "terse", "trite",
    "vapid", "tepid", "rabid", "fetid", "livid", "lurid", "lucid", "avid",
    "ardent", "fervent", "stoic", "sedate", "solemn", "grave", "stern", "austere",
    "stark", "bleak", "gaunt", "meager", "scant", "scanty", "paltry", "petty",
    "shoddy", "seamy", "sleazy", "tawdry", "kitschy", "corny", "hokey", "cheesy_no",
    "nerdy", "geeky", "dorky", "goofy_ok", "silly_ok", "funny_ok", "cheeky_ok",
    "grumpy_ok", "clumsy_ok", "spooky_ok", "chirpy_ok", "jumpy_ok", "ticklish",
    "handwritten", "meaty", "unfair", "unhappy", "unlucky", "unsafe", "unsure",
    "unwell", "unfit", "unkind", "unwise", "untrue", "unseen", "unknown",
}) - frozenset({
    "helpful_no", "precious_ok", "safe_ok", "stable_ok", "steady_ok", "active_ok", "honest_ok",
    "noble_ok", "royal_ok", "aquatic_ok", "marine_ok", "blank_ok", "fierce_ok",
    "bitter_ok", "sleepy_ok", "drowsy_ok", "spooky_ok", "silly_ok", "clumsy_ok",
    "soggy_ok", "mushy_ok", "soggy_no", "clumsy_no", "cheesy_ok", "nutty_ok",
    "peachy_ok", "tart_ok", "cheesy_no", "goofy_ok", "funny_ok", "cheeky_ok",
    "grumpy_ok", "chirpy_ok", "jumpy_ok", "clear_abs",
})

# Explicit positive storybook adjectives we definitely want considered (including everyday ones
# whose WordNet/SUBTLEX POS might be dual or whose Lanc/AoA is stellar!)
EXPLICIT_STORYBOOK_ADJS = frozenset({
    # Core everyday visual / sensory / size / temperature / shape / texture / color / material
    "hot", "warm", "cool", "cold", "icy", "frosty", "chilly", "snowy", "rainy",
    "sunny", "windy", "breezy", "gusty", "stormy", "foggy", "misty", "cloudy",
    "hazy", "overcast", "starry", "sunlit", "moonlit", "starlit", "wintry",
    "dry", "damp", "humid", "dewy", "wet_no", "soggy", "watery", "splashy",
    "big", "small", "tiny", "huge", "large", "little", "mini", "teeny",
    "giant", "gigantic", "massive", "enormous", "jumbo", "tall", "short",
    "long", "wide", "broad", "narrow", "thin", "slim", "slender", "thick",
    "deep", "shallow", "high", "low", "steep", "lofty", "grand", "vast",
    "heavy", "light", "airy", "hollow", "solid", "dense", "empty", "full",
    "round", "oval", "square", "flat", "straight", "bent", "crooked", "spiral",
    "zigzag", "circular", "triangular", "rectangular", "boxy", "pointy",
    "sharp", "blunt", "spiky", "prickly", "thorny", "bumpy", "lumpy", "chunky",
    "smooth", "sleek", "soft", "plush", "fluffy", "fuzzy", "woolly", "shaggy",
    "feathery", "silky", "velvety", "velvet", "cotton", "linen", "denim",
    "satin", "suede", "plaid", "tartan", "woven", "wooden", "marble", "concrete",
    "plastic", "metallic", "golden", "silver", "silvery", "copper", "bronze",
    "chrome", "ivory", "pearly", "crystal", "glassy", "stony", "rocky", "sandy",
    "muddy", "dusty", "mossy", "leafy", "grassy", "woodsy", "earthy", "floral",
    "flowery", "overgrown", "scaly", "wrinkly", "crinkly", "curly", "wavy",
    "frilly", "frizzy", "lacy", "floppy", "droopy", "stretchy", "bendy",
    "springy", "spongy", "rubbery", "elastic", "bouncy", "squishy", "wiggly",
    "wriggly", "squiggly", "sticky", "firm", "stiff", "sturdy", "tough",
    "fragile", "brittle", "delicate", "rough", "coarse", "grainy", "gritty",
    "chalky", "waxy", "soapy", "smoky", "rusty", "bubbly", "foamy", "frothy",
    "red", "blue", "green", "yellow", "orange", "purple", "pink", "brown",
    "white", "black", "tan", "beige", "navy", "teal", "aqua", "turquoise",
    "lilac", "violet", "indigo", "crimson", "scarlet", "maroon", "ruby",
    "amber", "jade", "coral", "slate", "pastel", "neon", "emerald", "azure",
    "ebony", "hazel", "rosy", "colorful", "bright", "shiny", "glossy",
    "sparkly", "glittery", "twinkly", "radiant", "luminous", "vivid", "pale",
    "dim", "dark", "shadowy", "shady", "dusky", "spotty", "calico", "striped_no",
    "new", "old", "young", "ancient", "antique", "vintage", "modern", "retro",
    "classic", "fresh", "open", "blank", "clean", "neat", "tidy", "pure",
    "pristine", "spotless", "cozy", "comfy", "snug", "quaint", "rustic",
    "fancy", "ornate", "lavish", "elegant", "graceful", "charming", "dainty",
    "splendid", "pretty", "lovely", "cute", "beautiful", "wonderful",
    "good", "nice", "awesome", "superb", "fantastic", "terrific", "stable",
    "adorable", "handsome", "magical", "magic", "mystic", "mythic", "festive",
    "cosmic", "lunar", "solar", "stellar", "scenic", "tropical", "polar",
    "arctic", "coastal", "alpine", "outdoor", "indoor", "underground", "undersea",
    "homemade", "handmade", "waterproof", "portable", "miniature", "iron",
    "fast", "quick", "swift", "speedy", "brisk", "slow", "steady", "lively",
    "loud", "noisy", "quiet", "silent", "musical", "mellow", "squeaky", "creaky",
    "calm", "peaceful", "serene", "placid", "gentle", "tender", "mild",
    "wild", "tame", "brave", "bold", "proud", "shy", "bashful", "curious",
    "clever", "smart", "wise", "witty", "happy", "cheerful", "cheery", "merry",
    "jolly", "joyful", "gleeful", "blissful", "playful", "friendly", "kind",
    "polite", "helpful", "honest", "loyal", "faithful", "eager", "alert",
    "watchful", "patient", "careful", "grateful", "thankful", "hopeful",
    "healthy", "heroic", "valiant", "gallant", "fearless", "daring",
    "energetic", "agile", "nimble", "athletic", "cuddly", "sleepy", "drowsy",
    "dreamy", "hungry", "thirsty", "lazy", "busy", "funny", "silly", "cheeky",
    "grumpy", "clumsy", "goofy", "spooky", "chirpy", "jumpy", "chatty",
    "crafty", "feisty", "scruffy", "snappy", "peppy", "perky", "plucky",
    "sweet", "sour", "bitter", "salty", "spicy", "tasty", "yummy", "tangy",
    "zesty", "minty", "fruity", "nutty", "cheesy", "crispy", "crunchy",
    "flaky", "crumbly", "chewy", "ripe", "toasty", "crusty", "soupy", "fizzy",
    "creamy", "buttery", "sugary", "garlicky", "peppery", "lemony", "syrupy",
    "savory", "hearty", "herbal", "tart", "peachy", "mushy", "edible",
    "secret", "hidden", "sunken", "mighty", "strong", "rich", "safe", "lucky",
    "royal", "regal", "noble", "stately", "precious", "fine", "crisp", "clear",
    "warm", "cool", "fiery", "toasty", "balmy", "frigid", "arid", "swampy",
    "marshy", "weedy", "knotty", "bushy", "compact", "roomy", "upright",
    "sloping", "tilted_no", "narrow", "solid", "sturdy", "stout", "hefty", "bulky",
}) - {"wet_no", "striped_no", "tilted_no"}

# Explicit Royal Order 1 Moods (animate-only!)
EXPANDED_MOOD_ONLY = set(A_MOOD_ONLY) | {
    "funny", "silly", "cheeky", "grumpy", "clumsy", "goofy", "chirpy",
    "jumpy", "watchful", "adorable", "energetic", "heroic", "helpful",
    "healthy", "friendly", "playful", "thirsty", "hungry", "sleepy",
    "drowsy", "cheerful", "grateful", "thankful", "hopeful", "chatty",
    "crafty", "handsome", "curious", "brave", "shy", "proud", "wise",
    "kind", "merry", "jolly", "joyful", "gleeful", "blissful", "clever",
    "smart", "eager", "alert", "lazy", "busy", "honest", "loyal",
    "faithful", "polite", "patient", "careful", "tame", "feisty", "agile",
    "nimble", "athletic", "cuddly", "bashful", "witty", "modest", "humble",
    "valiant", "gallant", "fearless", "daring", "perky", "peppy", "plucky",
    "dapper", "jaunty", "dreamy", "scruffy", "wiggly", "wriggly",
} - {"spooky", "spiny", "husky"}

# Explicit Royal Order 1 Universal (Opinion / Size / Age / Shape / Temperature / Weather / General State — comes FIRST in T3!)
EXPLICIT_R1_UNIV = set(A_ROYAL_1_UNIV) | {
    "good", "nice", "awesome", "superb", "fantastic", "terrific", "stable",
    "new", "open", "blank", "straight", "rich", "safe", "spooky", "floppy",
    "hot", "warm", "cool", "cold", "icy", "frosty", "chilly", "dry", "damp",
    "sunny", "rainy", "snowy", "windy", "breezy", "gusty", "stormy", "foggy",
    "misty", "cloudy", "hazy", "overcast", "starry", "sunlit", "moonlit",
    "starlit", "wintry", "circular", "triangular", "rectangular", "zigzag",
    "spiral", "pointy", "bent", "crooked", "boxy", "upright", "sunken",
    "empty", "full", "massive", "gigantic", "jumbo", "teeny", "teensy",
    "miniature", "colossal", "immense", "chunky", "bulky", "hefty", "compact",
    "roomy", "slender", "dense", "solid", "hollow", "ancient", "antique",
    "vintage", "modern", "classic", "retro", "beautiful", "wonderful",
    "magical", "magic", "festive", "scenic", "ornate", "lavish", "elegant",
    "graceful", "dainty", "splendid", "delicate", "pleasant", "peaceful",
    "pristine", "spotless", "comfy", "snug", "quaint", "rustic", "regal",
    "stately", "lofty", "majestic", "brilliant", "vibrant", "radiant",
    "lively", "speedy", "swift", "brisk", "steady", "bouncy", "stretchy",
    "bendy", "springy", "wobbly", "droopy", "sturdy", "tough", "firm",
    "fragile", "brittle", "portable", "handheld", "squeaky", "creaky",
    "quiet", "silent", "loud", "noisy", "calm", "clear", "clean", "neat",
    "tidy", "fresh", "pure", "fine", "crisp", "soft", "smooth", "rough",
    "sharp", "blunt", "secret", "hidden", "mighty", "strong", "grand",
    "royal", "fancy", "pretty", "lovely", "cute", "big", "small", "tiny",
    "huge", "large", "little", "mini", "tall", "short", "long", "wide",
    "broad", "narrow", "thin", "slim", "deep", "shallow", "high", "low",
    "steep", "vast", "heavy", "light", "fast", "slow", "quick", "old",
    "round", "square", "flat", "oval", "bold", "mild", "tender", "faint",
} - EXPANDED_MOOD_ONLY

# Explicit Royal Order 2 Food/Drink Taste & Culinary Texture (food/plant-only!)
EXPANDED_TASTE_ONLY = set(A_TASTE_ONLY) | {
    "sweet", "sour", "bitter", "salty", "spicy", "tasty", "yummy", "tangy",
    "zesty", "minty", "fruity", "nutty", "cheesy", "crispy", "crunchy",
    "flaky", "crumbly", "chewy", "ripe", "toasty", "crusty", "soupy",
    "fizzy", "creamy", "buttery", "sugary", "garlicky", "peppery", "lemony",
    "syrupy", "savory", "hearty", "herbal", "tart", "peachy", "mushy",
    "edible", "malty", "roasty",
}

# Explicit Royal Order 2 Universal (Color / Material / Texture / Light-Finish / Origin — comes SECOND in T3!)
EXPLICIT_R2_UNIV = frozenset({
    # Colors
    "red", "blue", "green", "yellow", "orange", "purple", "pink", "brown",
    "white", "black", "tan", "beige", "khaki", "navy", "teal", "aqua",
    "turquoise", "lilac", "violet", "indigo", "cobalt", "crimson", "scarlet",
    "maroon", "ruby", "amber", "jade", "coral", "slate", "mauve", "pastel",
    "neon", "emerald", "azure", "ebony", "hazel", "topaz", "chrome", "rosy",
    "auburn", "russet", "sepia", "umber", "ivory", "pearly", "golden",
    "silver", "silvery", "copper", "bronze", "brassy", "inky", "calico",
    "spotty", "colorful", "magenta", "bluish", "reddish", "greenish",
    # Materials, substances & fabrics
    "wooden", "marble", "concrete", "plastic", "metallic", "iron", "ceramic",
    "cotton", "linen", "denim", "velvet", "velvety", "satin", "suede",
    "silky", "silken", "woolly", "plaid", "tartan", "woven", "glassy",
    "crystal", "quartz", "bamboo", "mineral", "stony", "rocky", "sandy",
    "muddy", "dusty", "mossy", "leafy", "grassy", "woodsy", "earthy",
    "floral", "flowery", "rubbery", "elastic", "papery", "tinny", "steely",
    "chalky", "waxy", "soapy", "smoky", "ashy", "ashen", "sooty", "rusty",
    "scaly", "feathery", "fuzzy", "fluffy", "shaggy", "bushy", "plush",
    "foamy", "frothy", "bubbly", "watery", "splashy", "soggy", "sticky",
    "spiky", "spiny", "prickly", "thorny", "bumpy", "lumpy", "knotty",
    "grainy", "gritty", "coarse", "powdery", "spongy", "puffy", "squishy",
    "stringy", "curly", "wavy", "wrinkly", "crinkly", "frilly", "frizzy",
    "lacy", "sleek", "slick", "frozen", "liquid", "molten", "fragrant",
    "murky", "blurry", "choppy", "patchy", "streaky", "twisty", "wispy",
    "wiry", "husky", "oaken", "pebbly",
    # Surface light / finish
    "bright", "shiny", "glossy", "sparkly", "glittery", "twinkly", "dark",
    "dim", "pale", "dusky", "shady", "shadowy", "fiery", "luminous",
    # Origin / Craft / Habitat / Sound
    "homemade", "handmade", "waterproof", "musical", "tuneful", "melodic",
    "rhythmic", "sonic", "electric", "medieval", "historic", "autumn",
    "northern", "southern", "eastern", "western", "lunar", "solar", "cosmic",
    "stellar", "astral", "galactic", "aquatic", "marine", "oceanic",
    "tropical", "tropic", "polar", "arctic", "alpine", "coastal", "inland",
    "outdoor", "indoor", "underground", "undersea", "woodland", "volcanic",
    "swampy", "marshy", "hilly", "weedy", "overgrown", "rural", "urban",
    "natural", "organic", "glacial", "arid", "frigid", "balmy", "humid",
    "dewy", "chill", "nippy", "fertile", "artistic", "jazzy", "sporty",
    "regional", "restful", "tidal", "celestial", "nautical", "ambient",
    "artisan", "angular", "conical", "vertical", "drafty", "shaky", "jerky",
    "cushy", "snappy", "clunky", "stumpy", "idle", "zippy", "mellow",
})

# Three surgical low-value noun yields to unlock iconic 10yo everyday adjectives:
# `suite` (#1441) -> `sweet`, `strait` (#3078) -> `straight`, `ion` (#4792) -> `iron`!
YIELD_OBSCURE_NOUNS = frozenset({"suite", "strait", "ion"})


@torch.no_grad()
def run_gpt2_4axis_adj_probes(words: list[str]) -> dict[str, dict[str, float]]:
    """Run fast, exact, batched 4-Axis GPT-2 diagnostic probes on all candidate adjectives.

    Caches output to `data/cache/norms/gpt2_adj_probes_v1_<hash>.npz` (~25-35s on CPU).
    """
    sig = hashlib.sha256(("\n".join(words)).encode("utf-8")).hexdigest()[:12]
    cache_path = NORMS_DIR / f"gpt2_adj_probes_v1_{sig}.npz"
    if cache_path.exists():
        print(f"Loading cached GPT-2 4-axis adj probes from {cache_path.name}...")
        data = np.load(cache_path)
        keys = [k for k in data.files]
        return {w: {k: float(data[k][i]) for k in keys} for i, w in enumerate(words)}

    print(f"Running offline GPT-2 4-Axis adjective prober on {len(words)} candidates...")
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

    INANIM_N_IDS = single_tok_ids([
        " basket", " lantern", " cabin", " table", " bridge", " boat", " box",
        " hat", " coat", " stone", " garden", " river", " mountain", " cup",
        " blanket", " lamp", " pillow", " fence", " road", " clock", " chair",
        " roof", " wall", " mirror", " house", " door", " book", " bucket",
    ])
    ANIM_N_IDS = single_tok_ids([
        " fox", " bear", " owl", " rabbit", " cat", " dog", " frog", " duck",
        " mouse", " bird", " wolf", " deer", " puppy", " kitten", " squirrel",
        " horse", " turtle", " monkey", " lion", " panda",
    ])
    FOOD_N_IDS = single_tok_ids([
        " apple", " pie", " soup", " bread", " cake", " cheese", " peach",
        " pear", " honey", " berry", " cookie", " milk", " tea", " juice",
        " lemon", " candy", " muffin", " butter", " chocolate", " fruit",
    ])
    ABS_N_IDS = single_tok_ids([
        " idea", " plan", " problem", " rule", " fact", " issue", " story",
        " question", " reason", " law", " choice", " system", " method",
        " case", " moment", " theory", " policy", " point", " factor",
    ])
    R2_ANCHOR_IDS = single_tok_ids([
        " wooden", " red", " blue", " green", " brown", " white", " black",
        " golden", " silver", " stone", " glass", " metal", " plastic", " cotton",
    ])
    END_IDS = single_tok_ids([".", ",", "!"])

    def topk_mean_cols(lp: torch.Tensor, ids: list[int], k: int = 4) -> np.ndarray:
        sub = lp[:, ids]
        vals, _ = torch.topk(sub, k=min(k, sub.shape[1]), dim=-1)
        return vals.mean(dim=-1).numpy()

    def logsumexp_cols(lp: torch.Tensor, ids: list[int]) -> np.ndarray:
        return torch.logsumexp(lp[:, ids], dim=-1).numpy()

    def score_prefix_to_words(prefixes: list[str], word_list: list[str]) -> np.ndarray:
        w_toks = [tok.encode(" " + w, add_special_tokens=False) for w in word_list]
        by_len: dict[int, list[int]] = {}
        for idx, t in enumerate(w_toks):
            by_len.setdefault(len(t), []).append(idx)
        res = np.zeros((len(prefixes), len(word_list)), dtype=np.float32)
        for pi, pref in enumerate(prefixes):
            p_ids = tok.encode(pref, add_special_tokens=False)
            p_t = torch.tensor([p_ids], dtype=torch.long)
            out0 = model(input_ids=p_t, use_cache=True)
            lp0 = torch.log_softmax(out0.logits[0, -1, :], dim=-1)
            if 1 in by_len:
                idxs = by_len[1]
                t0s = [w_toks[i][0] for i in idxs]
                res[pi, idxs] = lp0[t0s].numpy()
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
                    res[pi, chunk] = lps.gather(-1, tgt).squeeze(-1).sum(dim=-1).numpy()
        return res

    def last_tok_logprobs(texts: list[str], batch_size: int = 96) -> torch.Tensor:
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

    # PASS 1: Exact prefix log P(a | prefix) for Attributive, Predicative, and Post-R1 (R2 position!)
    attr_prefs = ["The", "A clear picture of a", "A vivid painting of the"]
    pred_prefs = ["The box was", "The fox was", "The apple was"]
    after_r1_prefs = ["The big", "The small", "The tiny", "The old", "The cute", "The tall"]
    all_prefs = attr_prefs + pred_prefs + after_r1_prefs
    p_scores = score_prefix_to_words(all_prefs, words)

    off = 0
    attr_a_lp = p_scores[off : off + len(attr_prefs)].mean(axis=0); off += len(attr_prefs)
    pred_a_lp = p_scores[off : off + len(pred_prefs)].max(axis=0); off += len(pred_prefs)
    after_r1_lp = p_scores[off : off + len(after_r1_prefs)].mean(axis=0); off += len(after_r1_prefs)

    # PASS 2: Next-token concrete noun distribution after "The {a}" and "A painting of the {a}"
    lp_the_a = last_tok_logprobs([f"The {w}" for w in words])
    lp_pic_a = last_tok_logprobs([f"A painting of the {w}" for w in words])
    inanim_n_lp = 0.5 * (topk_mean_cols(lp_the_a, INANIM_N_IDS, k=5) + topk_mean_cols(lp_pic_a, INANIM_N_IDS, k=5))
    anim_n_lp = 0.5 * (topk_mean_cols(lp_the_a, ANIM_N_IDS, k=4) + topk_mean_cols(lp_pic_a, ANIM_N_IDS, k=4))
    food_n_lp = 0.5 * (topk_mean_cols(lp_the_a, FOOD_N_IDS, k=4) + topk_mean_cols(lp_pic_a, FOOD_N_IDS, k=4))
    abs_n_lp = topk_mean_cols(lp_the_a, ABS_N_IDS, k=4)
    # Royal Order 1 signal: how well does a color/material R2 adjective follow "The {a}"? (e.g. "The tiny wooden", "The big red")
    before_r2_lp = topk_mean_cols(lp_the_a, R2_ANCHOR_IDS, k=3)
    del lp_the_a, lp_pic_a

    # PASS 3: Predicative sentence-end check ("The fox was {a}" / "The box was {a}")
    lp_pred_fox = last_tok_logprobs([f"The fox was {w}" for w in words])
    lp_pred_box = last_tok_logprobs([f"The box was {w}" for w in words])
    pred_end_lp = np.maximum(logsumexp_cols(lp_pred_fox, END_IDS), logsumexp_cols(lp_pred_box, END_IDS))
    del lp_pred_fox, lp_pred_box

    best_conc_n_lp = np.maximum(np.maximum(inanim_n_lp, anim_n_lp), food_n_lp)
    attr_total_lp = attr_a_lp + best_conc_n_lp
    pred_total_lp = pred_a_lp + pred_end_lp
    attr_vs_pred = attr_total_lp - pred_total_lp
    conc_vs_abs = best_conc_n_lp - abs_n_lp
    r1_vs_r2 = (attr_a_lp + before_r2_lp) - (after_r1_lp + best_conc_n_lp)
    anim_vs_inanim = anim_n_lp - inanim_n_lp
    food_vs_inanim = food_n_lp - np.maximum(inanim_n_lp, anim_n_lp)

    arrays = {
        "attr_a_lp": attr_a_lp,
        "pred_a_lp": pred_a_lp,
        "after_r1_lp": after_r1_lp,
        "before_r2_lp": before_r2_lp,
        "inanim_n_lp": inanim_n_lp,
        "anim_n_lp": anim_n_lp,
        "food_n_lp": food_n_lp,
        "abs_n_lp": abs_n_lp,
        "best_conc_n_lp": best_conc_n_lp,
        "attr_total_lp": attr_total_lp,
        "pred_total_lp": pred_total_lp,
        "attr_vs_pred": attr_vs_pred,
        "conc_vs_abs": conc_vs_abs,
        "r1_vs_r2": r1_vs_r2,
        "anim_vs_inanim": anim_vs_inanim,
        "food_vs_inanim": food_vs_inanim,
    }
    np.savez_compressed(cache_path, **arrays)
    print(f"  GPT-2 4-Axis adj probes finished in {time.time() - t0:.1f}s -> cached at {cache_path.name}")
    return {w: {k: float(v[i]) for k, v in arrays.items()} for i, w in enumerate(words)}


def build_adjs_dataset() -> tuple[list[dict], dict[str, int]]:
    subtlex_uk = build_or_load_subtlex_uk()
    kuperman = load_kuperman_aoa()
    prevalence = load_brysbaert_prevalence_2019()
    brys = load_brysbaert(RAW_DIR / "brysbaert_concreteness.tsv")
    lancaster = load_lancaster()
    cmu = load_cmudict(RAW_DIR / "cmudict.dict")

    # Parse WordNet single-word adjectives
    wn_adjs: set[str] = set()
    with zipfile.ZipFile(WN_ZIP) as zf:
        for line in zf.read("wordnet/index.adj").decode("utf-8").splitlines():
            if not line or line.startswith(" "):
                continue
            w = line.split()[0].lower()
            if ASCII_ADJ_RE.match(w):
                wn_adjs.add(w)

    # Load current wordlists for status tracking & cross-slot collision checking
    v032_adjs = (GEN_DIR / "adj.txt").read_text(encoding="utf-8").splitlines()
    v032_idx = {w: i for i, w in enumerate(v032_adjs)}
    preps = (GEN_DIR / "prep.txt").read_text(encoding="utf-8").splitlines()
    verbs = (GEN_DIR / "verb.txt").read_text(encoding="utf-8").splitlines()
    verbs_intr = (GEN_DIR / "verb_intr.txt").read_text(encoding="utf-8").splitlines()
    nouns = (GEN_DIR / "noun.txt").read_text(encoding="utf-8").splitlines()

    def v032_block(i: int) -> str:
        if i < 115: return f"v032_r1_prime#{i}"
        if i < 170: return f"v032_r1_t23#{i}"
        if i < 205: return f"v032_mood_prime#{i}"
        if i < 220: return f"v032_mood_t23#{i}"
        if i < 340: return f"v032_r2_prime#{i}"
        if i < 410: return f"v032_r2_t23#{i}"
        if i < 430: return f"v032_taste_prime#{i}"
        if i < 440: return f"v032_taste_t23#{i}"
        return f"v032_t4#{i}"

    # Strictly protect: preps, verbs, verbs_intr, ALL 345 verified animals, AND all Tier 1-3 nouns
    # EXCEPT the 2 explicit surgical yields (`suite` -> `sweet`, `strait` -> `straight`)!
    locked_words: set[str] = set(preps) | set(verbs) | set(verbs_intr) | (set(nouns) - YIELD_OBSCURE_NOUNS)
    locked_prons: dict[str, str] = {}
    for sl, lst in [
        ("prep", preps),
        ("verb", verbs),
        ("vi", verbs_intr),
        ("anim", nouns[:345]),
        ("noun", [n for n in nouns[345:] if n not in YIELD_OBSCURE_NOUNS]),
    ]:
        for w in lst:
            pr = cmu.get(w)
            if pr:
                for k in uk_rp_keys(pr):
                    locked_prons.setdefault(k, f"{sl}:{w}")

    # Assemble candidate universe: all WordNet adjs + all existing adj.txt + explicit storybook adjs
    universe = wn_adjs | set(v032_adjs) | EXPLICIT_STORYBOOK_ADJS

    rejected: dict[str, int] = {}
    def rej(r: str) -> None:
        rejected[r] = rejected.get(r, 0) + 1

    pre_cands: list[tuple[str, dict]] = []
    for w in sorted(universe):
        in_v032 = w in v032_idx
        if w in ADJ_HARD_BANS and w not in EXPLICIT_STORYBOOK_ADJS:
            rej("hard_ban")
            continue
        if not ASCII_ADJ_RE.match(w) or not is_valid_adj(w):
            rej("invalid_adj_orthography_or_safety")
            continue
        if w in locked_words:
            rej("collides_locked_word")
            continue
        pr = cmu.get(w)
        if pr:
            coll = next((locked_prons[k] for k in uk_rp_keys(pr) if k in locked_prons), None)
            if coll is not None:
                rej(f"homophone_{coll.split(':')[0]}")
                continue

        uk = subtlex_uk.get(w, {})
        kup = kuperman.get(w, {})
        prev = prevalence.get(w, {})
        br = brys.get(w)
        la = lancaster.get(w, {})

        cbbc_f = uk.get("cbbc_freq", 0)
        cb_f = uk.get("cbeebies_freq", 0)
        kids_freq = cbbc_f + cb_f
        kids_cd = uk.get("cbbc_cd", 0) + uk.get("cbeebies_cd", 0)
        cbbc_zipf = uk.get("cbbc_zipf", 0.0)
        cb_zipf = uk.get("cbeebies_zipf", 0.0)
        kids_zipf = max(cbbc_zipf, cb_zipf)
        uk_zipf = uk.get("uk_zipf", 0.0)
        uk_dom_pos = uk.get("uk_dom_pos", "")

        aoa = kup.get("aoa")
        prev_pk = prev.get("prev_pk")
        us_zipf = prev.get("us_zipf", 0.0)
        conc_m = br["conc"] if br else None
        conc_sd = br["conc_sd"] if br else None
        brys_pk = br["pk"] if br else None
        brys_pos = br["pos"] if br else ""

        lanc_vis = la.get("vis", 0.0)
        lanc_hap = la.get("hap", 0.0)
        lanc_aud = la.get("aud", 0.0)
        lanc_gust = la.get("gust", 0.0)
        lanc_olf = la.get("olf", 0.0)
        lanc_max_p = la.get("max_p", 0.0)
        # External-sensory perceptual strength (excludes pure internal Interoceptive feelings unless mood!)
        lanc_ext_p = max(lanc_vis, lanc_hap, lanc_aud, lanc_gust, lanc_olf)
        dom_p = la.get("dom_p", "")

        strict_pk = prev_pk if prev_pk is not None else (brys_pk if brys_pk is not None else (kup.get("aoa_pk") or 0.0))

        # Reject strongly non-adjective surface POS (unless explicit storybook or already in v032)
        if uk_dom_pos not in ("adjective", "") and w not in EXPLICIT_STORYBOOK_ADJS and not in_v032:
            if brys_pos != "Adjective":
                rej("non_adj_pos")
                continue

        # 10-Year-Old Recognizability Multi-Signal Rule (UK CBBC/CBeebies + US Kuperman AoA + Brysbaert Prevalence)
        path_a = (
            (aoa is not None and aoa <= 9.6 and strict_pk >= 0.88 and (kids_cd >= 2 or us_zipf >= 2.5 or uk_zipf >= 2.5))
            or (aoa is not None and aoa <= 10.5 and kids_cd >= 8 and strict_pk >= 0.85)
        )
        path_b = (
            (kids_cd >= 10 and strict_pk >= 0.86 and (aoa is None or aoa <= 11.2))
            or (kids_cd >= 20 and strict_pk >= 0.80)
        )
        path_c = (
            strict_pk >= 0.94
            and lanc_ext_p >= 3.30
            and (aoa is None or aoa <= 10.8)
            and (kids_freq >= 2 or us_zipf >= 2.6 or uk_zipf >= 2.6)
        )
        passes_10yo = path_a or path_b or path_c

        # Generous expansion-first tail: keep any clean familiar adjective (AoA <= 12.8, pk >= 0.84) or existing v032
        passes_tail = (
            strict_pk >= 0.86
            and (aoa is None or aoa <= 12.5)
            and (kids_cd >= 2 or us_zipf >= 2.4 or uk_zipf >= 2.4)
            and (lanc_ext_p >= 2.90 or (conc_m is not None and conc_m >= 3.10))
        )
        if not (passes_10yo or passes_tail or in_v032 or w in EXPLICIT_STORYBOOK_ADJS):
            rej("below_threshold")
            continue

        # Require perceptual/visual concreteness unless explicit mood or already in v032
        if not in_v032 and w not in EXPLICIT_STORYBOOK_ADJS:
            if lanc_ext_p < 2.85 and (conc_m is None or conc_m < 3.00):
                rej("low_perceptual_imagery")
                continue

        pre_cands.append((w, {
            "word": w,
            "in_v032": in_v032,
            "v032_status": v032_block(v032_idx[w]) if in_v032 else "new_discovery",
            "passes_10yo": passes_10yo,
            "paths": "".join(["A" if path_a else "", "B" if path_b else "", "C" if path_c else ""]),
            "aoa": aoa,
            "kids_freq": kids_freq,
            "kids_cd": kids_cd,
            "cbbc_zipf": cbbc_zipf,
            "cbeebies_zipf": cb_zipf,
            "kids_zipf": kids_zipf,
            "uk_zipf": uk_zipf,
            "uk_dom_pos": uk_dom_pos,
            "prev_pk": prev_pk,
            "strict_pk": strict_pk,
            "us_zipf": us_zipf,
            "conc_m": conc_m,
            "conc_sd": conc_sd,
            "lanc_vis": lanc_vis,
            "lanc_hap": lanc_hap,
            "lanc_aud": lanc_aud,
            "lanc_gust": lanc_gust,
            "lanc_max_p": lanc_max_p,
            "lanc_ext_p": lanc_ext_p,
            "dom_p": dom_p,
            "in_cmu": w in cmu,
            "syl": syllable_count(w, cmu),
            "tricky": is_spelling_tricky(w),
        }))

    print(f"Pre-filtered adjective candidates sent to GPT-2 4-Axis Prober: {len(pre_cands)}")
    gpt = run_gpt2_4axis_adj_probes([w for w, _ in pre_cands])

    # Classify each adjective into exact Royal Order + Guardrail block:
    #   R1_UNIV  (Opinion / Size / Age / Shape / General State — comes FIRST)
    #   R1_MOOD  (Animate-Only Personality / Mood — comes FIRST, Animate N ONLY)
    #   R2_UNIV  (Color / Material / Texture / Weather / Pattern / Origin — comes SECOND)
    #   R2_TASTE (Food / Drink Taste & Culinary Texture — comes SECOND, Food/Plant N ONLY)
    rows: list[dict] = []
    for w, m in pre_cands:
        g = gpt[w]

        # Attributive & Concrete-Noun GPT-2 Quality Gates (only filter NEW uncurated discoveries aggressively;
        # keep existing clean v032 words tracked & ranked honestly!)
        if not m["in_v032"] and w not in EXPLICIT_STORYBOOK_ADJS:
            if g["attr_vs_pred"] < -3.5:
                rej("predicative_only_gpt2")
                continue
            if g["conc_vs_abs"] < -0.4:
                rej("abstract_noun_modifier_gpt2")
                continue
            if g["attr_total_lp"] < -19.5:
                rej("low_attributive_fluency")
                continue

        # Block classification (curated anchors first, GPT-2 empirical axes for new discoveries!)
        if w in EXPANDED_TASTE_ONLY or (w not in EXPLICIT_R2_UNIV and w not in EXPLICIT_R1_UNIV and g["food_vs_inanim"] >= 1.5 and m["lanc_gust"] >= 2.8):
            adj_class = "R2_TASTE"
        elif w in EXPANDED_MOOD_ONLY or (w not in EXPLICIT_R2_UNIV and w not in EXPLICIT_R1_UNIV and g["anim_vs_inanim"] >= 1.6):
            adj_class = "R1_MOOD"
        elif w in EXPLICIT_R1_UNIV:
            adj_class = "R1_UNIV"
        elif w in EXPLICIT_R2_UNIV:
            adj_class = "R2_UNIV"
        else:
            # Data-driven Royal Order split via GPT-2!
            adj_class = "R1_UNIV" if g["r1_vs_r2"] >= -0.4 else "R2_UNIV"

        # Composite 10-Year-Old Storybook Adjective Score (rewards simplicity, familiarity, visual/sensory vividness & fluency!)
        eff_aoa = m["aoa"] if m["aoa"] is not None else (8.2 if m["kids_cd"] >= 15 else 10.2)
        aoa_pts = max(0.0, 12.5 - eff_aoa) * 3.0
        kids_pts = min(15.0, m["kids_zipf"] * 3.0) + min(12.0, math.log1p(m["kids_cd"]) * 2.4)
        prev_pts = (m["strict_pk"] - 0.75) * 28.0
        # Lancaster Perceptual Imagery (Visual / Haptic / Auditory / Gustatory!)
        sens_val = m["lanc_max_p"] if adj_class == "R1_MOOD" else m["lanc_ext_p"]
        lanc_pts = (sens_val - 2.3) * 8.0 + (m["lanc_vis"] - 2.2) * 2.5
        conc_pts = ((m["conc_m"] or 3.3) - 2.6) * 4.5
        syl_pts = 8.0 if m["syl"] == 1 else (5.5 if m["syl"] == 2 else (1.5 if m["syl"] == 3 else -6.0))
        len_pen = max(0, len(w) - 8) * 1.1 + (6.0 if m["tricky"] else 0.0) + (0.0 if m["in_cmu"] else 6.0)
        fluency_pts = max(-10.0, min(14.0, (g["attr_total_lp"] + 16.5) * 1.6 + min(5.0, g["conc_vs_abs"] * 1.8)))
        tier10_bonus = 18.0 if m["passes_10yo"] else -16.0
        # Mild bonus for crisp concrete physical/visual words over vague ones
        if w in EXPLICIT_STORYBOOK_ADJS:
            fluency_pts += 4.0

        score = aoa_pts + kids_pts + prev_pts + lanc_pts + conc_pts + syl_pts + fluency_pts + tier10_bonus - len_pen

        rows.append({
            "word": w,
            "adj_class": adj_class,
            "score": round(score, 2),
            "passes_10yo": 1 if m["passes_10yo"] else 0,
            "paths": m["paths"],
            "aoa": round(m["aoa"], 2) if m["aoa"] is not None else None,
            "kids_freq": m["kids_freq"],
            "kids_cd": m["kids_cd"],
            "cbbc_zipf": round(m["cbbc_zipf"], 2),
            "cbeebies_zipf": round(m["cbeebies_zipf"], 2),
            "prev_pk": round(m["prev_pk"], 3) if m["prev_pk"] is not None else None,
            "us_zipf": round(m["us_zipf"], 2),
            "uk_zipf": round(m["uk_zipf"], 2),
            "conc_m": round(m["conc_m"], 2) if m["conc_m"] is not None else None,
            "lanc_vis": round(m["lanc_vis"], 2),
            "lanc_ext_p": round(m["lanc_ext_p"], 2),
            "lanc_max_p": round(m["lanc_max_p"], 2),
            "dom_p": m["dom_p"],
            "gpt_attr_lp": round(g["attr_total_lp"], 2),
            "gpt_attr_vs_pred": round(g["attr_vs_pred"], 2),
            "gpt_conc_vs_abs": round(g["conc_vs_abs"], 2),
            "gpt_r1_vs_r2": round(g["r1_vs_r2"], 2),
            "gpt_anim_vs_inanim": round(g["anim_vs_inanim"], 2),
            "gpt_food_vs_inanim": round(g["food_vs_inanim"], 2),
            "in_cmu": 1 if m["in_cmu"] else 0,
            "syl": m["syl"],
            "v032_status": m["v032_status"],
        })

    cls_ord = {"R1_UNIV": 0, "R1_MOOD": 1, "R2_UNIV": 2, "R2_TASTE": 3}
    rows.sort(key=lambda r: (cls_ord[r["adj_class"]], -r["score"], r["word"]))
    return rows, rejected


def main() -> None:
    t0 = time.time()
    rows, rejected = build_adjs_dataset()

    out_tsv = GEN_DIR / "adjs_scored.tsv"
    cols = [
        "rank", "word", "adj_class", "score", "passes_10yo", "paths",
        "aoa", "kids_freq", "kids_cd", "cbbc_zipf", "cbeebies_zipf",
        "prev_pk", "us_zipf", "uk_zipf", "conc_m", "lanc_vis", "lanc_ext_p",
        "lanc_max_p", "dom_p", "gpt_attr_lp", "gpt_attr_vs_pred",
        "gpt_conc_vs_abs", "gpt_r1_vs_r2", "gpt_anim_vs_inanim",
        "gpt_food_vs_inanim", "in_cmu", "syl", "v032_status",
    ]
    lines = ["\t".join(cols)]
    by_cls_rk: dict[str, int] = {}
    for r in rows:
        c = r["adj_class"]
        by_cls_rk[c] = by_cls_rk.get(c, 0) + 1
        vals = [str(by_cls_rk[c])] + ["" if r[k] is None else str(r[k]) for k in cols[1:]]
        lines.append("\t".join(vals))
    out_tsv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"\n=== 10-YEAR-OLD ADJECTIVE LEXICON AUDIT ({len(rows)} TOTAL in {time.time() - t0:.1f}s) ===")
    print("Rejection breakdown:", dict(sorted(rejected.items(), key=lambda x: -x[1])))
    for cls, lim in [("R1_UNIV", 165), ("R1_MOOD", 60), ("R2_UNIV", 165), ("R2_TASTE", 35)]:
        sub = [r for r in rows if r["adj_class"] == cls]
        n10 = sum(r["passes_10yo"] for r in sub)
        print(f"  {cls:8s}: {len(sub):4d} total | {n10:4d} pass 10yo gate")

    for cls, show_n in [("R1_UNIV", 165), ("R1_MOOD", 60), ("R2_UNIV", 165), ("R2_TASTE", 35)]:
        sub = [r for r in rows if r["adj_class"] == cls]
        print(f"\n--- TOP {show_n} {cls} ---")
        for i, r in enumerate(sub[:show_n], 1):
            print(
                f"  #{i:3d} {r['word']:12s} | sc={r['score']:5.1f} | 10yo={r['passes_10yo']} | "
                f"AoA={str(r['aoa']):>5s} | cd={r['kids_cd']:4d} | extP={r['lanc_ext_p']:.2f} | "
                f"c-a={r['gpt_conc_vs_abs']:+5.2f} | {r['v032_status']}"
            )


if __name__ == "__main__":
    main()
