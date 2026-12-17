"""Generate scored wordlist experiment candidates (A, B, C, D) in data/eval/experiments/
without touching live data/generated/ wordlists.

Candidates:
  A_stats         : 750 Adj x 600 Verb(-ed) x 4700/8500 Noun — pure statistical scoring
                    (actual verb-form/verb-stem SUBTLEX, brevity, syllables, Percent_known,
                    concreteness, zero archaic web2 gibberish in Ocean).
  B_slotfit       : 750 Adj x 600 Verb(-ed) x 4700/8500 Noun — stats + slot-fit &
                    combinatorial generality scoring (removes awkward/narrow verbs like
                    sided/roofed/tabled/zoned, narrow adjs like conic/awash/baroque,
                    and remaining human/abstract nouns).
  C_slotfit_irreg : 750 Adj x 600 Verb (545 -ed + ~55 short unambiguous irregular past
                    verbs like found/built/caught/held/kept/made/sold/took/gave/wore)
                    x 4700/8500 Noun — replaces the 55 weakest -ed verbs with short
                    everyday irregular past verbs.
  D_slotfit_rebal : 850 Adj x 600 Verb(-ed) x 4350/8050 Noun — same slot-fit scoring
                    as B, rebalanced to drop the bottom 350 Land + 450 Ocean nouns.
"""

from __future__ import annotations

import csv
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))

from build_adjs import CORE_PRIME_ADJS, SECONDARY_ADJS
from build_nouns import EXTRA_NOUN_BLOCKLIST, OBJECT_PRIORITY, OCEAN_TECH_PRIORITY
from build_verbs import EXTRA_VERB_BLOCKLIST, TRANSITIVE_ED_VERBS
from word_filters import (
    ALLOWED_SINGULAR_S_NOUNS,
    SAFETY_BANNED,
    deduplicate_phonetic,
    is_safe,
    is_uk_us_divergent,
    is_valid_adj,
    is_valid_noun,
    is_valid_verb,
    load_cmudict,
)

BRYSBAERT = ROOT / "data/raw/brysbaert_concreteness.tsv"
CMU = ROOT / "data/raw/cmudict.dict"
ANIMALS_FILE = ROOT / "data/generated/animals.txt"
EXP_ROOT = ROOT / "data/eval/experiments"

VOWEL_PHONES = {
    "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY",
    "IH", "IY", "OW", "OY", "UH", "UW",
}

# Narrow / awkward / denominal / bureaucratic / modal-stem-inflated verbs that fail combinatorial slot-fit
NARROW_OR_AWKWARD_VERBS = {
    "canned", "willed", "mayed", "musted",
    "sided", "roofed", "windowed", "seconded", "tabled", "zoned", "breaded",
    "jacketed", "pocketed", "tented", "tubed", "badged", "carpeted", "dished",
    "termed", "zeroed", "phased", "ticketed", "carded", "palmed", "shelled",
    "walled", "homed", "worded", "sunned", "quartered", "fielded", "stationed",
    "schooled", "headed", "backed", "willed", "stilled", "suited", "banked",
    "voiced", "winged", "ported", "housed", "grounded", "booked", "crowned",
    "darned", "weathered", "credited", "warranted", "cited", "deemed", "billed",
    "clouded", "wheeled", "shouldered", "sectioned", "distanced", "tanked",
    "ducked", "penned", "belted", "decked", "pulsed", "ranged", "sandwiched",
    "routed", "championed", "cured", "chipped", "thinned", "sported", "scripted",
    "detailed", "committed", "contested", "titled", "bounded", "primed",
    "surfaced", "expressed", "exercised", "provided", "demanded", "toned",
    "identified", "performed", "powdered", "geared", "advanced", "striped",
    "netted", "hooded", "earned", "hosted", "influenced", "warded", "costumed",
    "responded", "attended", "countered", "operated", "panned", "advised",
    "assigned", "permitted", "dulled", "vaulted", "hailed", "logged", "weeded",
    "engineered", "reckoned", "profited", "deposited", "required", "lectured",
    "summed", "tensed", "assumed", "approved", "included", "conducted",
    "registered", "reversed", "booted", "paged", "projected", "crowded",
    "marketed", "blessed", "rented", "proofed", "issued", "craned", "hired",
    "contracted", "licensed", "squared", "braved", "spared", "survived",
    "styled", "scheduled", "sourced", "processed", "wired", "gardened",
    "engaged", "plated", "outfitted", "directed", "intended", "valued",
    "managed", "skipped", "refused", "convinced", "assured", "challenged",
    "loaned", "masked", "recalled", "trailed", "eased", "fashioned", "supplied",
    "smoothed", "rewarded", "comforted", "described", "wiped", "reviewed",
    "confirmed", "replaced", "monitored", "prevented", "limited", "proposed",
    "maintained", "awarded", "paraded", "profiled", "scouted", "exhausted",
    "commented", "hatched", "tasked", "informed", "related", "hollowed",
    "supposed", "mined", "numbered", "changed", "married", "excused", "caused",
    "faced", "handed", "phoned", "ended", "started", "walked", "lined",
    "questioned", "answered", "hurried", "cleared", "perfected", "ordered",
    "promised", "powered", "teamed", "planned", "dated", "pictured", "signed",
    "sensed", "controlled", "figured", "stepped", "learned", "quieted", "eyed",
    "explained", "handled", "passed", "reported", "stated", "expected",
    "finished", "shipped", "relaxed", "trained", "bagged", "returned",
    "messaged", "boxed", "presented", "charged", "decided", "landed", "dressed",
    "rocked", "recorded", "neared", "starred", "realized", "seated", "slowed",
    "partnered", "owed", "positioned", "singled", "respected", "proved",
    "involved", "rounded", "contacted", "pardoned", "gifted", "doubled",
    "raced", "typed", "nicked", "mentioned", "noticed", "clocked", "reached",
    "dared", "banded", "coded", "accepted", "cornered", "considered",
    "addressed", "treated", "completed", "witnessed", "supported", "united",
    "continued", "chaired", "searched", "ruled", "coached", "emptied", "pooled",
    "centered", "practiced", "discussed", "sighted", "corrected", "allowed",
    "concerned", "escaped", "deserved", "commanded", "graced", "settled",
    "blocked", "pretended", "suggested", "targeted", "reminded", "released",
    "prepared", "recognized", "added", "repeated", "preferred", "granted",
    "posted", "rushed", "farmed", "entered", "borrowed", "received", "switched",
    "requested", "claimed", "silenced", "warned", "avoided", "circled",
    "removed", "waved", "shadowed", "treasured", "defended", "cheered",
    "designed", "connected", "admired", "surrounded", "shoved", "delighted",
    "attached", "located", "relieved",
}

# Universally versatile, vivid, everyday transitive -ed verbs (high combinatorial fit)
HIGH_VERSATILITY_VERBS = {
    "carried", "painted", "watched", "chased", "fixed", "washed", "opened", "closed",
    "lifted", "dropped", "pushed", "pulled", "picked", "folded", "wrapped", "measured",
    "counted", "spotted", "saved", "guarded", "guided", "baked", "cooked", "grilled",
    "planted", "watered", "cleaned", "dusted", "polished", "sorted", "packed", "shared",
    "traded", "rescued", "helped", "borrowed", "climbed", "crossed", "filled", "melted",
    "turned", "rolled", "tossed", "flipped", "stirred", "poured", "sketched", "carved",
    "stitched", "glued", "taped", "locked", "unlocked", "checked", "tested", "admired",
    "collected", "arranged", "designed", "explored", "visited", "juggled", "balanced",
    "rowed", "paddled", "sailed", "steered", "hauled", "towed", "fetched", "mailed",
    "sealed", "stamped", "scanned", "traced", "mapped", "copied", "printed", "framed",
    "sanded", "shaped", "tuned", "mopped", "rinsed", "dried", "ironed", "warmed",
    "cooled", "chilled", "glazed", "toasted", "steamed", "brewed", "grated", "peeled",
    "raked", "gathered", "knotted", "braided", "mended", "patched", "clipped", "pinned",
    "welded", "bolted", "clamped", "crafted", "forged", "tinted", "etched", "laced",
    "zipped", "parked", "loaded", "boarded", "bridged", "paved", "fenced", "scooped",
    "drained", "filtered", "bottled", "covered", "draped", "brushed", "sprayed", "salted",
    "buttered", "tasted", "sipped", "tracked", "loved", "liked", "wanted", "needed",
    "missed", "owned", "trusted", "welcomed", "thanked", "enjoyed", "imagined",
    "joined", "linked", "paired", "matched", "grouped", "mixed", "combined", "divided",
    "raised", "lowered", "tilted", "tipped", "twirled", "bounced", "cradled", "tucked",
    "stacked", "placed", "moved", "weighed", "stored", "filed", "listed", "aligned",
    "spaced", "shaded", "threaded", "buckled", "buttoned", "unpacked", "unrolled",
    "untied", "unloaded", "screened", "fanned", "dimmed", "mirrored", "scrolled",
    "offered", "swapped", "priced", "tagged", "marked", "branded", "scored", "sponged",
    "sprinkled", "seasoned", "fried", "served", "sampled", "oiled", "waxed", "buffed",
    "tidied", "braced", "quilted", "engraved", "frosted", "sifted", "kneaded", "potted",
    "pruned", "seeded", "harvested", "charted", "plotted", "studied", "viewed",
    "inspected", "hoisted", "cranked", "propped", "anchored", "docked", "piloted",
    "herded", "tended", "minded", "strummed", "sculpted", "whisked", "aired", "iced",
    "baked", "cheered", "protected", "invited", "discovered", "delivered", "created",
    "celebrated", "launched", "waved", "hugged", "folded", "twisted", "hammered",
    "piled", "sheltered", "tied", "cracked", "melted", "healed", "nested", "captured",
    "twined", "sparked", "spotted", "snagged", "dunked", "dipped", "doodled", "blended",
    "bundled", "buried", "canned", "combed", "dangled", "decorated", "dragged",
    "dressed", "dripped", "dropped", "echoed", "edited", "emptied", "folded",
    "grabbed", "hovered", "hummed", "jiggled", "jotted", "knelt", "leaped",
    "looped", "lured", "muffled", "nudged", "padded", "peered", "perched",
    "plucked", "poached", "popped", "poured", "praised", "prodded", "puffed",
    "quenched", "rattled", "reeled", "rifled", "rippled", "roamed", "roosted",
    "ruffled", "rummaged", "rustled", "scoured", "scraped", "scribbled", "scrubbed",
    "scuffed", "shaded", "shimmered", "shoveled", "shuffled", "shushed", "sifted",
    "simmered", "skimmed", "sloshed", "smudged", "snapped", "snatched", "snipped",
    "soaked", "soothed", "sparkled", "splashed", "spooled", "spruced", "squashed",
    "squeezed", "stashed", "stewed", "stowed", "stretched", "strolled", "stuffed",
    "swirled", "swished", "tamed", "tangled", "tapped", "tethered", "thawed",
    "thumped", "ticked", "tilted", "tinkled", "toiled", "toppled", "trampled",
    "trimmed", "tripled", "tugged", "tumbled", "tweaked", "twiddled", "unboxed",
    "uncapped", "unclipped", "uncoiled", "uncorked", "uncovered", "unfolded",
    "unhooked", "unknotted", "unlatched", "unpinned", "unsealed", "untangled",
    "unwrapped", "unzipped", "updated", "uplifted", "uprooted", "vacuumed",
    "varnished", "veiled", "vented", "visited", "wagged", "warmed", "wedged",
    "whiffed", "whirled", "whispered", "whistled", "whittled", "widened", "wiggled",
    "winched", "wobbled", "wrenched", "wrinkled", "yanked", "zippered", "zoomed",
}

# Short, unambiguous, high-frequency irregular past-tense transitive verbs (Candidate C)
# Strictly excludes present/past homographs (read, cut, put, set, hit, let, bet, cast, cost, hurt, shut, split, spread)
# and noun/adj homographs (saw, ground, wound, bent, lit, spun, bound, bore, left, felt, beat).
CLEAN_IRREGULAR_PAST_VERBS = [
    "found", "built", "caught", "bought", "brought", "held", "kept", "made",
    "sold", "took", "gave", "sent", "wore", "drew", "threw", "hid", "dug",
    "fed", "wrote", "chose", "broke", "shook", "drove", "flew", "paid",
    "taught", "won", "knew", "grew", "heard", "lent", "spent", "swept",
    "stole", "froze", "wove", "flung", "swung", "rode", "tore", "struck",
    "drank", "sank", "rang", "sang", "forgot", "forgave", "began", "dug",
    "met", "ate", "bit", "blew", "told", "rebuilt", "remade", "undid",
    "outgrew", "overtook", "upheld", "withheld", "foresaw", "mislaid",
]

# Narrow / technical / archaic / noun-y adjectives to penalize or exclude in Slot-Fit
NARROW_OR_AWKWARD_ADJS = {
    "dead", "dying", "fatal", "lethal", "mortal", "morbid", "sickly", "seasick",
    "inhuman", "impure", "prissy", "evasive", "euro", "fickle", "trivial",
    "moldy", "junky", "moot", "ajar", "feline", "canine", "bovine", "equine",
    "conic", "baroque", "cyclic", "orbital", "rotary", "modular", "botanic",
    "celtic", "awash", "aloft", "akin", "bygone", "comely", "demure", "bespoke",
    "curt", "corky", "windup", "inlaid", "laidback", "mountain", "woodland",
    "culinary", "acoustic", "harmonic", "lyrical", "symphonic", "optical",
    "thermal", "colonial", "atomic", "cubic", "concave", "convex", "piquant",
    "plenary", "pluvial", "ovoid", "fugal", "ionic", "metric", "numeric",
    "linear", "optic", "focal", "primal", "prodigal", "profuse", "paltry",
    "garish", "gaudy", "halcyon", "jocular", "lurid", "meager", "oblique",
    "opulent", "pliable", "pliant", "pompous", "pungent", "staid", "reedy",
    "natty", "bonny", "briny", "tufty", "roasty", "flinty", "glowy", "beachy",
    "blocky", "bookish", "artful", "astute", "avid", "benign", "candid",
    "cordial", "courtly", "cryptic", "dandy", "dapper", "deft", "diligent",
    "earnest", "eventful", "fanciful", "fluent", "gallant", "genial", "hale",
    "hefty", "idyllic", "intact", "ironic", "jaunty", "jubilant", "keen",
    "kooky", "lavish", "lenient", "liberal", "lithe", "livid", "lucid",
    "malty", "marital", "meek", "mobile", "moral", "mortal", "mutual",
    "naive", "neutral", "nifty", "nocturnal", "nomadic", "notable", "obvious",
    "offbeat", "optimal", "orderly", "ornate", "partial", "passive", "past",
    "pensive", "permanent", "placid", "poetic", "porous", "potent", "precise",
    "present", "primary", "prior", "private", "prominent", "prompt", "prone",
    "prudent", "public", "punctual", "quaint", "relevant", "reliable",
    "resonant", "restful", "ritzy", "robust", "ruddy", "rural", "salient",
    "scenic", "selective", "serene", "sincere", "snazzy", "solemn", "sonic",
    "specific", "spiffy", "spirited", "splendid", "spry", "stately", "stellar",
    "stocky", "stumpy", "suave", "subtle", "supple", "swanky", "tactful",
    "taut", "tawny", "timely", "tolerant", "topical", "tranquil", "typical",
    "unusual", "upbeat", "valiant", "vertical", "vigilant", "visual", "vital",
    "wacky", "watchful", "whimsical", "wistful", "zany", "zestful",
    # Noun-primary materials/places that read weirdly as Slot-3 Adj before another noun
    "cotton", "linen", "denim", "suede", "satin", "velvet", "ceramic", "bronze",
    "chrome", "slate", "pewter", "marble", "ocean", "timber", "cream", "khaki",
    "maroon", "mauve", "ecru", "fawn", "ocher", "sepia", "auburn", "russet",
    "cobalt", "indigo", "magenta", "turquoise", "burgundy", "lilac", "coral",
    "ivory", "amber", "emerald", "jade", "ruby", "violet", "olive", "orchid",
    "quartz", "copper", "silver", "gold",
}

# Universally combinatorial, short, everyday adjectives ("nice", "warm", "tiny", "bright", etc.)
HIGH_VERSATILITY_ADJS = {
    "nice", "good", "warm", "cool", "tiny", "huge", "tall", "wide", "soft", "loud",
    "fast", "slow", "calm", "kind", "bold", "neat", "safe", "pure", "rich", "dark",
    "pale", "pink", "blue", "free", "real", "true", "easy", "lazy", "cute", "glad",
    "busy", "rare", "mild", "flat", "deep", "high", "low", "new", "old", "red",
    "tan", "icy", "shy", "odd", "dry", "hot", "dim", "big", "long", "fine", "full",
    "thin", "lean", "ripe", "tame", "sour", "wild", "fair", "firm", "keen", "trim",
    "snug", "tidy", "vast", "mini", "slim", "grim", "glum", "dull", "near", "far",
    "sunny", "rainy", "windy", "snowy", "foggy", "misty", "fuzzy", "fluffy", "silky",
    "shiny", "bright", "sweet", "fresh", "crisp", "clean", "sharp", "round", "happy",
    "lucky", "funny", "silly", "smart", "brave", "proud", "quiet", "quick", "heavy",
    "light", "empty", "solid", "plain", "grand", "royal", "magic", "jolly", "merry",
    "vivid", "gentle", "clever", "humble", "polite", "honest", "modern", "simple",
    "steady", "sturdy", "sleepy", "hungry", "wooden", "golden", "rusty", "cloudy",
    "breezy", "stormy", "chilly", "frosty", "dusty", "sandy", "rocky", "mossy",
    "leafy", "bumpy", "lumpy", "curly", "wavy", "glossy", "smooth", "rough", "tough",
    "hollow", "narrow", "short", "small", "large", "giant", "little", "white", "black",
    "green", "brown", "yellow", "purple", "orange", "golden", "silvery", "bright",
    "clear", "early", "late", "ready", "open", "close", "still", "whole", "extra",
    "double", "single", "simple", "clever", "pretty", "lovely", "friendly", "gentle",
    "peaceful", "cheerful", "playful", "helpful", "hopeful", "useful", "careful",
    "colorful", "wonderful", "beautiful", "joyful", "graceful", "powerful", "ancient",
    "classic", "fancy", "cozy", "comfy", "crispy", "crunchy", "salty", "spicy",
    "tasty", "tangy", "zesty", "minty", "smoky", "toasty", "fruity", "nutty",
    "cheesy", "soapy", "sparkly", "starry", "shady", "shadowy", "glowing", "frozen",
    "woven", "hidden", "secret", "famous", "popular", "common", "normal", "natural",
    "special", "unique", "proper", "direct", "exact", "basic", "major", "minor",
    "local", "global", "central", "northern", "southern", "eastern", "western",
    "coastal", "arctic", "polar", "tropical", "vintage", "antique", "retro", "novel",
    "sleek", "plush", "woolly", "shaggy", "spiky", "prickly", "scaly", "bumpy",
    "bendy", "bouncy", "springy", "spongy", "stretchy", "rubbery", "glassy", "stony",
    "earthy", "woodsy", "marshy", "swampy", "wintry", "balmy", "humid", "arid",
    "dewy", "hazy", "murky", "muddy", "gritty", "grainy", "chalky", "waxy", "oily",
    "flaky", "crumbly", "brittle", "fragile", "delicate", "dainty", "chunky", "compact",
    "slender", "lanky", "bulky", "clunky", "boxy", "square", "oval", "steep", "broad",
    "shallow", "hollow", "dense", "loose", "tight", "rigid", "blunt", "pointy",
    "jagged", "crooked", "zigzag", "spiral", "striped", "spotted", "plaid", "tartan",
    "frilly", "wrinkly", "crinkly", "knotty", "rustic", "homey", "casual", "formal",
    "classy", "posh", "pristine", "spotless", "awesome", "terrific", "superb",
    "fantastic", "amazing", "epic", "iconic", "cosmic", "lunar", "solar", "electric",
    "magnetic", "magical", "musical", "melodic", "rhythmic", "comic", "dramatic",
    "energetic", "athletic", "artistic", "creative", "active", "lively", "nimble",
    "agile", "swift", "speedy", "rapid", "brisk", "zippy", "snappy", "peppy", "perky",
    "quirky", "goofy", "cheery", "bubbly", "bouncy", "cuddly", "feisty", "scrappy",
    "plucky", "eager", "alert", "awake", "asleep", "drowsy", "dreamy", "mellow",
    "chill", "calm", "quiet", "silent", "noisy", "shy", "bashful", "modest", "noble",
    "regal", "royal", "mighty", "heroic", "brave", "fearless", "daring", "loyal",
    "faithful", "trusty", "kindly", "tender", "warm", "sweet", "fond", "glad",
    "content", "blissful", "gleeful", "cheerful", "grateful", "thankful", "thoughtful",
    "mindful", "wise", "smart", "clever", "witty", "crafty", "handy", "thrifty",
}

# Additional human-role / profession / abstract nouns to remove in Slot-Fit
EXTRA_HUMAN_OR_ABSTRACT_NOUNS = EXTRA_NOUN_BLOCKLIST | {
    "tragedy", "execution", "edema", "dyslexia", "constipation", "depression",
    "dimwit", "polygamy", "malpractice", "blowpipe", "hex", "gripe", "jawline",
    "confessor", "councilman", "breadwinner", "hotelkeeper", "fisherwoman",
    "confectioner", "collagen", "interview", "stereotype", "disservice",
    "immigration", "knighthood", "chick", "faction", "disposal", "fruition",
    "videographer", "paratrooper", "fellow", "snitch", "purchaser", "slayer",
    "coworker", "bully", "cutie", "spendthrift", "headliner", "occupant",
    "participant", "exhibitor", "transcriber", "speechwriter", "shipbuilder",
    "sharecropper", "compatriot", "patriot", "roughneck", "understudy",
    "schoolmaster", "headmaster", "ringmaster", "scoutmaster", "postmaster",
    "taskmaster", "webmaster", "worshiper", "escapee", "speeder", "crawler",
    "shipmate", "analyst", "supervisor", "translator", "hipster", "hippie",
    "matriarch", "patriarch", "cherub", "commodore", "viceroy", "applause",
    "profit", "surprise", "reward", "allure", "daze", "disclaimer", "dinnertime",
    "nightfall", "income", "research", "search", "footage", "walkthrough",
    "workgroup", "newsgroup", "slippage", "craze", "piracy", "sabbath",
    "compound", "transfer", "transparency", "mortgage", "algebra", "firefight",
    "trajectory", "caffeine", "powwow", "swat", "gainer", "meander", "emma",
    "groot", "snead", "cronk", "carse", "brae", "tarry", "fleecy", "kelty",
    "covin", "frush", "platelet", "chromosome", "brokerage", "disinfectant",
    "impound", "printout", "pulpwood", "lyric", "growl", "wink", "madhouse",
    "ether", "sludge", "critter", "sample", "trade", "farm",
    # Extra common human roles / professions / titles that leaked through Brysbaert
    "advisor", "adviser", "ally", "amateur", "ancestor", "announcer", "applicant",
    "apprentice", "architect", "assistant", "astronaut", "attendant", "attorney",
    "auditor", "bachelor", "ballerina", "banker", "beginner", "benefactor",
    "billionaire", "biologist", "blacksmith", "bodyguard", "bookkeeper", "boss",
    "bowler", "boxer", "boyfriend", "broker", "buddy", "builder", "bureaucrat",
    "businessman", "buyer", "bystander", "cameraman", "camper", "candidate",
    "caretaker", "cartoonist", "celebrity", "chairman", "champ", "champion",
    "chaperone", "chauffeur", "chemist", "childhood", "choreographer", "civilian",
    "classmate", "cleaner", "client", "climber", "clown", "colleague", "collector",
    "colonist", "columnist", "comedian", "commander", "commentator", "commissioner",
    "commuter", "companion", "competitor", "composer", "conductor", "confidant",
    "conqueror", "consultant", "consumer", "contestant", "contractor", "contributor",
    "controller", "correspondent", "councilor", "counselor", "courtier", "craftsman",
    "creator", "critic", "crusader", "curator", "custodian", "customer", "dealer",
    "dean", "debater", "debtor", "defender", "delegate", "democrat", "dependent",
    "descendant", "designer", "developer", "dictator", "diplomat", "director",
    "disciple", "dispatcher", "distributor", "donor", "doorman", "drifter",
    "drummer", "economist", "editor", "educator", "elderly", "employee", "employer",
    "entertainer", "enthusiast", "entrepreneur", "evangelist", "expert", "explorer",
    "fanatic", "fancier", "favorite", "fiance", "fiancee", "filmmaker", "financier",
    "firefighter", "flutist", "follower", "foreman", "founder", "freshman",
    "fugitive", "gambler", "geek", "genius", "geologist", "girlfriend", "goalkeeper",
    "goalie", "godfather", "godmother", "graduate", "grandchild", "granddaughter",
    "grandfather", "grandmother", "grandson", "grocer", "guitarist", "gymnast",
    "hairdresser", "handyman", "harvester", "healer", "heir", "heiress", "helper",
    "historian", "hitchhiker", "homeowner", "homemaker", "hostess", "houseguest",
    "housekeeper", "huntsman", "hypnotist", "idealist", "idol", "imposter",
    "individual", "informant", "inhabitant", "inheritor", "innovator", "instructor",
    "insurer", "intellectual", "intern", "interpreter", "interviewer", "intruder",
    "invader", "investor", "islander", "janitor", "jeweler", "journalist", "journeyman",
    "junior", "jurist", "kayaker", "kidnapper", "kinsman", "knitter", "laborer",
    "landlord", "landlady", "landowner", "lawmaker", "lecturer", "legislator",
    "lender", "linguist", "listener", "lobbyist", "locksmith", "logger", "loner",
    "lookout", "loyalist", "lumberjack", "lyricist", "machinist", "magistrate",
    "maidservant", "mailman", "maker", "marksman", "mathematician", "mediator",
    "mentor", "mercenary", "metallurgist", "millionaire", "missionary", "moderator",
    "moneylender", "mortician", "motorist", "mountaineer", "mover", "narrator",
    "navigator", "negotiator", "newcomer", "newscaster", "novelist", "nutritionist",
    "observer", "official", "officiant", "olympian", "onlooker", "opponent",
    "optimist", "optician", "orator", "organizer", "organist", "outsider", "overseer",
    "pacifist", "packer", "paddler", "paramedic", "parishioner", "passerby", "pedestrian",
    "pensioner", "performer", "pessimist", "pharmacist", "philanthropist", "philosopher",
    "photographer", "physician", "physicist", "picker", "pitcher", "planner",
    "playwright", "poacher", "politician", "pollster", "polyglot", "porter",
    "practitioner", "predecessor", "presenter", "preserver", "principal", "printer",
    "privateer", "proctor", "producer", "professional", "programmer", "promoter",
    "proprietor", "prosecutor", "protagonist", "protector", "protester", "provider",
    "psychiatrist", "psychologist", "publicist", "publisher", "puppeteer", "purser",
    "quarterback", "racer", "rancher", "reader", "realtor", "receiver", "receptionist",
    "recipient", "recruiter", "rector", "reformer", "registrar", "regulator",
    "relative", "repairman", "representative", "republican", "researcher", "resident",
    "retailer", "retiree", "reviewer", "revolutionary", "ringleader", "roommate",
    "rower", "royalty", "salesman", "salesperson", "saleswoman", "savior", "scavenger",
    "schemer", "schoolboy", "schoolgirl", "schoolmate", "scorer", "sculptor",
    "seafarer", "seamstress", "seeker", "seller", "sender", "sentinel", "settler",
    "shareholder", "shearer", "shoemaker", "shopkeeper", "showman", "showgirl",
    "sightseer", "signer", "silversmith", "simpleton", "sitter", "skateboarder",
    "skeptic", "sleeper", "snowboarder", "socialite", "sociologist", "solicitor",
    "soloist", "songwriter", "sophomore", "soulmate", "speaker", "specialist",
    "spectator", "spender", "spokesman", "spokesperson", "sponsor", "sportsman",
    "spouse", "sprinter", "squatter", "stagehand", "stager", "starter", "statesman",
    "statistician", "steersman", "stenographer", "stewardess", "stockbroker",
    "stockholder", "stonemason", "storekeeper", "storyteller", "strategist",
    "striker", "stuntman", "subscriber", "successor", "sufferer", "superhero",
    "superintendent", "superstar", "supplier", "supporter", "surfer", "surveyor",
    "suspect", "sweetheart", "sympathizer", "tactician", "talker", "tanner",
    "taster", "taxpayer", "teammate", "technician", "teller", "teller", "temp",
    "tenderfoot", "theologian", "therapist", "thinker", "tinker", "tinkerer",
    "toymaker", "tracker", "tradesman", "trainee", "traitor", "trapper", "treasurer",
    "trespasser", "trickster", "troubadour", "troublemaker", "trucker", "trustee",
    "turncoat", "typesetter", "typist", "underdog", "undergrad", "undertaker",
    "underwriter", "upstart", "urologist", "user", "valet", "vanguard", "vegetarian",
    "ventriloquist", "vet", "veterinarian", "viewer", "vigilante", "violinist",
    "virtuoso", "visionary", "vocalist", "volunteer", "voyager", "waitstaff",
    "ward", "warden", "watchmaker", "wayfarer", "welder", "welcomer", "wholesaler",
    "wildcat", "winemaker", "witchdoctor", "woodcarver", "woodcutter", "woodsman",
    "workman", "wrangler", "yachtsman", "youngster", "zealot", "zoologist",
}


def load_brysbaert() -> dict[str, dict]:
    brys: dict[str, dict] = {}
    with open(BRYSBAERT, "r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if row["Bigram"] == "0":
                brys[row["Word"].strip().lower()] = {
                    "conc": float(row["Conc.M"]),
                    "pk": float(row["Percent_known"]),
                    "freq": int(row["SUBTLEX"]),
                    "pos": row["Dom_Pos"],
                }
    return brys


def syllable_count(w: str, cmu: dict[str, list[str]]) -> int:
    prons = cmu.get(w)
    if prons:
        return min(sum(1 for p in pr.split() if p in VOWEL_PHONES) for pr in prons)
    return max(1, len(re.findall(r"[aeiouy]+", w)))


def brevity_points(w: str, cmu: dict[str, list[str]]) -> float:
    """0..25 pts strongly favoring 3-6 char, 1-2 syllable words."""
    n = len(w)
    if n <= 5:
        len_pts = 15.0
    elif n == 6:
        len_pts = 13.0
    elif n == 7:
        len_pts = 9.5
    elif n == 8:
        len_pts = 5.5
    elif n == 9:
        len_pts = 2.0
    else:
        len_pts = 0.0

    syl = syllable_count(w, cmu)
    if syl <= 1:
        syl_pts = 10.0
    elif syl == 2:
        syl_pts = 7.0
    elif syl == 3:
        syl_pts = 2.5
    else:
        syl_pts = 0.0
    return len_pts + syl_pts


def freq_points(freq: int) -> float:
    """0..35 pts via smooth log10 scale (SUBTLEX 10 -> 13pt, 100 -> 24pt, 1000+ -> 33-35pt)."""
    return min(35.0, (math.log10(max(0, freq) + 1.0) / 4.2) * 35.0)


def known_points(pk: float) -> float:
    """0..20 pts sharply rewarding >=0.95 recognition."""
    if pk >= 0.99:
        return 20.0
    if pk >= 0.95:
        return 16.0 + (pk - 0.95) * 100.0
    if pk >= 0.90:
        return 10.0 + (pk - 0.90) * 120.0
    if pk >= 0.80:
        return (pk - 0.80) * 100.0
    return 0.0


def verb_brys_lookup(v: str, brys: dict[str, dict]) -> tuple[float, float, bool]:
    """Return (effective_verb_freq, pk, is_true_verb_pos) without letting noun-stem freq cheat!"""
    ed = brys.get(v)
    cands = []
    if v.endswith("ied"):
        cands.append(v[:-3] + "y")
    elif v.endswith("ed"):
        b = v[:-2]
        cands.extend([b, b + "e"])
        if len(b) >= 2 and b[-1] == b[-2]:
            cands.append(b[:-1])

    verb_stems = [brys[c] for c in cands if c in brys and brys[c]["pos"] == "Verb"]
    any_stems = [brys[c] for c in cands if c in brys]

    # Case 1: Irregular or -ed token itself is Dom_Pos == Verb in Brysbaert
    if ed and ed["pos"] == "Verb":
        st_freq = max((d["freq"] for d in verb_stems), default=0)
        eff_freq = max(ed["freq"], int(st_freq * 0.7))
        return eff_freq, ed["pk"], True

    # Case 2: Stem is genuinely Dom_Pos == Verb (e.g. "open" -> "opened")
    if verb_stems:
        best = max(verb_stems, key=lambda d: (d["pk"], d["freq"]))
        eff_freq = max(ed["freq"] if ed else 0, best["freq"])
        return eff_freq, best["pk"], True

    # Case 3: Denominal only (stem is Noun/Adj, e.g. "roof" -> "roofed", "side" -> "sided")
    # Use ONLY the actual -ed form frequency (discounted!), NEVER the inflated noun stem freq!
    if ed:
        return int(ed["freq"] * 0.4), ed["pk"], False
    if any_stems:
        best = max(any_stems, key=lambda d: d["pk"])
        return 3, min(best["pk"], 0.88), False
    return 0, 0.0, False


def build_adjs_scored(
    brys: dict[str, dict],
    cmu: dict[str, list[str]],
    target: int,
    slotfit: bool,
) -> tuple[list[str], dict[str, float]]:
    pool_set: set[str] = set()
    for w in CORE_PRIME_ADJS + SECONDARY_ADJS:
        if is_valid_adj(w):
            pool_set.add(w)
    for w, d in brys.items():
        if d["pos"] == "Adjective" and d["pk"] >= 0.88 and d["freq"] >= 5 and is_valid_adj(w):
            pool_set.add(w)

    scored: list[tuple[float, str]] = []
    scores_map: dict[str, float] = {}
    for w in pool_set:
        d = brys.get(w)
        if not d:
            continue
        if slotfit and w in NARROW_OR_AWKWARD_ADJS:
            continue
        fp = freq_points(d["freq"])
        kp = known_points(d["pk"])
        bp = brevity_points(w, cmu)
        pos_pts = 8.0 if d["pos"] == "Adjective" else -6.0
        gen_pts = 0.0
        if slotfit:
            if w in HIGH_VERSATILITY_ADJS:
                gen_pts += 12.0
            elif d["pos"] == "Adjective" and d["freq"] >= 40 and len(w) <= 7:
                gen_pts += 6.0
            # Penalize bureaucratic/Latinate suffixes slightly
            if w.endswith(("ative", "itive", "atory", "ical", "istic")):
                gen_pts -= 5.0
        total = fp + kp + bp + pos_pts + gen_pts
        scored.append((total, w))
        scores_map[w] = round(total, 2)

    scored.sort(key=lambda x: (-x[0], x[1]))
    kept, _ = deduplicate_phonetic([w for _, w in scored], cmu)
    assert len(kept) >= target, f"Only {len(kept)} adjs; need {target}"
    return kept[:target], scores_map


def is_valid_irreg_verb(w: str) -> bool:
    if not w.isalpha() or not (3 <= len(w) <= 12) or not w.islower():
        return False
    if is_uk_us_divergent(w) or not is_safe(w):
        return False
    return True


def build_verbs_scored(
    brys: dict[str, dict],
    cmu: dict[str, list[str]],
    adj_set: set[str],
    target: int,
    slotfit: bool,
    allow_irregulars: bool,
) -> tuple[list[str], dict[str, float]]:
    candidates: set[str] = set()
    for w in TRANSITIVE_ED_VERBS:
        if w not in EXTRA_VERB_BLOCKLIST and w not in adj_set and is_valid_verb(w):
            candidates.add(w)
    # Add high-versatility regular -ed verbs if valid
    for w in HIGH_VERSATILITY_VERBS:
        if w not in EXTRA_VERB_BLOCKLIST and w not in adj_set and is_valid_verb(w):
            candidates.add(w)
    if allow_irregulars:
        for w in CLEAN_IRREGULAR_PAST_VERBS:
            if w not in adj_set and is_valid_irreg_verb(w):
                candidates.add(w)

    scored: list[tuple[float, str]] = []
    scores_map: dict[str, float] = {}
    irreg_set = set(CLEAN_IRREGULAR_PAST_VERBS)

    for w in candidates:
        if slotfit and w in NARROW_OR_AWKWARD_VERBS:
            continue
        is_irreg = w in irreg_set
        eff_freq, pk, is_true_v = verb_brys_lookup(w, brys)
        if not is_irreg and pk < 0.88:
            continue
        fp = freq_points(eff_freq)
        kp = known_points(pk if pk > 0 else 0.99)
        bp = brevity_points(w, cmu)
        pos_pts = 10.0 if (is_true_v or is_irreg) else -8.0
        gen_pts = 0.0
        if slotfit:
            if w in HIGH_VERSATILITY_VERBS or is_irreg:
                gen_pts += 12.0
            elif is_true_v and eff_freq >= 50 and len(w) <= 8:
                gen_pts += 5.0
            if w.startswith("un") and len(w) >= 8:
                gen_pts -= 4.0
        total = fp + kp + bp + pos_pts + gen_pts
        scored.append((total, w))
        scores_map[w] = round(total, 2)

    scored.sort(key=lambda x: (-x[0], x[1]))
    kept, _ = deduplicate_phonetic([w for _, w in scored], cmu)
    assert len(kept) >= target, f"Only {len(kept)} verbs; need {target}"
    return kept[:target], scores_map


def build_nouns_scored(
    brys: dict[str, dict],
    cmu: dict[str, list[str]],
    forbidden: set[str],
    n_land: int,
    n_total: int,
    slotfit: bool,
) -> tuple[list[str], dict[str, float]]:
    animals_raw = [w.strip() for w in ANIMALS_FILE.read_text(encoding="utf-8").splitlines() if w.strip()]
    animals = [w for w in animals_raw if w not in forbidden and is_valid_noun(w)]

    obj_priority = set(OBJECT_PRIORITY)
    ocean_priority = set(OCEAN_TECH_PRIORITY)
    bad_nouns = EXTRA_HUMAN_OR_ABSTRACT_NOUNS if slotfit else EXTRA_NOUN_BLOCKLIST

    def score_noun(w: str, d: dict | None, is_animal: bool = False) -> float:
        if d is None:
            return 25.0 + brevity_points(w, cmu)
        fp = freq_points(d["freq"])
        kp = known_points(d["pk"])
        bp = brevity_points(w, cmu)
        # Concreteness 1..5 -> 0..16 pts (heavily favors physical visual things over abstractions)
        conc_pts = max(0.0, (d["conc"] - 2.0) / 3.0) * 16.0
        pos_pts = 6.0 if d["pos"] == "Noun" else -6.0
        bonus = 0.0
        if is_animal and d["pk"] >= 0.90 and len(w) <= 8:
            bonus += 10.0
        if w in obj_priority:
            bonus += 8.0
        if slotfit:
            # Penalize abstract noun suffixes (-tion, -ment, -ness, -ity, -ance, -ence, -ism, -ship)
            if w.endswith(("tion", "sion", "ment", "ness", "ity", "ance", "ence", "ism", "ship", "hood", "logy")):
                bonus -= 10.0
            if d["conc"] < 3.4:
                bonus -= 8.0
        return fp + kp + bp + conc_pts + pos_pts + bonus

    # Gather ALL clean Brysbaert nouns (NO web2 archaic gibberish!)
    pool: dict[str, float] = {}
    for w in animals:
        if w in bad_nouns or w in forbidden:
            continue
        pool[w] = score_noun(w, brys.get(w), is_animal=True)

    for w in OBJECT_PRIORITY + OCEAN_TECH_PRIORITY:
        if w in pool or w in bad_nouns or w in forbidden or not is_valid_noun(w):
            continue
        d = brys.get(w)
        if d:
            pool[w] = score_noun(w, d)

    for w, d in brys.items():
        if w in pool or w in bad_nouns or w in forbidden:
            continue
        if not is_valid_noun(w):
            continue
        # Only genuine nouns (or high-concreteness #N/A fallback if needed for ocean)
        if d["pos"] == "Noun" and d["pk"] >= 0.72:
            pool[w] = score_noun(w, d)
        elif d["pos"] == "#N/A" and d["conc"] >= 3.8 and d["pk"] >= 0.85:
            pool[w] = score_noun(w, d) - 8.0

    # Keep recognizable animals & concrete objects at the front for Land [0..n_land-1],
    # and clean real English nouns (zero web2 gibberish!) for Ocean [n_land..n_total-1]
    land_ranked = sorted(
        [(sc, w) for w, sc in pool.items() if w not in ocean_priority],
        key=lambda x: (-x[0], x[1]),
    )
    ocean_ranked = sorted(
        [(sc, w) for w, sc in pool.items() if w in ocean_priority],
        key=lambda x: (-x[0], x[1]),
    )

    land_kept, _ = deduplicate_phonetic([w for _, w in land_ranked], cmu)
    assert len(land_kept) >= n_land, f"Only {len(land_kept)} land nouns; need {n_land}"
    land_final = land_kept[:n_land]

    # Combine Land + overflow + Ocean priority for full list, guaranteeing Land slice doesn't shift
    rest_cands = land_kept[n_land:] + [w for _, w in ocean_ranked]
    full_kept, _ = deduplicate_phonetic(land_final + rest_cands, cmu)
    assert full_kept[:n_land] == land_final
    assert len(full_kept) >= n_total, f"Only {len(full_kept)} total nouns; need {n_total}"

    scores_map = {w: round(pool[w], 2) for w in full_kept[:n_total]}
    return full_kept[:n_total], scores_map


def run_candidate(name: str, cfg: dict, brys: dict, cmu: dict) -> None:
    out_dir = EXP_ROOT / name
    out_dir.mkdir(parents=True, exist_ok=True)

    adjs, adj_scores = build_adjs_scored(brys, cmu, cfg["n_adj"], cfg["slotfit"])
    adj_set = set(adjs)
    verbs, verb_scores = build_verbs_scored(
        brys, cmu, adj_set, cfg["n_verb"], cfg["slotfit"], cfg["allow_irregulars"]
    )
    verb_set = set(verbs)
    nouns, noun_scores = build_nouns_scored(
        brys, cmu, adj_set | verb_set, cfg["n_land"], cfg["n_total"], cfg["slotfit"]
    )

    # Assert strict disjointness
    assert len(set(adjs)) == cfg["n_adj"]
    assert len(set(verbs)) == cfg["n_verb"]
    assert len(set(nouns)) == cfg["n_total"]
    assert not (set(adjs) & set(verbs))
    assert not (set(adjs) & set(nouns))
    assert not (set(verbs) & set(nouns))

    (out_dir / "adj.txt").write_text("\n".join(adjs) + "\n", encoding="utf-8")
    (out_dir / "verb.txt").write_text("\n".join(verbs) + "\n", encoding="utf-8")
    (out_dir / "noun.txt").write_text("\n".join(nouns) + "\n", encoding="utf-8")
    (out_dir / "meta.json").write_text(
        json.dumps(
            {
                "name": name,
                **cfg,
                "top15_adj": adjs[:15],
                "bot15_adj": adjs[-15:],
                "top15_verb": verbs[:15],
                "bot15_verb": verbs[-15:],
                "top15_land_noun": nouns[:15],
                "bot15_land_noun": nouns[cfg["n_land"] - 15 : cfg["n_land"]],
                "bot15_ocean_noun": nouns[-15:],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[{name}] OK — Adj={len(adjs)}, Verb={len(verbs)}, LandNoun={cfg['n_land']}, TotalNoun={len(nouns)}")
    print(f"   Adj  top/bot : {adjs[:8]} ... {adjs[-8:]}")
    print(f"   Verb top/bot : {verbs[:8]} ... {verbs[-8:]}")
    print(f"   Land top/bot : {nouns[:8]} ... {nouns[cfg['n_land']-8:cfg['n_land']]}")
    print(f"   Ocean bot    : {nouns[-8:]}")


def main() -> None:
    brys = load_brysbaert()
    cmu = load_cmudict(CMU)
    candidates = {
        "A_stats": {
            "n_adj": 750, "n_verb": 600, "n_land": 4700, "n_total": 8500,
            "slotfit": False, "allow_irregulars": False,
        },
        "B_slotfit": {
            "n_adj": 750, "n_verb": 600, "n_land": 4700, "n_total": 8500,
            "slotfit": True, "allow_irregulars": False,
        },
        "C_slotfit_irreg": {
            "n_adj": 750, "n_verb": 600, "n_land": 4700, "n_total": 8500,
            "slotfit": True, "allow_irregulars": True,
        },
        "D_slotfit_rebal": {
            "n_adj": 850, "n_verb": 600, "n_land": 4350, "n_total": 8050,
            "slotfit": True, "allow_irregulars": False,
        },
    }
    for name, cfg in candidates.items():
        run_candidate(name, cfg, brys, cmu)


if __name__ == "__main__":
    main()
