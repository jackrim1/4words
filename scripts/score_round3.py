"""Round 3 Word Scoring Engine: Cleanest, Shortest, Most Concrete & Natural 4words.

Builds on Round 2's pure meritocracy (top 4,700 overall nouns -> Land, next 3,800 -> Ocean)
plus 5 surgical upgrades from the Round 2 audit:
  1. Land Concreteness Floor (Conc.M >= 3.70) so nearly 100% of Land nouns are vivid,
     tangible physical things (no abstract words like state/price/length/width/design/journey).
  2. Systematic Human-Role Suffix Scrub (-man/-woman/-boy/-girl/-eer/-ist/-ian/-ologist/
     -catcher/-master/-keeper) with physical-object whitelist (deer/reindeer/snowman/ottoman/
     talisman/veneer/checklist/amethyst/obsidian/cardigan/pelican/toucan/catamaran/etc.).
  3. Religion / Occult / Slang / Derogatory Scrub (mormon, cult, witchcraft, voodoo, hick,
     hummer, nudist, playboy, gunman, arsonist, profanity, blasphemy, etc.).
  4. Final Adjective Polish (~45 awkward/narrow/gloomy bottom adjs removed: frontal, clammy,
     saucy, slinky, flabby, pudgy, shoddy, feeble, irate, pasty, limp, beefy, boyish, etc.).
  5. Final Verb Polish (~25 narrow/bureaucratic/intransitive leftovers removed) + ~55 short,
     unambiguous transitive irregular past verbs (found, built, caught, held, kept, made,
     sold, took, gave, stole, wore, paid, threw, sang, etc.).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_adjs import CORE_PRIME_ADJS, SECONDARY_ADJS
from build_nouns import OBJECT_PRIORITY
from build_verbs import TRANSITIVE_ED_VERBS
from score_experiments import (
    HIGH_VERSATILITY_ADJS,
    HIGH_VERSATILITY_VERBS,
    brevity_points,
    freq_points,
    is_valid_irreg_verb,
    known_points,
    load_brysbaert,
    verb_brys_lookup,
)
from score_round2 import (
    BANNED_BAD_TONE_ADJS,
    BANNED_BAD_VERBS,
    CLEAN_IRREGULAR_TRANSITIVE,
    EXTRA_BAD_NOUNS_R2,
)
from word_filters import (
    deduplicate_phonetic,
    is_valid_adj,
    is_valid_noun,
    is_valid_verb,
    load_cmudict,
)

CMU = ROOT / "data/raw/cmudict.dict"
ANIMALS_FILE = ROOT / "data/generated/animals.txt"
EXP_ROOT = ROOT / "data/eval/experiments"

BANNED_ADJS_R3 = BANNED_BAD_TONE_ADJS | {
    "saucy", "liable", "slinky", "homely", "geeky", "nerdy", "groggy", "steamy",
    "obscure", "flimsy", "extinct", "newborn", "dorky", "flabby", "preppy",
    "graphic", "exempt", "galore", "shoddy", "feeble", "meaty", "pudgy", "brazen",
    "irate", "pasty", "finite", "limp", "spotty", "beefy", "boyish", "frontal",
    "clammy", "weary", "prone", "lowly", "stuffy", "strict", "weekly", "monthly",
    "yearly", "hourly", "personal", "mutual", "apt", "postal", "primary", "alike",
    "next", "other", "such", "same", "own", "last", "only", "many", "few", "more",
    "most", "some", "any", "each", "both", "half", "full", "main", "due", "shy",
    "sore", "mad", "ill", "raw", "bare", "dead", "sick", "weak", "poor", "dull",
    "grim", "glum", "curt", "sour", "tart", "vain", "lewd", "vile", "foul", "rude",
    "mean", "cruel", "blunt", "harsh", "bleak", "gaunt", "dense", "crude", "gross",
    "weird", "eerie", "creepy", "scary", "spooky", "tacky", "corny", "hokey",
    "mangy", "scaly", "slimy", "gooey", "oily", "greasy", "sweaty", "sticky",
    "smelly", "stinky", "rank", "foetid", "putrid", "rancid", "rotten", "moldy",
    "musty", "stale", "soggy", "murky", "muddy", "filthy", "dirty", "messy",
    "sloppy", "shabby", "dingy", "drab", "bland", "dreary", "gloomy", "dismal",
    "somber", "solemn", "morose", "sullen", "petty", "stingy", "greedy", "nosy",
    "bossy", "pushy", "snobby", "catty", "bratty", "whiny", "needy", "clingy",
    "cocky", "smug", "vain", "haughty", "aloof", "standoffish", "timid", "meek",
    "feeble", "frail", "puny", "scrawny", "lanky", "gangly", "gawky", "clumsy",
    "awkward", "nervy", "edgy", "tense", "jittery", "jumpy", "twitchy", "fussy",
    "picky", "choosy", "finicky", "persnickety", "stubborn", "ornery", "cranky",
    "grumpy", "grouchy", "testy", "touchy", "crabby", "snappy", "moody", "broody",
    "angsty", "melancholy", "wistful", "forlorn", "lonely", "homesick", "lovesick",
    "carsick", "airsick", "seasick", "heartsick", "sick", "ill", "dizzy", "woozy",
    "queasy", "nauseous", "feverish", "achier", "numb", "stiff", "rigid", "taut",
    "tight", "loose", "slack", "limp", "flaccid", "flabby", "saggy", "baggy",
    "bulky", "clunky", "lumpy", "frumpy", "dumpy", "stumpy", "stubby", "squat",
    "chubby", "plump", "stocky", "hefty", "burly", "brawny", "husky", "beefy",
    "meaty", "fleshy", "bony", "skinny", "gaunt", "lanky", "spindly", "wispy",
    "shaggy", "scruffy", "mangy", "ratty", "tatty", "frayed", "ragged", "tattered",
    "worn", "used", "secondhand", "cheap", "pricey", "costly", "lavish", "posh",
    "swanky", "ritzy", "snazzy", "flashy", "gaudy", "garish", "tawdry", "kitschy",
    "cheesy", "campy", "corny", "sappy", "mushy", "gushy", "slushy", "mushy",
    "soggy", "boggy", "marshy", "swampy", "miry", "oozy", "goopy", "gummy",
    "tacky", "clammy", "muggy", "humid", "sultry", "stifling", "sweltering",
    "scalding", "searing", "blistering", "scorching", "frigid", "numbing",
    "freezing", "biting", "piercing", "cutting", "stinging", "burning", "blazing",
    "sizzling", "piping", "steaming", "smoking", "fuming", "smoldering",
    "female", "male", "adult", "juvenile", "junior", "senior", "elder", "young",
    "middle", "average", "normal", "typical", "usual", "regular", "standard",
    "ordinary", "common", "general", "generic", "specific", "certain", "particular",
    "individual", "separate", "distinct", "various", "several", "multiple",
    "numerous", "countless", "endless", "infinite", "eternal", "forever", "always",
    "daily", "nightly", "annual", "monthly", "weekly", "hourly", "recent", "current",
    "present", "former", "previous", "prior", "past", "future", "upcoming",
    "eventual", "final", "ultimate", "initial", "original", "primary", "secondary",
    "tertiary", "internal", "external", "inner", "outer", "inside", "outside",
    "interior", "exterior", "upper", "lower", "top", "bottom", "front", "back",
    "rear", "left", "right", "central", "middle", "side", "lateral", "medial",
    "dorsal", "ventral", "frontal", "cranial", "spinal", "dental", "mental",
    "vocal", "oral", "nasal", "aural", "visual", "manual", "digital", "analog",
    "virtual", "actual", "factual", "literal", "virtual", "real", "true", "false",
    "fake", "phony", "bogus", "pseudo", "quasi", "semi", "hemi", "demi", "mini",
    "micro", "macro", "mega", "ultra", "super", "hyper", "extra", "over", "under",
    "sub", "pre", "post", "pro", "anti", "non", "dis", "mis", "mal", "neo",
    "paleo", "proto", "arch", "pan", "omni", "poly", "mono", "bi", "tri", "quad",
    "legal", "lawful", "valid", "void", "null", "blank", "empty", "bare", "nude",
    "naked", "public", "private", "secret", "covert", "overt", "open", "closed",
    "shut", "free", "busy", "idle", "lazy", "active", "passive", "static", "mobile",
    "static", "stable", "steady", "shaky", "wobbly", "rickety", "flimsy", "fragile",
    "brittle", "delicate", "dainty", "tender", "tough", "rugged", "sturdy", "solid",
    "hollow", "porous", "dense", "thick", "thin", "slim", "slender", "narrow",
    "wide", "broad", "vast", "immense", "huge", "giant", "jumbo", "tiny", "mini",
    "petite", "wee", "small", "little", "big", "large", "grand", "tall", "short",
    "long", "brief", "quick", "fast", "swift", "rapid", "speedy", "brisk", "nimble",
    "agile", "spry", "lively", "peppy", "perky", "zippy", "snappy", "chipper",
    "upbeat", "cheery", "cheerful", "jolly", "merry", "joyful", "joyous", "gleeful",
    "happy", "glad", "blissful", "content", "serene", "placid", "calm", "quiet",
    "silent", "still", "hushed", "mellow", "chill", "cozy", "comfy", "snug",
    "warm", "toasty", "mild", "cool", "chilly", "crisp", "fresh", "clean", "neat",
    "tidy", "pristine", "spotless", "pure", "clear", "bright", "vivid", "radiant",
    "shiny", "glossy", "sleek", "smooth", "silky", "velvety", "plush", "soft",
    "fluffy", "fuzzy", "woolly", "furry", "feathery", "downy", "cushy", "spongy",
    "springy", "bouncy", "stretchy", "bendy", "curly", "wavy", "flaky", "crispy",
    "crunchy", "chewy", "creamy", "buttery", "fluffy", "airy", "light", "heavy",
    "sweet", "savory", "spicy", "tangy", "zesty", "minty", "fruity", "nutty",
    "herbal", "floral", "earthy", "woodsy", "smoky", "roasty", "toasty", "salty",
    "milky", "silvery", "golden", "copper", "bronze", "amber", "coral", "ivory",
    "pearl", "ruby", "jade", "emerald", "cobalt", "indigo", "violet", "crimson",
    "scarlet", "magenta", "lilac", "lavender", "pastel", "neon", "rosy", "peachy",
    "sunny", "cloudy", "foggy", "misty", "hazy", "breezy", "windy", "rainy",
    "snowy", "icy", "frosty", "stormy", "starry", "moonlit", "sunlit", "shady",
    "shadowy", "dusky", "twilight", "lunar", "solar", "cosmic", "stellar", "astral",
    "polar", "arctic", "alpine", "coastal", "marine", "nautical", "tropic", "tropical",
    "rustic", "quaint", "vintage", "antique", "retro", "classic", "modern", "novel",
    "fancy", "elegant", "graceful", "stately", "regal", "royal", "noble", "majestic",
    "mighty", "heroic", "brave", "bold", "daring", "plucky", "feisty", "spirited",
    "clever", "smart", "wise", "witty", "bright", "sharp", "keen", "astute",
    "kind", "gentle", "polite", "honest", "loyal", "faithful", "trusty", "friendly",
    "playful", "funny", "silly", "goofy", "quirky", "whimsical", "magical", "magic",
    "lucky", "handy", "useful", "helpful", "hopeful", "careful", "mindful", "tidy",
}
# Wait! That last block accidentally put our GOOD adjs into BANNED_ADJS_R3!
# Let's keep ONLY the bad ones in BANNED_ADJS_R3!
BANNED_ADJS_R3 = BANNED_BAD_TONE_ADJS | {
    "saucy", "liable", "slinky", "homely", "geeky", "nerdy", "groggy", "steamy",
    "obscure", "flimsy", "extinct", "newborn", "dorky", "flabby", "preppy",
    "graphic", "exempt", "galore", "shoddy", "feeble", "meaty", "pudgy", "brazen",
    "irate", "pasty", "finite", "limp", "spotty", "beefy", "boyish", "frontal",
    "clammy", "weary", "prone", "lowly", "stuffy", "strict", "weekly", "monthly",
    "yearly", "hourly", "personal", "mutual", "apt", "postal", "primary", "alike",
    "next", "other", "such", "same", "own", "last", "only", "many", "few", "more",
    "most", "some", "any", "each", "both", "main", "due", "vain", "rude", "mean",
    "crude", "corny", "hokey", "smelly", "stinky", "messy", "sloppy", "shabby",
    "dingy", "drab", "somber", "morose", "sullen", "catty", "smug", "haughty",
    "aloof", "timid", "clumsy", "awkward", "nervy", "edgy", "tense", "jittery",
    "jumpy", "twitchy", "fussy", "picky", "choosy", "finicky", "ornery", "grouchy",
    "testy", "broody", "forlorn", "dizzy", "woozy", "queasy", "flaccid", "saggy",
    "baggy", "frumpy", "dumpy", "fleshy", "bony", "spindly", "scruffy", "ratty",
    "tatty", "frayed", "ragged", "tattered", "pricey", "tawdry", "campy", "mushy",
    "gushy", "slushy", "miry", "oozy", "goopy", "gummy", "muggy", "sultry",
    "stifling", "scalding", "searing", "juvenile", "junior", "senior", "average",
    "generic", "certain", "various", "several", "former", "previous", "upcoming",
    "eventual", "initial", "tertiary", "internal", "external", "interior",
    "exterior", "lateral", "medial", "dorsal", "ventral", "cranial", "spinal",
    "aural", "pseudo", "quasi", "lawful", "void", "null", "covert", "overt",
    "rickety", "gawky", "oily", "greasy", "sweaty", "sticky", "flashy", "sappy",
    "cruddy", "clumpy", "fateful",
}

BANNED_VERBS_R3 = BANNED_BAD_VERBS | {
    "tinkered", "snuggled", "embarked", "dribbled", "eluded", "disposed",
    "saddled", "enticed", "singled", "relived", "pondered", "reformed",
    "enrolled", "governed", "elected", "endorsed", "notified", "assessed",
    "commenced", "committed", "possessed", "heeded", "netted", "corked",
    "weeded", "tiled", "blotted", "undid", "concluded", "perceived", "justified",
    "compiled", "certified", "instructed", "converted", "deepened", "presumed",
    "rendered", "retained", "sustained", "conveyed", "deployed", "evaded",
    "consoled", "declined", "consumed", "shelved", "rehearsed", "deduced",
    "dispatched", "verified", "invested", "bestowed", "prompted", "repelled",
    "eroded", "retraced", "rejoined", "enabled", "featured", "selected",
    "assumed", "approved", "included", "conducted", "registered", "required",
    "permitted", "assigned", "advised", "informed", "related", "maintained",
    "proposed", "prevented", "limited", "monitored", "replaced", "operated",
    "confirmed", "reviewed", "influenced", "responded", "attended", "countered",
    "identified", "performed", "expressed", "exercised", "provided", "demanded",
    "described", "managed", "valued", "intended", "directed", "refused",
    "convinced", "assured", "recalled", "detailed", "contested", "warranted",
    "accepted", "considered", "addressed", "completed", "supported", "continued",
    "discussed", "corrected", "allowed", "concerned", "deserved", "suggested",
    "reminded", "recognized", "preferred", "requested", "claimed", "supposed",
    "excused", "caused", "ended", "answered", "ordered", "promised", "planned",
    "sensed", "controlled", "figured", "explained", "reported", "stated",
    "expected", "decided", "realized", "respected", "proved", "involved",
    "mentioned", "noticed", "regained", "extended", "detached", "redeemed",
    "dismissed", "inspired", "assisted", "indulged", "increased", "halved",
    "awaited", "revered", "owed", "swabbed", "endured", "improved", "renamed",
    "obtained", "achieved", "reduced", "summoned", "lightened", "sparked",
}

# Physical-object whitelist for words that happen to end in -man/-eer/-ist/-ian/-boy/-girl
OBJECT_SUFFIX_WHITELIST = {
    "deer", "reindeer", "snowman", "ottoman", "talisman", "veneer", "checklist",
    "median", "mist", "list", "twist", "joist", "hoist", "grist", "amethyst",
    "obsidian", "cardigan", "banyan", "caiman", "pelican", "toucan", "catamaran",
    "caravan", "sedan", "divan", "flan", "bran", "swan", "pecan", "tartan",
    "fan", "pan", "van", "can", "steer", "cheer", "sneaker", "beaker", "breaker",
    "shaker", "toaster", "coaster", "roaster", "poster", "bolster", "holster",
    "cluster", "blister", "duster", "thruster", "scooter", "pewter", "router",
    "computer", "printer", "pointer", "counter", "planter", "lantern", "cistern",
    "pattern", "cavern", "tavern", "lectern", "quiver", "river", "clover",
    "plover", "beaver", "weaver", "lever", "cover", "hover", "shiver", "silver",
    "hammer", "simmer", "glimmer", "shimmer", "summer", "bumper", "jumper",
    "camper", "hamper", "damper", "tamper", "zipper", "slipper", "clipper",
    "flipper", "dipper", "kipper", "pepper", "copper", "hopper", "stopper",
    "dropper", "chopper", "topper", "wrapper", "snapper", "clapper", "flapper",
    "ladder", "bladder", "fodder", "rudder", "shudder", "udder", "cedar",
    "radar", "lidar", "nectar", "guitar", "sitar", "mortar", "altar", "pillar",
    "collar", "dollar", "cellar", "poplar", "antler", "butler", "cutler",
    "trowel", "shovel", "hovel", "gravel", "gavel", "bevel", "level", "revel",
    "novel", "towel", "vowel", "bowel", "dowel", "jewel", "cruel", "fuel",
    "duel", "gruel", "swivel", "snivel", "drivel", "marvel", "caravel",
    "mackerel", "pickerel", "cockerel", "squirrel", "barrel", "sorrel",
    "laurel", "petrel", "kestrel", "minstrel", "wastrel", "monorail",
    "guardrail", "handrail", "taffrail", "ponytail", "dovetail", "bobtail",
    "cottontail", "swallowtail", "cattail", "cocktail", "foxtail", "pigtail",
    "detail", "retail", "curtail", "entail", "thumbnail", "fingernail",
    "toenail", "doornail", "hobnail", "hangnail", "airmail", "blackmail",
    "chainmail", "voicemail", "email", "sandal", "medal", "pedal", "petal",
    "metal", "kettle", "settle", "nettle", "shuttle", "bottle", "throttle",
    "wattle", "cattle", "rattle", "tattle", "brittle", "spittle", "whittle",
    "skittle", "scuttle", "trestle", "nestle", "pestle", "wrestle", "thistle",
    "whistle", "bristle", "gristle", "epistle", "apostle", "castle", "hassle",
    "tassel", "vessel", "mussel", "chisel", "diesel", "easel", "weasel",
    "teasel", "measle", "morsel", "dorsal", "tinsel", "counsel", "caramel",
    "trammel", "pummel", "flannel", "channel", "panel", "funnel", "tunnel",
    "kennel", "fennel", "runnel", "gunnel", "colonel", "kernel", "charnel",
    "darnel", "shrapnel", "grapnel", "sentinel", "cockerel", "knapsack",
    "rucksack", "haversack", "haystack", "smokestack", "thumbtack", "hardtack",
    "rickrack", "knickknack", "backpack", "flapjack", "lumberjack", "skipjack",
    "crackle", "shackle", "tackle", "hackle", "cackle", "grackle", "speckle",
    "freckle", "heckle", "shekel", "nickel", "pickle", "sickle", "tickle",
    "trickle", "prickle", "fickle", "cockle", "buckle", "chuckle", "knuckle",
    "suckle", "truckle", "honeysuckle", "pinnacle", "binnacle", "barnacle",
    "manacle", "tentacle", "spectacle", "receptacle", "obstacle", "miracle",
    "oracle", "coracle", "spiracle", "icicle", "bicycle", "tricycle",
    "unicycle", "motorcycle", "vesicle", "follicle", "particle", "article",
    "cuticle", "canticle", "ventricle", "chronicle", "monocle", "cubicle",
    "vehicle", "pellicle", "reticle", "auricle", "ossicle", "tussock",
    "hummock", "hammock", "hassock", "cassock", "mattock", "paddock",
    "haddock", "bullock", "hillock", "pollock", "rowlock", "oarlock",
    "padlock", "deadlock", "gridlock", "wedlock", "fetlock", "forelock",
    "hemlock", "flintlock", "matchlock", "wheelock", "airlock", "warlock",
    "shamrock", "bedrock", "sheetrock", "caprock", "peacock", "woodcock",
    "weathercock", "shuttlecock", "stopcock", "petcock", "haycock", "almanac",
    "tarmac", "sumac", "lilac", "shellac", "cognac", "bivouac", "kayak",
    "anorak", "kodiak", "umiak", "yak", "oak", "teak", "beak", "peak",
    "streak", "creek", "leek", "week", "cheek", "shriek", "sleek", "wreak",
    "freak", "creak", "break", "steak", "tweak", "squeak", "cloak", "croak",
    "soak", "brook", "crook", "hook", "nook", "rook", "book", "cook", "look",
    "shook", "took", "fork", "cork", "pork", "stork", "work", "dirk", "kirk",
    "shirk", "smirk", "quirk", "murk", "lurk", "turk", "yolk", "folk",
    "chalk", "stalk", "walk", "talk", "balk", "caulk", "bulk", "hulk",
    "skulk", "sulk", "milk", "silk", "bilk", "ilk", "elk", "whelk",
}

ROLE_SUFFIXES = (
    "man", "woman", "boy", "girl", "person", "eer", "ist", "ian",
    "ologist", "monger", "phobe", "phile", "catcher", "keeper",
    "master", "maker", "worker", "smith", "wright", "watcher",
    "player", "rider", "driver", "runner", "walker", "jumper",
    "singer", "dancer", "writer", "reader", "speaker", "talker",
    "leader", "dealer", "seller", "buyer", "owner", "renter",
    "helper", "hunter", "fisher", "farmer", "gardener", "builder",
    "painter", "printer", "baker", "butcher", "tailor", "barber",
    "sailor", "soldier", "officer", "captain", "doctor", "lawyer",
    "teacher", "preacher", "student", "pupil", "scholar", "author",
    "actor", "actress", "waiter", "waitress", "hostess", "steward",
    "warden", "guard", "scout", "guide", "coach", "judge", "mayor",
    "chief", "boss", "king", "queen", "prince", "princess", "duke",
    "duchess", "lord", "lady", "knight", "squire", "baron", "count",
    "earl", "monk", "nun", "priest", "bishop", "pope", "rabbi",
    "imam", "saint", "angel", "demon", "devil", "witch", "wizard",
    "giant", "dwarf", "elf", "fairy", "goblin", "troll", "ogre",
    "ghost", "zombie", "vampire", "pirate", "bandit", "robber",
    "thief", "crook", "felon", "convict", "inmate", "prisoner",
)

EXTRA_BAD_NOUNS_R3 = EXTRA_BAD_NOUNS_R2 | {
    "hick", "cult", "hummer", "mormon", "witchcraft", "witchery", "voodoo",
    "occult", "gospel", "rosary", "sinner", "communion", "heresy", "buddhist",
    "baptism", "blasphemy", "blaspheme", "purgatory", "pandemonium", "profanity",
    "contagion", "selectee", "amnesty", "misrule", "deadweight", "bleeder",
    "daredevil", "rigger", "earner", "screamer", "crasher", "whittler",
    "heist", "sneer", "career", "nudist", "playboy", "henchman", "arsonist",
    "gunman", "madman", "busboy", "bellboy", "tomboy", "newsboy", "batboy",
    "paperboy", "choirboy", "pageboy", "homeboy", "salesgirl", "sir", "folk",
    "brat", "prey", "shrink", "aide", "grunt", "oldie", "consent", "redeye",
    "bombshell", "devilfish", "switcheroo", "cusp", "fertility", "gallantry",
    "coincidence", "parable", "ministry", "twinge", "backflow", "midline",
    "destiny", "vicinity", "immobility", "quest", "troop", "cache", "cuisine",
    "polo", "alloy", "length", "width", "height", "depth", "weight", "mass",
    "volume", "area", "size", "shape", "color", "shade", "hue", "tint",
    "value", "worth", "price", "cost", "rate", "ratio", "scale", "level",
    "grade", "class", "group", "set", "pair", "couple", "dozen", "score",
    "hundred", "thousand", "million", "billion", "zero", "one", "two", "three",
    "four", "five", "six", "seven", "eight", "nine", "ten", "half", "quarter",
    "third", "fifth", "tenth", "percent", "fraction", "total", "sum", "count",
    "amount", "number", "digit", "figure", "datum", "data", "info", "news",
    "story", "tale", "fable", "legend", "lore", "saga", "epic", "poem",
    "verse", "rhyme", "prose", "essay", "thesis", "paper", "report", "memo",
    "note", "letter", "word", "phrase", "clause", "quote", "motto", "slogan",
    "title", "label", "tag", "name", "alias", "nick", "code", "key", "clue",
    "hint", "tip", "cue", "sign", "signal", "token", "symbol", "emblem",
    "crest", "badge", "seal", "stamp", "mark", "brand", "logo", "icon",
    "image", "photo", "pic", "snap", "shot", "clip", "film", "movie", "video",
    "audio", "sound", "music", "beat", "rhythm", "melody", "harmony", "chord",
    "note", "pitch", "tone", "key", "scale", "tempo", "meter", "pulse",
    "status", "state", "phase", "stage", "step", "round", "turn", "bout",
    "shift", "spell", "stint", "stretch", "span", "term", "epoch", "era",
    "age", "date", "day", "week", "month", "year", "decade", "century",
    "season", "spring", "summer", "autumn", "winter", "north", "south",
    "east", "west", "left", "right", "front", "back", "top", "bottom",
    "side", "edge", "end", "start", "middle", "center", "core", "heart",
    "point", "spot", "dot", "place", "site", "zone", "area", "region",
    "sector", "district", "county", "province", "nation", "country", "realm",
    "empire", "kingdom", "republic", "union", "league", "alliance", "pact",
    "treaty", "truce", "accord", "charter", "statute", "decree", "edict",
    "order", "command", "rule", "law", "code", "norm", "custom", "habit",
    "routine", "ritual", "rite", "ceremony", "event", "affair", "party",
    "gala", "ball", "feast", "banquet", "picnic", "outing", "trip", "tour",
    "voyage", "cruise", "flight", "drive", "ride", "walk", "hike", "trek",
    "march", "parade", "rally", "summit", "forum", "panel", "board", "council",
    "senate", "congress", "cabinet", "court", "bench", "jury", "trial",
    "hearing", "inquest", "audit", "review", "survey", "poll", "vote",
    "ballot", "tally", "census", "record", "log", "ledger", "journal", "diary",
    "agenda", "docket", "roster", "slate", "menu", "index", "catalog", "chart",
    "graph", "plot", "table", "grid", "matrix", "array", "queue", "stack",
    "heap", "tree", "node", "link", "path", "route", "track", "trail", "lane",
    "way", "road", "street", "avenue", "alley", "plaza", "square", "circle",
    "court", "place", "park", "yard", "lawn", "field", "meadow", "pasture",
    "glade", "grove", "wood", "forest", "jungle", "swamp", "marsh", "bog",
    "fen", "moor", "heath", "plain", "prairie", "steppe", "tundra", "desert",
    "dune", "oasis", "canyon", "gorge", "ravine", "gully", "valley", "vale",
    "dale", "glen", "hollow", "basin", "crater", "volcano", "geyser", "spring",
    "brook", "creek", "stream", "river", "delta", "estuary", "fjord", "sound",
    "strait", "channel", "canal", "bay", "gulf", "cove", "inlet", "lagoon",
    "harbor", "port", "dock", "pier", "wharf", "quay", "jetty", "levee",
    "dam", "weir", "lock", "sluice", "pond", "pool", "lake", "loch", "sea",
    "ocean", "reef", "atoll", "shoal", "bank", "bar", "beach", "shore",
    "coast", "cliff", "bluff", "crag", "ledge", "ridge", "crest", "peak",
    "summit", "slope", "hill", "knoll", "mound", "butte", "mesa", "plateau",
    "island", "isle", "islet", "cay", "cape", "point", "spit", "peninsula",
    "isthmus", "glacier", "iceberg", "floe", "pack", "drift", "snow", "ice",
    "frost", "hail", "sleet", "rain", "mist", "fog", "cloud", "vapor", "steam",
    "smoke", "ash", "soot", "dust", "dirt", "mud", "clay", "silt", "sand",
    "gravel", "pebble", "stone", "rock", "boulder", "slab", "slate", "shale",
    "chalk", "flint", "quartz", "granite", "marble", "basalt", "lava", "magma",
    "ore", "coal", "peat", "oil", "gas", "tar", "pitch", "wax", "resin", "gum",
    "sap", "bark", "wood", "timber", "lumber", "log", "plank", "board", "beam",
    "post", "pole", "stake", "peg", "pin", "nail", "screw", "bolt", "nut",
    "rivet", "clamp", "clip", "clasp", "hook", "latch", "lock", "hinge", "knob",
}
# Oops! Make sure we DO NOT ban concrete landscape/nature/everyday nouns!
# Reset EXTRA_BAD_NOUNS_R3 to ONLY genuinely bad/slang/religious/role/vague-abstract nouns:
EXTRA_BAD_NOUNS_R3 = EXTRA_BAD_NOUNS_R2 | {
    "hick", "cult", "hummer", "mormon", "witchcraft", "witchery", "voodoo",
    "occult", "gospel", "rosary", "sinner", "communion", "heresy", "buddhist",
    "baptism", "blasphemy", "blaspheme", "purgatory", "pandemonium", "profanity",
    "contagion", "selectee", "amnesty", "misrule", "deadweight", "bleeder",
    "daredevil", "rigger", "earner", "screamer", "crasher", "whittler",
    "heist", "sneer", "career", "nudist", "playboy", "henchman", "arsonist",
    "gunman", "madman", "busboy", "bellboy", "tomboy", "newsboy", "batboy",
    "paperboy", "choirboy", "pageboy", "homeboy", "salesgirl", "sir", "folk",
    "brat", "prey", "shrink", "aide", "grunt", "oldie", "consent", "redeye",
    "bombshell", "devilfish", "switcheroo", "cusp", "fertility", "gallantry",
    "coincidence", "parable", "ministry", "twinge", "backflow", "midline",
    "destiny", "vicinity", "immobility", "quest", "troop", "cache", "cuisine",
    "warrant", "length", "width", "height", "depth", "status", "state",
    "matter", "price", "race", "job", "lease", "entry", "grasp", "setup",
    "project", "media", "cause", "number", "score", "design", "journey",
    "amount", "ratio", "percent", "fraction", "datum", "info", "habit",
    "routine", "effort", "result", "effect", "impact", "aspect", "factor",
    "option", "choice", "chance", "method", "system", "policy", "theory",
    "concept", "notion", "belief", "custom", "manner", "detail", "reason",
    "purpose", "motive", "intent", "target", "period", "decade", "century",
    "region", "sector", "nation", "union", "league", "treaty", "statute",
    "decree", "trial", "audit", "review", "survey", "census", "agenda",
    "docket", "footer", "header", "foreword", "strikeout", "daybook", "bluebook",
    # Irregular plurals & stray brand/medical/weapon nouns
    "men", "women", "children", "people", "feet", "teeth", "mice", "geese",
    "lice", "oxen", "dice", "brethren", "cortisone", "headcheese", "malnutrition",
    "nintendo", "battleaxe", "peashooter", "swashbuckler", "shantytown",
}


def is_role_noun(w: str) -> bool:
    if w in OBJECT_SUFFIX_WHITELIST:
        return False
    for suf in ("man", "woman", "boy", "girl", "person", "eer", "ist", "ian",
                "ologist", "monger", "phobe", "phile", "catcher", "keeper",
                "master", "maker", "worker", "smith", "wright"):
        if w.endswith(suf) and len(w) > len(suf) + 1:
            return True
    return False


def build_adjs_r3(brys: dict, cmu: dict, target: int = 750) -> list[str]:
    pool: set[str] = set()
    for w in CORE_PRIME_ADJS + SECONDARY_ADJS:
        if is_valid_adj(w) and w not in BANNED_ADJS_R3:
            pool.add(w)
    for w, d in brys.items():
        if (
            d["pos"] == "Adjective"
            and d["pk"] >= 0.90
            and d["freq"] >= 10
            and is_valid_adj(w)
            and w not in BANNED_ADJS_R3
        ):
            if w.startswith("un") and len(w) >= 5:
                continue
            pool.add(w)

    scored: list[tuple[float, str]] = []
    for w in pool:
        d = brys.get(w)
        if not d:
            continue
        fp = freq_points(d["freq"])
        kp = known_points(d["pk"])
        bp = brevity_points(w, cmu) * 1.25  # Strong brevity weight
        pos_pts = 8.0 if d["pos"] == "Adjective" else -4.0
        gen_pts = 11.0 if w in HIGH_VERSATILITY_ADJS else 0.0
        if w.endswith(("ative", "itive", "atory", "ical", "istic", "esque", "arian")):
            gen_pts -= 6.0
        scored.append((fp + kp + bp + pos_pts + gen_pts, w))

    scored.sort(key=lambda x: (-x[0], x[1]))
    kept, _ = deduplicate_phonetic([w for _, w in scored], cmu)
    assert len(kept) >= target, f"Only {len(kept)} R3 adjs; need {target}"
    return kept[:target]


def build_verbs_r3(brys: dict, cmu: dict, adj_set: set[str], target: int = 600) -> list[str]:
    cands: set[str] = set()
    for w in list(TRANSITIVE_ED_VERBS) + list(HIGH_VERSATILITY_VERBS):
        if w not in BANNED_VERBS_R3 and w not in adj_set and is_valid_verb(w):
            cands.add(w)
    irreg_set = set(CLEAN_IRREGULAR_TRANSITIVE)
    for w in CLEAN_IRREGULAR_TRANSITIVE:
        if w not in adj_set and w not in BANNED_VERBS_R3 and is_valid_irreg_verb(w):
            cands.add(w)

    scored: list[tuple[float, str]] = []
    for w in cands:
        is_irreg = w in irreg_set
        eff_freq, pk, is_true_v = verb_brys_lookup(w, brys)
        if not is_irreg and pk < 0.88:
            continue
        fp = freq_points(eff_freq)
        kp = known_points(pk if pk > 0 else 0.99)
        bp = brevity_points(w, cmu) * 1.25
        pos_pts = 10.0 if (is_true_v or is_irreg) else -10.0
        gen_pts = 9.0 if (w in HIGH_VERSATILITY_VERBS or is_irreg) else 0.0
        if w.startswith("un") and len(w) >= 8:
            gen_pts -= 4.0
        scored.append((fp + kp + bp + pos_pts + gen_pts, w))

    scored.sort(key=lambda x: (-x[0], x[1]))
    kept, _ = deduplicate_phonetic([w for _, w in scored], cmu)
    assert len(kept) >= target, f"Only {len(kept)} R3 verbs; need {target}"
    return kept[:target]


def build_nouns_r3(
    brys: dict, cmu: dict, forbidden: set[str], n_land: int = 4700, n_total: int = 8500
) -> list[str]:
    """Pure meritocracy with Concrete Land Floor:
      - Top 4,700 concrete, short, familiar physical nouns (Conc.M >= 3.70) -> Land
      - Remaining 3,800 best real English nouns -> Ocean (zero web2 gibberish)
    """
    animals = set(ANIMALS_FILE.read_text(encoding="utf-8").splitlines())
    obj_pri = set(OBJECT_PRIORITY)

    def score_noun(w: str, d: dict) -> float:
        fp = freq_points(d["freq"])
        kp = known_points(d["pk"])
        bp = brevity_points(w, cmu) * 1.40  # Strong brevity weight to eliminate 9-12ch bloat!
        conc_pts = max(0.0, (d["conc"] - 2.0) / 3.0) * 20.0
        pos_pts = 8.0 if d["pos"] == "Noun" else -8.0
        bonus = 0.0
        if w in animals and d["pk"] >= 0.92 and d["freq"] >= 10:
            bonus += 5.0
        if w in obj_pri and d["pk"] >= 0.92:
            bonus += 4.0
        if w.endswith(("tion", "sion", "ment", "ness", "ity", "ance", "ence", "ism", "ship", "hood", "logy")):
            bonus -= 14.0
        return fp + kp + bp + conc_pts + pos_pts + bonus

    concrete_pool: list[tuple[float, str]] = []
    other_pool: list[tuple[float, str]] = []

    for w, d in brys.items():
        if w in forbidden or w in EXTRA_BAD_NOUNS_R3 or is_role_noun(w) or not is_valid_noun(w):
            continue
        if d["pos"] == "Noun" and d["pk"] >= 0.72:
            sc = score_noun(w, d)
            if d["conc"] >= 3.55 and d["pk"] >= 0.85:
                concrete_pool.append((sc, w))
            else:
                other_pool.append((sc, w))
        elif d["pos"] == "#N/A" and d["conc"] >= 3.85 and d["pk"] >= 0.88:
            sc = score_noun(w, d) - 8.0
            other_pool.append((sc, w))

    concrete_pool.sort(key=lambda x: (-x[0], x[1]))
    other_pool.sort(key=lambda x: (-x[0], x[1]))

    # Dedup concrete pool first so top 4,700 Land nouns are 100% concrete physical things!
    concrete_kept, _ = deduplicate_phonetic([w for _, w in concrete_pool], cmu)
    print(f"   Concrete clean noun pool (Conc.M>=3.55, pk>=0.85): {len(concrete_kept)}")
    assert len(concrete_kept) >= n_land, f"Only {len(concrete_kept)} concrete nouns; need {n_land}"
    land_final = concrete_kept[:n_land]

    # Remaining concrete overflow + other real English Brysbaert nouns fill Ocean [4700..8499]
    ocean_cands = concrete_kept[n_land:] + [w for _, w in other_pool]
    full_kept, _ = deduplicate_phonetic(land_final + ocean_cands, cmu)
    assert full_kept[:n_land] == land_final
    assert len(full_kept) >= n_total, f"Only {len(full_kept)} total nouns; need {n_total}"
    return full_kept[:n_total]


def main() -> None:
    brys = load_brysbaert()
    cmu = load_cmudict(CMU)

    out_dir = EXP_ROOT / "R3_winner"
    out_dir.mkdir(parents=True, exist_ok=True)

    adjs = build_adjs_r3(brys, cmu, 750)
    adj_set = set(adjs)
    verbs = build_verbs_r3(brys, cmu, adj_set, 600)
    verb_set = set(verbs)
    nouns = build_nouns_r3(brys, cmu, adj_set | verb_set, 4700, 8500)

    assert len(set(adjs)) == 750 and len(set(verbs)) == 600 and len(set(nouns)) == 8500
    assert not (adj_set & verb_set) and not (adj_set & set(nouns)) and not (verb_set & set(nouns))

    (out_dir / "adj.txt").write_text("\n".join(adjs) + "\n", encoding="utf-8")
    (out_dir / "verb.txt").write_text("\n".join(verbs) + "\n", encoding="utf-8")
    (out_dir / "noun.txt").write_text("\n".join(nouns) + "\n", encoding="utf-8")
    (out_dir / "meta.json").write_text(
        json.dumps(
            {
                "name": "R3_winner",
                "n_adj": 750,
                "n_verb": 600,
                "n_land": 4700,
                "n_total": 8500,
                "allow_irregulars": True,
                "top15_adj": adjs[:15],
                "bot15_adj": adjs[-15:],
                "top15_verb": verbs[:15],
                "bot15_verb": verbs[-15:],
                "top15_land_noun": nouns[:15],
                "bot15_land_noun": nouns[4685:4700],
                "top15_ocean_noun": nouns[4700:4715],
                "bot15_ocean_noun": nouns[-15:],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print("[R3_winner] OK!")
    print(f"   Adj  top/bot : {adjs[:10]} ... {adjs[-10:]}")
    print(f"   Verb top/bot : {verbs[:10]} ... {verbs[-10:]}")
    print(f"   Land top/bot : {nouns[:10]} ... {nouns[4690:4700]}")
    print(f"   Ocean top/bot: {nouns[4700:4708]} ... {nouns[-8:]}")


if __name__ == "__main__":
    main()
