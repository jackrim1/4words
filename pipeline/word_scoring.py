"""Shared Option 2 Smooth Merit Scoring Helpers for 4words Wordlist Builders.

Computes interpretable psycholinguistic, brevity, and combinatorial slot-fit scores from
Brysbaert Concreteness (Conc.M, Percent_known, SUBTLEX, Dom_Pos) + CMUdict syllables so:
  - Top 4,700 overall nouns -> Land (short, familiar animate creatures & concrete physical things)
  - Next 3,800 overall nouns -> Ocean (100% real Brysbaert English words, zero web2 gibberish)
  - Top 750 positive/neutral, short, universally combinable adjectives -> adj.txt
  - Top 600 strictly transitive past-tense verbs (~545 -ed + ~55 short irregulars) -> verb.txt
"""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path

VOWEL_PHONES = {
    "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY",
    "IH", "IY", "OW", "OY", "UH", "UW",
}

# Universally combinatorial, positive/neutral, everyday adjectives
HIGH_VERSATILITY_ADJS = {
    "nice", "good", "warm", "cool", "tiny", "huge", "tall", "wide", "soft", "loud",
    "fast", "slow", "calm", "kind", "bold", "neat", "safe", "pure", "rich", "dark",
    "pale", "pink", "blue", "free", "real", "true", "easy", "lazy", "cute", "glad",
    "busy", "rare", "mild", "flat", "deep", "high", "low", "new", "old", "red",
    "tan", "icy", "shy", "odd", "dry", "hot", "dim", "big", "long", "fine", "full",
    "thin", "lean", "ripe", "tame", "fair", "firm", "keen", "trim", "snug", "tidy",
    "vast", "mini", "slim", "near", "far", "sunny", "rainy", "windy", "snowy",
    "foggy", "misty", "fuzzy", "fluffy", "silky", "shiny", "bright", "sweet",
    "fresh", "crisp", "clean", "sharp", "round", "happy", "lucky", "funny", "silly",
    "smart", "brave", "proud", "quiet", "quick", "heavy", "light", "empty", "solid",
    "plain", "grand", "royal", "magic", "jolly", "merry", "vivid", "gentle",
    "clever", "humble", "polite", "honest", "modern", "simple", "steady", "sturdy",
    "sleepy", "hungry", "wooden", "golden", "rusty", "cloudy", "breezy", "stormy",
    "chilly", "frosty", "dusty", "sandy", "rocky", "mossy", "leafy", "bumpy",
    "curly", "wavy", "glossy", "smooth", "rough", "tough", "hollow", "narrow",
    "short", "small", "large", "giant", "little", "white", "black", "green",
    "brown", "yellow", "purple", "orange", "silvery", "clear", "early", "late",
    "ready", "open", "close", "still", "whole", "extra", "pretty", "lovely",
    "friendly", "peaceful", "cheerful", "playful", "helpful", "hopeful", "useful",
    "careful", "colorful", "wonderful", "beautiful", "joyful", "graceful",
    "powerful", "ancient", "classic", "fancy", "comfy", "crispy", "crunchy",
    "salty", "spicy", "tasty", "tangy", "zesty", "minty", "smoky", "toasty",
    "fruity", "nutty", "cheesy", "soapy", "sparkly", "starry", "shady", "shadowy",
    "frozen", "woven", "hidden", "secret", "famous", "popular", "common", "normal",
    "natural", "special", "unique", "proper", "direct", "exact", "basic", "major",
    "local", "global", "central", "coastal", "arctic", "polar", "tropical",
    "vintage", "antique", "retro", "novel", "sleek", "plush", "woolly", "shaggy",
    "spiky", "prickly", "bendy", "bouncy", "springy", "spongy", "stretchy",
    "rubbery", "glassy", "stony", "earthy", "woodsy", "wintry", "balmy", "arid",
    "dewy", "hazy", "gritty", "grainy", "chalky", "waxy", "flaky", "crumbly",
    "brittle", "fragile", "delicate", "dainty", "chunky", "compact", "slender",
    "boxy", "square", "oval", "steep", "broad", "shallow", "blunt", "pointy",
    "jagged", "crooked", "zigzag", "spiral", "plaid", "tartan", "frilly", "wrinkly",
    "crinkly", "knotty", "rustic", "homey", "casual", "formal", "classy", "posh",
    "pristine", "spotless", "awesome", "terrific", "superb", "fantastic", "epic",
    "iconic", "cosmic", "lunar", "solar", "electric", "magnetic", "magical",
    "musical", "melodic", "rhythmic", "comic", "dramatic", "energetic", "athletic",
    "artistic", "creative", "active", "lively", "nimble", "agile", "swift",
    "speedy", "rapid", "brisk", "zippy", "snappy", "peppy", "perky", "quirky",
    "goofy", "cheery", "bubbly", "cuddly", "feisty", "scrappy", "plucky", "eager",
    "alert", "awake", "asleep", "drowsy", "dreamy", "mellow", "chill", "silent",
    "noisy", "bashful", "modest", "noble", "regal", "mighty", "heroic", "fearless",
    "daring", "loyal", "faithful", "trusty", "kindly", "tender", "fond", "content",
    "blissful", "gleeful", "grateful", "thankful", "thoughtful", "mindful", "wise",
    "witty", "crafty", "handy", "thrifty",
}

# Negative, gloomy, clinical, nationality, religion, or narrow/awkward adjectives
BANNED_POOR_ADJS = {
    "dead", "dying", "fatal", "lethal", "mortal", "morbid", "sickly", "seasick",
    "tragic", "awful", "horrible", "terrible", "dreadful", "miserable", "pathetic",
    "pitiful", "hopeless", "helpless", "useless", "worthless", "reckless", "careless",
    "ruthless", "heartless", "mindless", "shameless", "spineless", "gutless",
    "harmful", "painful", "hateful", "spiteful", "vengeful", "wasteful", "sinful",
    "shameful", "mournful", "fearful", "stressful", "doubtful", "anxious", "nervous",
    "jealous", "envious", "furious", "vicious", "malicious", "noxious", "obnoxious",
    "tedious", "hideous", "heinous", "ominous", "treacherous", "dangerous", "hazardous",
    "poisonous", "venomous", "infectious", "contagious", "cancerous", "paranoid",
    "manic", "frantic", "chaotic", "erratic", "neurotic", "psychotic", "narcotic",
    "toxic", "septic", "acidic", "caustic", "drastic", "cynical", "skeptical",
    "critical", "clinical", "brutal", "immoral", "illegal", "illicit", "corrupt",
    "bankrupt", "abrupt", "hostile", "sterile", "senile", "vile", "foul", "cruel",
    "dismal", "vulgar", "obscene", "abusive", "evasive", "impure", "inhuman",
    "nasty", "evil", "angry", "sad", "grim", "glum", "bleak", "dreary", "gloomy",
    "gross", "slimy", "scary", "creepy", "spooky", "eerie", "weird", "greedy",
    "stingy", "selfish", "petty", "bossy", "crabby", "cranky", "grumpy", "moody",
    "pushy", "snobby", "bratty", "whiny", "needy", "clingy", "shady", "fishy",
    "dodgy", "phony", "fake", "bogus", "lousy", "crappy", "trashy", "tacky",
    "soggy", "boggy", "moldy", "musty", "junky", "mangy", "sketchy", "touchy",
    "prissy", "icky", "yucky", "bad", "worse", "worst", "wrong", "sorry", "guilty",
    "ashamed", "afraid", "scared", "lonely", "lonesome", "poor", "broke", "cheap",
    "harsh", "fierce", "savage", "violent", "bitter", "stale", "rancid", "putrid",
    "sour", "gaunt", "scrawny", "ugly", "dumb", "stupid", "foolish", "fickle",
    "trivial", "moot", "ajar", "euro", "feline", "canine", "bovine", "equine",
    "conic", "baroque", "cyclic", "orbital", "rotary", "modular", "botanic", "awash",
    "aloft", "akin", "bygone", "comely", "demure", "bespoke", "curt", "corky",
    "windup", "inlaid", "laidback", "culinary", "optical", "thermal", "colonial",
    "atomic", "cubic", "concave", "convex", "piquant", "plenary", "pluvial", "ovoid",
    "fugal", "ionic", "metric", "numeric", "linear", "optic", "focal", "primal",
    "prodigal", "profuse", "paltry", "garish", "gaudy", "lurid", "meager", "oblique",
    "pompous", "pungent", "staid", "reedy", "natty", "bonny", "briny", "tufty",
    "roasty", "flinty", "glowy", "beachy", "blocky", "bookish", "cryptic", "livid",
    "marital", "sexual", "racial", "ethnic", "tribal", "mental", "verbal", "oral",
    "nasal", "penal", "venal", "fetal", "natal", "total", "vital", "male", "female",
    "human", "civil", "legal", "roman", "greek", "latin", "celtic", "nordic",
    "french", "german", "spanish", "british", "english", "american", "irish",
    "scottish", "welsh", "dutch", "swiss", "italian", "russian", "chinese",
    "japanese", "korean", "indian", "asian", "african", "european", "arabic",
    "persian", "turkish", "polish", "swedish", "danish", "norwegian", "finnish",
    "mexican", "canadian", "brazilian", "cuban", "egyptian", "mayan", "aztec",
    "jewish", "muslim", "islamic", "christian", "catholic", "hindu", "buddhist",
    "biblical", "hebrew", "soviet", "nazi", "fascist", "liberal", "federal",
    "national", "political", "military", "nuclear", "medical", "surgical", "dental",
    "chronic", "acute", "pregnant", "virgin", "single", "married", "divorced",
    "widowed", "naked", "nude", "bare", "raw", "wet", "moist", "hot", "sexy",
    "horny", "saucy", "liable", "slinky", "homely", "geeky", "nerdy", "groggy",
    "steamy", "obscure", "flimsy", "extinct", "newborn", "dorky", "flabby", "preppy",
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
    "cruddy", "clumpy", "fateful", "flirty", "barren", "coy", "sulky", "rowdy",
    "uptight", "ducky", "bodily", "freaky", "shifty", "ghostly", "wheezy", "manly",
    "vague", "sane", "driven", "actual", "humane", "docile", "discreet", "burly",
    "airborne", "extreme", "intense", "double", "triple", "half", "ultra", "mega",
    "micro", "vocal", "moral", "equal", "final", "loony", "screechy", "tabloid",
    "inert", "genetic", "nosey", "askew", "viable", "cardiac", "darn", "utter",
    "onstage", "dicey", "inept", "bizarre", "gothic", "sly", "anti", "phoney",
    "gloom", "grimy", "dopey",
    # Extra awkward / non-adj / negative audit bans
    "sicken", "relent", "hurtful", "porky", "wormy", "grubby", "weepy",
    "childish", "wimpy", "snide", "crummy", "screwy", "daft", "loopy",
    "kooky", "viral", "saline", "facial", "vice", "hooky", "tartar", "soy",
    "hula", "duplex", "psychic", "martial", "dire", "severe", "absurd",
    "faulty", "iffy", "privy", "trite", "obtuse", "causal", "boozy",
    "grisly", "carsick", "snippy", "scummy", "snooty", "klutzy", "mouthy",
    "uppity", "spastic", "deathly", "mucky", "ditzy", "achy", "teary",
    "gastric", "phobic", "virile", "elderly", "homesick",
}

# Universally versatile, vivid, everyday transitive -ed verbs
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
    "cheered", "protected", "invited", "discovered", "delivered", "created",
    "celebrated", "launched", "waved", "twisted", "hammered", "piled", "sheltered",
    "tied", "cracked", "healed", "nested", "captured", "twined", "snagged", "dunked",
    "dipped", "doodled", "blended", "bundled", "buried", "combed", "dangled",
    "decorated", "dragged", "dressed", "edited", "emptied", "jiggled", "jotted",
    "looped", "lured", "muffled", "nudged", "padded", "plucked", "poached", "popped",
    "praised", "prodded", "quenched", "rattled", "reeled", "rifled", "ruffled",
    "rummaged", "rustled", "scoured", "scraped", "scribbled", "scrubbed", "scuffed",
    "shoveled", "shuffled", "shushed", "skimmed", "sloshed", "smudged", "snapped",
    "snatched", "snipped", "soaked", "soothed", "splashed", "spooled", "spruced",
    "squashed", "squeezed", "stashed", "stewed", "stowed", "stretched", "swirled",
    "swished", "tamed", "tangled", "tapped", "tethered", "thawed", "thumped",
    "toppled", "trimmed", "tripled", "tugged", "tweaked", "twiddled", "uncapped",
    "unclipped", "uncoiled", "uncorked", "uncovered", "unfolded", "unhooked",
    "unknotted", "unlatched", "unpinned", "unsealed", "untangled", "unwrapped",
    "unzipped", "updated", "uplifted", "uprooted", "vacuumed", "varnished", "veiled",
    "vented", "wagged", "wedged", "whiffed", "whittled", "widened", "winched",
    "wrenched", "wrinkled", "yanked", "zippered",
}

# Strictly banned intransitive, narrow denominal, modal-stem, or bureaucratic verbs
BANNED_POOR_VERBS = {
    "canned", "willed", "mayed", "musted",
    "sided", "roofed", "windowed", "seconded", "tabled", "zoned", "breaded",
    "jacketed", "pocketed", "tented", "tubed", "badged", "carpeted", "dished",
    "termed", "zeroed", "phased", "ticketed", "carded", "palmed", "shelled",
    "walled", "homed", "worded", "sunned", "quartered", "fielded", "stationed",
    "schooled", "headed", "backed", "stilled", "suited", "banked", "voiced",
    "winged", "ported", "housed", "grounded", "booked", "crowned", "darned",
    "clouded", "wheeled", "shouldered", "sectioned", "distanced", "tanked",
    "ducked", "penned", "belted", "decked", "pulsed", "ranged", "sandwiched",
    "routed", "sported", "scripted", "titled", "dubbed", "catered", "inserted",
    "cased", "weathered", "credited", "warranted", "cited", "deemed", "billed",
    "classed", "bailed", "shored", "tailed", "bonded", "cabled", "pegged",
    "edged", "coupled", "plugged", "collared", "exposed", "tooled", "stuffed",
    "topped", "mastered", "escorted", "reared", "lapped", "thumbed", "soaped",
    "bathed", "showered", "courted", "cupped", "roped", "swelled", "touched",
    "grabbed", "desired", "excited", "satisfied", "pleased", "charmed",
    "fired", "lied", "ruined", "wasted", "damned", "accused", "injured",
    "disturbed", "suspected", "terrified", "spoiled", "crushed", "infected",
    "abandoned", "confused", "forced", "trapped", "busted", "screwed", "trampled",
    # Intransitive verbs
    "swayed", "roamed", "faded", "wobbled", "varied", "veered", "swerved",
    "strolled", "hovered", "perched", "roosted", "toiled", "knelt", "leaped",
    "peered", "glossed", "shimmered", "sparkled", "rippled", "tinkled", "hummed",
    "whistled", "whirled", "echoed", "dripped", "escaped", "survived", "rushed",
    "hurried", "stepped", "walked", "worked", "waited", "paused", "rested",
    "slept", "breathed", "hopped", "arrived", "departed", "occurred", "happened",
    "existed", "acted", "behaved", "blushed", "boasted", "chatted", "cheated",
    "clapped", "collapsed", "competed", "complained", "cooperated", "coughed",
    "crawled", "cried", "danced", "decayed", "differed", "dined", "disappeared",
    "dived", "dozed", "drifted", "drooled", "drowned", "erupted", "excelled",
    "expired", "exploded", "failed", "fainted", "feasted", "fidgeted", "fizzled",
    "flinched", "floated", "flocked", "flopped", "flourished", "flowed", "fluttered",
    "foamed", "frowned", "gambled", "gaped", "gasped", "gazed", "giggled",
    "glanced", "glared", "gleamed", "glided", "glistened", "glittered", "gloated",
    "glowed", "groaned", "growled", "grumbled", "grunted", "hesitated", "hiked",
    "hissed", "hobbled", "honked", "hooted", "howled", "huddled", "idled",
    "intervened", "itched", "jabbered", "jeered", "jested", "jogged", "joked",
    "jumped", "lagged", "laughed", "leaked", "leaned", "lingered", "listened",
    "lived", "loitered", "longed", "loomed", "lounged", "lumbered", "lunged",
    "lurked", "marched", "mattered", "meditated", "meowed", "migrated", "mingled",
    "moaned", "moped", "mourned", "mumbled", "murmured", "mused", "muttered",
    "napped", "nodded", "oozed", "opted", "panted", "participated", "peaked",
    "peeked", "peeped", "perished", "persisted", "pined", "pivoted", "pleaded",
    "plodded", "plopped", "plummeted", "plunged", "posed", "pounced", "pouted",
    "pranced", "prayed", "prevailed", "proceeded", "profited", "proliferated",
    "prospered", "protested", "prowled", "purred", "quaked", "quarreled",
    "quavered", "quivered", "raced", "raged", "rained", "rambled", "ranted",
    "raved", "reacted", "rebelled", "rebounded", "receded", "reclined",
    "recovered", "recurred", "reeked", "reigned", "rejoiced", "relapsed",
    "relaxed", "relied", "remained", "reminisced", "replied", "resided",
    "resigned", "resonated", "resorted", "responded", "retaliated", "retired",
    "retreated", "reveled", "revolved", "roared", "rocketed", "romped", "rotted",
    "rusted", "sagged", "salivated", "sauntered", "scampered", "scoffed",
    "scowled", "scrambled", "screamed", "scurried", "seethed", "shivered",
    "shouted", "shrieked", "shrugged", "shuddered", "sighed", "simmered",
    "sinned", "sizzled", "skated", "skidded", "skied", "slacked", "slouched",
    "slumbered", "slumped", "smiled", "smirked", "smoldered", "snarled",
    "sneered", "sneezed", "snickered", "sniffed", "sniffled", "snored", "snorted",
    "snowed", "soared", "sobbed", "socialized", "somersaulted", "speculated",
    "sprinted", "sprouted", "squatted", "squawked", "squeaked", "squealed",
    "squinted", "squirmed", "staggered", "stagnated", "stammered", "stared",
    "starved", "stayed", "stemmed", "stumbled", "stuttered", "subsided",
    "succeeded", "succumbed", "suffered", "sufficed", "sulked", "surfaced",
    "surged", "swaggered", "swarmed", "sweated", "swooned", "swooped", "talked",
    "tapered", "tarried", "teemed", "teetered", "thrived", "throbbed", "thundered",
    "tiptoed", "tittered", "toddled", "tottered", "towered", "traveled",
    "trembled", "trespassed", "trickled", "tripped", "triumphed", "trotted",
    "trudged", "tumbled", "twinkled", "twitched", "vacationed", "vanished",
    "ventured", "vibrated", "vied", "volunteered", "vomited", "voted", "waddled",
    "waded", "wafted", "wagered", "wailed", "waltzed", "wandered", "waned",
    "warbled", "wavered", "wept", "wheezed", "whimpered", "whined", "whinnied",
    "whirred", "wiggled", "wilted", "winced", "winked", "withered", "wondered",
    "wooed", "worried", "wrangled", "wrestled", "wriggled", "writhed", "yapped",
    "yawned", "yearned", "yelled", "yelped", "yielded", "yodeled", "zigzagged",
    "zoomed", "graduated", "agreed", "disagreed", "belonged", "consisted",
    "depended", "resulted", "amounted", "appealed", "applied", "cared", "dealt",
    "dwelt", "referred", "seemed", "hoped", "dreamed", "dared",
    # Bureaucratic / narrow leftovers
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
    "confirmed", "reviewed", "influenced", "attended", "countered", "identified",
    "performed", "expressed", "exercised", "provided", "demanded", "described",
    "managed", "valued", "intended", "directed", "refused", "convinced", "assured",
    "recalled", "detailed", "contested", "accepted", "considered", "addressed",
    "completed", "supported", "continued", "discussed", "corrected", "allowed",
    "concerned", "deserved", "suggested", "reminded", "recognized", "preferred",
    "requested", "claimed", "supposed", "excused", "caused", "ended", "answered",
    "ordered", "promised", "planned", "sensed", "controlled", "figured",
    "explained", "reported", "stated", "expected", "decided", "realized",
    "respected", "proved", "involved", "mentioned", "noticed", "regained",
    "extended", "detached", "redeemed", "dismissed", "inspired", "assisted",
    "indulged", "increased", "halved", "awaited", "revered", "owed", "swabbed",
    "endured", "improved", "renamed", "obtained", "achieved", "reduced",
    "summoned", "lightened", "sparked", "polled", "quoted", "ushered",
    "exhausted", "skimmed", "sloped", "conceived", "occupied", "inferred",
    "portrayed", "stylized", "predicted", "pronounced", "married", "resisted",
    "emitted",
}

# Physical objects that happen to end in human-role suffixes (-man/-eer/-ist/-ian/-boy/-girl)
OBJECT_SUFFIX_WHITELIST = {
    "deer", "reindeer", "snowman", "ottoman", "talisman", "veneer", "checklist",
    "median", "mist", "list", "twist", "joist", "hoist", "grist", "amethyst",
    "obsidian", "cardigan", "banyan", "caiman", "pelican", "toucan", "catamaran",
    "caravan", "sedan", "divan", "flan", "bran", "swan", "pecan", "tartan",
    "fan", "pan", "van", "can", "steer", "cheer", "sneaker", "beaker", "breaker",
    "shaker", "toaster", "coaster", "roaster", "poster", "bolster", "holster",
    "cluster", "duster", "thruster", "scooter", "pewter", "router", "computer",
    "printer", "pointer", "counter", "planter", "lantern", "cistern", "pattern",
    "cavern", "tavern", "lectern", "quiver", "river", "clover", "plover",
    "lever", "cover", "silver", "hammer", "summer", "bumper", "jumper", "hamper",
    "zipper", "slipper", "clipper", "flipper", "dipper", "kipper", "pepper",
    "copper", "hopper", "stopper", "dropper", "chopper", "topper", "wrapper",
    "snapper", "clapper", "flapper", "ladder", "rudder", "cedar", "radar",
    "nectar", "guitar", "sitar", "mortar", "altar", "pillar", "collar", "dollar",
    "cellar", "poplar", "antler", "trowel", "shovel", "gravel", "gavel", "bevel",
    "level", "novel", "towel", "dowel", "jewel", "fuel", "swivel", "marvel",
    "caravel", "mackerel", "squirrel", "barrel", "sorrel", "laurel", "petrel",
    "kestrel", "monorail", "guardrail", "handrail", "taffrail", "ponytail",
    "dovetail", "bobtail", "cottontail", "cattail", "foxtail", "doornail",
    "sandal", "medal", "pedal", "petal", "metal", "kettle", "nettle", "shuttle",
    "bottle", "throttle", "wattle", "rattle", "trestle", "pestle", "thistle",
    "whistle", "bristle", "castle", "tassel", "vessel", "mussel", "chisel",
    "diesel", "easel", "weasel", "morsel", "tinsel", "caramel", "flannel",
    "channel", "panel", "funnel", "tunnel", "kennel", "fennel", "kernel",
    "knapsack", "rucksack", "haystack", "smokestack", "thumbtack", "backpack",
    "flapjack", "skipjack", "tackle", "grackle", "speckle", "nickel", "pickle",
    "buckle", "honeysuckle", "pinnacle", "binnacle", "barnacle", "tentacle",
    "spectacle", "icicle", "bicycle", "tricycle", "unicycle", "monocle",
    "cubicle", "vehicle", "hammock", "hassock", "paddock", "haddock", "hillock",
    "padlock", "oarlock", "shamrock", "bedrock", "peacock", "woodcock",
    "almanac", "tarmac", "sumac", "lilac", "shellac", "kayak", "anorak", "yak",
    "oak", "teak", "beak", "peak", "creek", "leek", "cloak", "brook", "hook",
    "nook", "rook", "book", "fork", "cork", "stork", "chalk", "milk", "silk", "elk",
}

ROLE_SUFFIXES = (
    "man", "woman", "boy", "girl", "person", "eer", "ist", "ian",
    "ologist", "monger", "phobe", "phile", "catcher", "keeper",
    "master", "maker", "worker", "smith", "wright",
)

# Abstract / vague / verb-homograph nouns excluded from Land/Ocean so phrases feel tangible
VAGUE_OR_NONTHING_NOUNS = {
    "deal", "fact", "idea", "kind", "part", "side", "sort", "type", "way",
    "thing", "stuff", "item", "unit", "form", "mode", "role", "rule", "term",
    "case", "base", "rate", "rank", "mark", "sign", "note", "name", "word",
    "line", "list", "plan", "goal", "aim", "end", "start", "stop", "rest",
    "wait", "stay", "move", "turn", "step", "jump", "fall", "drop", "rise",
    "lift", "push", "pull", "hold", "grip", "grab", "slip", "trip", "skip",
    "hop", "leap", "run", "jog", "walk", "hike", "ride", "drive", "fly",
    "swim", "dive", "sail", "row", "surf", "ski", "skate", "climb", "crawl",
    "roll", "spin", "twist", "bend", "fold", "wrap", "pack", "load", "dump",
    "pour", "drip", "leak", "flow", "rush", "gush", "splash", "spray", "help",
    "care", "love", "like", "want", "need", "wish", "hope", "luck", "fate",
    "chance", "risk", "bet", "swap", "trade", "sale", "buy", "cost", "fee",
    "fine", "bill", "pay", "wage", "rent", "tip", "gift", "prize", "award",
    "bonus", "perk", "gain", "loss", "win", "draw", "tie", "match", "game",
    "play", "fun", "joy", "glee", "bliss", "peace", "calm", "ease", "grace",
    "charm", "wit", "zest", "pep", "vim", "vigor", "force", "power", "might",
    "strength", "energy", "speed", "pace", "tempo", "time", "age", "era",
    "year", "month", "week", "day", "hour", "minute", "second", "moment",
    "instant", "past", "future", "now", "today", "tonight", "morning", "noon",
    "evening", "night", "midnight", "dawn", "dusk", "truth", "sense", "mind",
    "soul", "spirit", "mood", "tone", "style", "taste", "smell", "scent",
    "odor", "sound", "noise", "voice", "speech", "talk", "chat", "call",
    "shout", "yell", "cry", "laugh", "smile", "grin", "frown", "gaze", "stare",
    "glance", "look", "view", "sight", "scene", "show", "act", "drama",
    "comedy", "opera", "ballet", "dance", "song", "tune", "hymn", "chant",
    "choir", "band", "jam", "gig", "tour", "status", "state", "matter",
    "price", "race", "job", "lease", "entry", "grasp", "setup", "project",
    "media", "cause", "number", "score", "design", "journey", "amount",
    "ratio", "percent", "fraction", "datum", "info", "habit", "routine",
    "effort", "result", "effect", "impact", "aspect", "factor", "option",
    "choice", "method", "system", "policy", "theory", "concept", "notion",
    "belief", "custom", "manner", "detail", "reason", "purpose", "motive",
    "intent", "target", "period", "decade", "century", "region", "sector",
    "nation", "union", "league", "treaty", "statute", "decree", "trial",
    "audit", "review", "survey", "census", "agenda", "docket", "footer",
    "header", "foreword", "strikeout", "daybook", "bluebook", "length",
    "width", "height", "depth", "warrant", "troop", "cache", "cuisine",
    "quest", "destiny", "vicinity", "immobility", "ministry", "twinge",
    "backflow", "midline", "cusp", "fertility", "gallantry", "coincidence",
    "parable", "sir", "folk", "brat", "prey", "shrink", "aide", "grunt",
    "oldie", "consent", "redeye", "bombshell", "devilfish", "switcheroo",
    "farce", "sanity", "fatigue", "triumph", "reign", "update", "blather",
    "oratory", "compounder", "subtext", "expander", "menace", "prayer",
    "solvent", "webfoot", "clampdown", "subdivision", "controversy",
    "congestion", "admission", "dominance", "corruption", "personage",
    "underworld", "apathy", "infamy", "freethinker", "sidekick", "affiliate",
    "relent", "charade", "turnoff", "relapse", "upscale", "brainwork",
    "noncombat", "dignity", "detachment", "obedience", "heredity",
    "propriety", "sponsorship", "encirclement", "deference", "noncommittal",
    "coherence", "redemption", "telethon", "heft", "locale", "markup",
    "completion", "fib", "gutter", "imbalance", "commandment", "ejection",
    "severity", "parlay", "election", "defense", "senate", "stunt", "payback",
    "millionth", "intermission", "liberation", "supervision", "audacity",
    "significance", "aeration", "pleasantry", "dexterity", "logarithm",
    "abracadabra", "subcompact", "exhale", "bogey", "alum", "site", "browser",
    "scrawl", "gallop", "blinker", "scooper", "cottonmouth", "cryptograph",
    "carpetbag", "congregation", "lowercase", "sideswipe", "shovelful",
    "whiskbroom", "photomontage", "tinplate", "peeve", "infield", "multiplex",
    "inductor", "beefsteak", "unpin", "associate", "faux", "fruiter",
    "audition", "bloodhound", "cockpit", "tepee", "nincompoop", "tearjerker",
    "speedball", "stickler", "peewee", "schoolyard", "schoolroom",
    "candleholder", "disfavor", "arrogance", "turmoil", "overbite",
    "coatroom", "glycerol", "applause", "profit", "surprise", "reward",
    "allure", "daze", "disclaimer", "dinnertime", "nightfall", "income",
    "research", "search", "footage", "walkthrough", "workgroup", "newsgroup",
    "slippage", "craze", "piracy", "sabbath", "compound", "transfer",
    "transparency", "mortgage", "algebra", "firefight", "trajectory",
    "caffeine", "powwow", "swat", "gainer", "meander", "platelet",
    "chromosome", "brokerage", "disinfectant", "impound", "printout",
    "pulpwood", "lyric", "growl", "wink", "madhouse", "ether", "sludge",
    "critter", "sample", "value", "pursuit", "skill", "ban", "interim",
    "brilliance", "subzero", "amateur", "trouble", "poll", "regime", "vibe",
    "pressure", "homage", "rematch", "perfection", "hydration", "subsidy",
    "sulfite", "intelligence", "interview", "stereotype", "disservice",
    "immigration", "knighthood", "chick", "faction", "disposal", "fruition",
    "collagen", "quirk", "cure", "chore",
    # Human roles, professions, dark/medical/slang terms
    "bully", "slur", "miniskirt", "wacko", "patsy", "prosecutor", "bodyguard",
    "prankster", "whaler", "heatstroke", "anxiety", "egomania", "gripe", "tarot",
    "enchanter", "standoff", "gazer", "verdict", "ignorance", "bourgeoisie",
    "demise", "mange", "brawler", "bro", "whelp", "dicey", "dopey", "doer",
    "mover", "intimidator", "devastator", "codefendant", "arraignment",
    "malcontent", "takedown", "commodore", "denial", "recession", "bathhouse",
    "airstrike", "embolism", "bullfighter", "betrayer", "manhood", "toiletpaper",
    "wienie", "archduke", "scotch", "holdup", "lawsuit", "chap",
    "advisor", "adviser", "ally", "ancestor", "announcer", "applicant", "apprentice",
    "architect", "assistant", "astronaut", "attendant", "attorney", "auditor",
    "bachelor", "ballerina", "beginner", "benefactor", "billionaire", "biologist",
    "blacksmith", "bookkeeper", "boss", "bowler", "boxer", "boyfriend", "broker",
    "buddy", "bureaucrat", "bystander", "camper", "candidate", "caretaker",
    "celebrity", "chairman", "champ", "champion", "chaperone", "chauffeur",
    "chemist", "classmate", "client", "colleague", "collector", "comedian",
    "commander", "commentator", "commissioner", "commuter", "companion",
    "competitor", "composer", "conductor", "confidant", "conqueror", "consultant",
    "consumer", "contestant", "contractor", "contributor", "correspondent",
    "councilor", "counselor", "courtier", "critic", "crusader", "curator",
    "custodian", "customer", "dean", "debater", "debtor", "defender", "delegate",
    "democrat", "dependent", "descendant", "designer", "developer", "diplomat",
    "director", "disciple", "dispatcher", "distributor", "donor", "drifter",
    "drummer", "economist", "editor", "educator", "employee", "employer",
    "entertainer", "enthusiast", "entrepreneur", "evangelist", "expert",
    "explorer", "fanatic", "fancier", "fiance", "fiancee", "filmmaker",
    "financier", "firefighter", "follower", "founder", "freshman", "fugitive",
    "gambler", "genius", "geologist", "girlfriend", "goalkeeper", "goalie",
    "godfather", "godmother", "graduate", "grandchild", "granddaughter",
    "grandfather", "grandmother", "grandson", "grocer", "gymnast", "hairdresser",
    "healer", "heir", "heiress", "historian", "hitchhiker", "homeowner",
    "homemaker", "houseguest", "housekeeper", "hypnotist", "idol", "imposter",
    "individual", "informant", "inhabitant", "inheritor", "innovator",
    "instructor", "insurer", "intellectual", "intern", "interpreter",
    "interviewer", "intruder", "invader", "investor", "islander", "jeweler",
    "journalist", "jurist", "kayaker", "kidnapper", "knitter", "laborer",
    "landlord", "landlady", "landowner", "lecturer", "legislator", "lender",
    "linguist", "listener", "lobbyist", "logger", "loner", "lookout", "loyalist",
    "lumberjack", "machinist", "magistrate", "mediator", "mentor", "mercenary",
    "millionaire", "moderator", "mortician", "motorist", "mountaineer",
    "narrator", "navigator", "negotiator", "newcomer", "newscaster", "novelist",
    "observer", "official", "officiant", "olympian", "onlooker", "opponent",
    "orator", "organizer", "outsider", "overseer", "paddler", "paramedic",
    "parishioner", "passerby", "pedestrian", "pensioner", "performer",
    "pharmacist", "philosopher", "photographer", "physician", "physicist",
    "playwright", "poacher", "politician", "pollster", "practitioner",
    "predecessor", "presenter", "preserver", "principal", "privateer", "proctor",
    "producer", "professional", "programmer", "promoter", "proprietor",
    "protagonist", "protector", "protester", "provider", "psychiatrist",
    "psychologist", "publicist", "publisher", "puppeteer", "purser",
    "quarterback", "racer", "rancher", "realtor", "receiver", "receptionist",
    "recipient", "recruiter", "rector", "reformer", "registrar", "regulator",
    "relative", "representative", "republican", "researcher", "resident",
    "retailer", "retiree", "reviewer", "revolutionary", "ringleader", "roommate",
    "rower", "royalty", "savior", "scavenger", "schemer", "schoolmate",
    "seamstress", "seeker", "sentinel", "settler", "shareholder", "shearer",
    "shopkeeper", "sightseer", "simpleton", "sitter", "skateboarder",
    "snowboarder", "socialite", "sociologist", "solicitor", "songwriter",
    "sophomore", "soulmate", "spectator", "spender", "sponsor", "spouse",
    "sprinter", "squatter", "stagehand", "stager", "subscriber", "successor",
    "sufferer", "superhero", "superintendent", "superstar", "supplier",
    "supporter", "surfer", "surveyor", "suspect", "sweetheart", "sympathizer",
    "taxpayer", "teammate", "technician", "therapist", "thinker", "traitor",
    "trapper", "treasurer", "trespasser", "trickster", "troubadour", "trucker",
    "trustee", "turncoat", "underdog", "undergrad", "undertaker", "underwriter",
    "upstart", "valet", "vanguard", "vegetarian", "veterinarian", "vigilante",
    "virtuoso", "visionary", "volunteer", "voyager", "wayfarer", "wholesaler",
    "wrangler", "youngster", "zealot",
}


def is_role_noun(word: str) -> bool:
    if word in OBJECT_SUFFIX_WHITELIST:
        return False
    for suf in ROLE_SUFFIXES:
        if word.endswith(suf) and len(word) > len(suf) + 1:
            return True
    return False


def load_brysbaert(brys_path: str | Path) -> dict[str, dict]:
    brys: dict[str, dict] = {}
    with open(brys_path, "r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if row["Bigram"] == "0":
                brys[row["Word"].strip().lower()] = {
                    "conc": float(row["Conc.M"]),
                    "conc_sd": float(row["Conc.SD"]),
                    "pk": float(row["Percent_known"]),
                    "freq": int(row["SUBTLEX"]),
                    "pos": row["Dom_Pos"],
                }
    return brys


def syllable_count(word: str, cmu: dict[str, list[str]]) -> int:
    prons = cmu.get(word)
    if prons:
        return min(sum(1 for p in pr.split() if p in VOWEL_PHONES) for pr in prons)
    return max(1, len(re.findall(r"[aeiouy]+", word)))


def brevity_points(word: str, cmu: dict[str, list[str]]) -> float:
    """-11 .. +34 pts: strongly rewards short 3-6 char, 1-2 syllable everyday words."""
    n = len(word)
    if n <= 4:
        len_pts = 22.0
    elif n == 5:
        len_pts = 20.0
    elif n == 6:
        len_pts = 16.0
    elif n == 7:
        len_pts = 10.0
    elif n == 8:
        len_pts = 4.0
    elif n == 9:
        len_pts = -2.0
    else:
        len_pts = -7.0

    syl = syllable_count(word, cmu)
    if syl <= 1:
        syl_pts = 12.0
    elif syl == 2:
        syl_pts = 8.0
    elif syl == 3:
        syl_pts = 1.0
    else:
        syl_pts = -4.0

    return len_pts + syl_pts


def freq_points(freq: int) -> float:
    """0 .. 35 pts smooth log10 scale over SUBTLEX spoken word frequency."""
    return min(35.0, (math.log10(max(0, freq) + 1.0) / 4.2) * 35.0)


def known_points(pk: float) -> float:
    """0 .. 20 pts sharply rewarding >= 95% recognition."""
    if pk >= 0.99:
        return 20.0
    if pk >= 0.95:
        return 16.0 + (pk - 0.95) * 100.0
    if pk >= 0.90:
        return 10.0 + (pk - 0.90) * 120.0
    if pk >= 0.80:
        return (pk - 0.80) * 100.0
    return 0.0


def verb_brys_lookup(verb: str, brys: dict[str, dict]) -> tuple[int, float, bool]:
    """Return (effective_verb_freq, pk, is_true_verb_pos) without noun-stem inflation!"""
    ed = brys.get(verb)
    cands: list[str] = []
    if verb.endswith("ied"):
        cands.append(verb[:-3] + "y")
    elif verb.endswith("ed"):
        b = verb[:-2]
        cands.extend([b, b + "e"])
        if len(b) >= 2 and b[-1] == b[-2]:
            cands.append(b[:-1])

    verb_stems = [brys[c] for c in cands if c in brys and brys[c]["pos"] == "Verb"]
    any_stems = [brys[c] for c in cands if c in brys]

    if ed and ed["pos"] == "Verb":
        st_freq = max((d["freq"] for d in verb_stems), default=0)
        eff_freq = max(ed["freq"], int(st_freq * 0.7))
        return eff_freq, ed["pk"], True

    if verb_stems:
        best = max(verb_stems, key=lambda d: (d["pk"], d["freq"]))
        eff_freq = max(ed["freq"] if ed else 0, best["freq"])
        return eff_freq, best["pk"], True

    if ed:
        return int(ed["freq"] * 0.4), ed["pk"], False
    if any_stems:
        best = max(any_stems, key=lambda d: d["pk"])
        return 3, min(best["pk"], 0.88), False
    return 0, 0.0, False
