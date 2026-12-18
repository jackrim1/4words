"""Stage 1 Unified High-Imagery, Speech-Clean, Globally Homophone-Free 6-Slot Lexicon Builder.

Generates ALL 6 strictly pairwise-disjoint, globally US+UK-RP homophone-free wordlists
plus a compact phonetic index (`data/generated/phonemes.json`) for Stage 5 voice/speech recovery:

  1. data/generated/prep.txt       (20   spatial prepositions)
  2. data/generated/adv.txt        (180  crisp 2-3 syllable -ly manner adverbs)
  3. data/generated/adj.txt        (750  visual/sensory strictly attributive adjectives)
  4. data/generated/verb.txt       (560  concrete-NP transitive past verbs: 160 V_PHYS + 320 V_AGENT + 80 T3)
  5. data/generated/verb_intr.txt  (200  vivid drawable intransitive/state-change past verbs)
  6. data/generated/noun.txt       (8500 real Brysbaert nouns: 360 Anim + 160 Force + 400 Food + 2880 T1A + 1000 T1B + 3700 T3)

Invariants enforced by construction:
  - ZERO cross-slot word overlaps across all 6 lists
  - ZERO US ARPAbet or UK RP coda-R homophones within OR across all 6 lists!
  - ZERO safety/human-role/body-part/weapon/slur/brand/abstract-concept leaks in Tier 1A & 1B
  - Mental-imagery-first scoring: rewards high Conc.M, low Conc.SD (rater visual consensus),
    1-2 syllable speech crispness, spelling transparency, and >= 95% recognition!
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))

from build_adjs import CORE_PRIME_ADJS, SECONDARY_ADJS
from build_nouns import EXTRA_NOUN_BLOCKLIST, OBJECT_PRIORITY, OCEAN_TECH_PRIORITY
from build_verbs import EXTRA_VERB_BLOCKLIST, TRANSITIVE_ED_VERBS
from semantic_classes import (
    A_HAB_COUNT,
    A_MOOD_ONLY,
    A_R1_END,
    A_R1_MOOD_COUNT,
    A_R1_UNIV_COUNT,
    A_R2_TASTE_COUNT,
    A_R2_UNIV_COUNT,
    A_ROYAL_1_UNIV,
    A_TASTE_ONLY,
    A_TOTAL_COUNT,
    BAD_ADJS_STAGE1,
    BAD_VERBS_STAGE1,
    EXTRA_ANIMATE_NOUNS,
    FOOD_PLANT_NOUNS,
    FORCE_AND_VEHICLE_NOUNS,
    INTRANSITIVE_PAST_VERBS_POOL,
    N_ANIM_COUNT,
    N_FOOD_COUNT,
    N_FORCE_COUNT,
    N_T1_PRIME,
    N_T2_URBAN,
    N_T3_RURAL,
    N_TOTAL_COUNT,
    NON_ANIMAL_FINAL,
    PREP_COUNT,
    SPATIAL_PREPS,
    V_AGENT_COUNT,
    V_HAB_COUNT,
    V_PHYS_COUNT,
    V_PHYS_STRICT,
    V_PRIME_COUNT,
    V_TOTAL_COUNT,
    VI_COUNT,
)
from word_filters import (
    CLEAN_IRREGULAR_INTRANS_VERBS,
    CLEAN_IRREGULAR_PAST_VERBS,
    deduplicate_phonetic,
    is_safe,
    is_spelling_tricky,
    is_uk_us_divergent,
    is_valid_adj,
    is_valid_adv,
    is_valid_noun,
    is_valid_orthography,
    is_valid_prep,
    is_valid_verb,
    is_valid_verb_intr,
    load_cmudict,
)
from word_scoring import (
    BANNED_POOR_ADJS,
    BANNED_POOR_VERBS,
    HIGH_VERSATILITY_ADJS,
    HIGH_VERSATILITY_VERBS,
    VAGUE_OR_NONTHING_NOUNS,
    brevity_points,
    freq_points,
    is_role_noun,
    known_points,
    load_brysbaert,
    syllable_count,
    verb_brys_lookup,
)

BRYSBAERT = ROOT / "data/raw/brysbaert_concreteness.tsv"
CMU = ROOT / "data/raw/cmudict.dict"
ANIMALS_FILE = ROOT / "data/generated/animals.txt"
GEN_DIR = ROOT / "data/generated"

# Additional Stage 1 brand/slang/non-noun/weird noun leaks strictly banned
STAGE1_EXTRA_BAD_NOUNS = frozenset({
    "ebay", "xbox", "skype", "ipod", "rolex", "lego", "velcro", "xerox",
    "polaroid", "vaseline", "humvee", "jetski", "kwanza", "japan", "braille",
    "reword", "encase", "gamey", "duh", "poof", "aloha", "sooth", "wort",
    "trademark", "ego", "fest", "stardom", "checkup", "privacy", "agency",
    "insight", "pension", "luxury", "password", "lather", "lotion", "soil",
    "amino", "ligature", "hoody", "hoodie", "ebook", "minibar", "bookbag",
    "eyeful", "eyestrain", "wipeout", "knothole", "downside", "outbox",
    "misfire", "pushup", "backspin", "cutlery", "hairdo", "paycheck",
    "panfry", "oilpaper", "hoopskirt", "cowlick", "whirlybird", "dumbwaiter",
    "tollgate", "pollywog", "billiard", "debit", "cashbook", "sunbath",
    "redial", "busload", "shimmy", "scuff", "gaggle", "duo", "residue",
    "swatch", "cramp", "flick", "gruel", "stash", "faculty", "midfield",
    "soundtrack", "caption", "highschool", "sandblaster", "speakerphone",
    "monograph", "hardcover", "email", "voicemail", "webcast", "promo",
    "swag", "sublet", "accident", "format", "account", "texture", "crush",
    "staff", "problem", "point", "area", "country", "party", "place",
    "law", "order", "joke", "clue", "fault", "debt", "harm", "proof",
    "task", "sum", "raid", "pro", "oath", "source", "theme", "shame",
    "con", "theft", "grief", "wealth", "mercy", "limit", "jinx", "thrill",
    "brink", "safety", "glory", "pun", "topic", "mission", "redo", "intro",
    "support", "ritual", "practice", "concern", "ode", "dispute", "deceit",
    "tribute", "output", "flux", "zeal", "romance", "failure", "frenzy",
    "botany", "breakup", "incident", "guile", "dogma", "reverb", "inflow",
    "slander", "leisure", "farewell", "resale", "meantime", "pastime",
    "sextant",  # keep for Tier 3 only? Wait: tests/wordlists.test.js checks sextant in T3! Don't ban!
    "quiche", "jalapeno", "lasagna", "croissant", "baguette", "bisque",
    "bureau", "trough", "amoeba", "gnat", "sleight", "linguini", "calamari",
    "coke", "pepsi", "bingo", "parole", "coup", "melatonin", "floozy",
    "behead", "townspeople", "gypsy", "grandmamma", "ghetto", "racism",
    "poo", "yodeler", "halfback", "climber", "commando", "teamster",
    "quitter", "nonsmoker", "sender", "handler", "meddler", "pundit",
    "baptizer", "klutz", "dunce", "madame", "castaway", "sportscaster",
    "highland", "waiver", "delivery", "document", "vision", "supply",
    "season", "contest", "rally", "warmth", "bout", "self", "east",
    "west", "north", "south", "melanin", "dishwater",
    # GPT-2 audit Stage 1 brand / internet / abstract / chemical / event / role purges
    "youtube", "wikipedia", "internet", "chatroom", "software", "app",
    "spam", "showbiz", "service", "telecast", "county", "conference",
    "charity", "tourism", "seminar", "unison", "keynote", "daytime",
    "daylong", "afternoon", "midday", "springtime", "industry", "council",
    "documentary", "unbutton", "ammonia", "fluoride", "cadmium", "chloride",
    "oxide", "radium", "radon", "lithium", "acetone", "ethanol", "ethyl",
    "lactose", "glucose", "fructose", "cellulose", "childcare", "paperwork",
    "homework", "airfare", "exam", "exercise", "bail", "erosion",
    "transcript", "auction", "menswear", "merchandise", "jujitsu", "archery",
    "dentistry", "dealership", "diocese", "consulate", "incline", "clutter",
    "font", "upwind", "overflow", "facedown", "colorblind", "northbound",
    "crackerjack", "snicker", "racket", "adobe", "watchdog", "airforce",
    "airline", "equipment", "apparel", "hardware", "assembly", "article",
    "processor", "bulletin", "imprint", "moisture", "trace", "orbit",
    "inch", "ounce", "quart", "sodium", "calcium", "silicon", "silicone",
    "chromium", "silica", "iodine", "oxygen", "gluten", "alloy", "coolant",
    "adhesive", "bleach", "aerosol", "clang", "tint", "essay", "art",
    "makeup", "outlet", "skyrocket", "adapter", "opener", "toolkit",
    "elixir", "snicker", "bristle", "brim", "traffic", "prom", "wildlife",
    "cruise", "resort", "suburb", "midtown", "hometown", "mainland",
    "countryside", "roadside", "neighborhood", "university", "courthouse",
    "courtroom", "coffeehouse", "airport", "freeway", "motorcade", "asphalt",
    "dropper", "eyedropper", "sweetener", "waxwork", "comeback", "expertise",
    "reappraisal", "northeast", "northwest", "southeast", "southwest",
    # v0.3 mental-imagery & non-visual abstract/sound/medical/jargon leaks purged from all concrete tiers
    "sigh", "laughter", "fracture", "karate", "mixture", "billion", "million",
    "trillion", "thousand", "hundred", "blemish", "lumbar", "workup", "node",
    "wad", "ace", "welt", "receipt", "memo", "insignia", "bottleneck",
    "investigator", "tranquilizer", "artillery", "teleprompter", "groundwater",
    "greenback", "celluloid", "defroster", "shredder", "condenser", "transistor",
    "turbofan", "photometer", "magnetometer", "breathalyzer", "resettlement",
    "insinuation", "chronology", "elitism", "efficiency", "jealousy", "bibliography",
    "surgery", "cockroach", "commode", "dumpster", "junkyard", "webpage", "lottery",
    "contract", "invoice", "methane", "sharpie", "bailiff", "cursor", "template",
    "newscast", "landline", "warplane", "blockade", "wreckage", "werewolf",
    "outhouse", "gizzard", "gristle", "bathroom", "washroom", "drumbeat", "channel",
    # v0.3.3 surgical yields: yield 3 low-value nouns so iconic 10yo adjectives enter adj.txt homophone-free:
    # `suite` -> `sweet`, `strait` -> `straight`, `ion` -> `iron`
    "suite", "strait", "ion",
}) - {"sextant"}

# v0.3 hard safety & gross/violent/obscure verb bans across ALL tiers
V03_BANNED_VERBS = frozenset({
    "bombed", "peed", "maimed", "stoned", "boned", "pooped", "cocked", "cussed",
    "soiled", "skinned", "clubbed", "slugged", "whipped", "blinded", "stalked",
    "stripped", "mounted", "balled", "pricked", "jawed", "pierced", "jabbed",
    "ditched", "sacked", "cramped", "spiked", "keyed", "barred", "tweaked",
    "shaved", "smoked", "tooted",
    # v0.3.2 verb audit bans (innuendo, slang, medical/violent, non-storybook)
    "fingered", "squirted", "blacked", "tinkled", "sprained", "bloodied",
    "severed", "clobbered", "brained", "mummified", "smothered", "infested",
    "deformed", "busted", "congested", "unclogged", "jacked", "inhaled",
    "greased", "bandaged", "downed", "nicked", "nabbed", "clocked", "zapped",
    "clenched", "flexed", "seized", "shattered", "wagged", "collapsed",
    "streaked", "bended", "catched", "cutted", "cuted", "pated",
    # Yield Tier-2/3 verb `towed` so iconic 10yo animal `toad` enters N_ANIM cleanly,
    # and yield `sawed` so vivid storybook `soared` enters VI_PRIME (UK-RP homophone)!
    "towed", "sawed", "waived",
    # Participial -ed adjectives banned across ALL tiers (even T4 ocean fallback!)
    "striped", "speckled", "curved", "arched", "angled", "padded", "scented",
    "perfumed", "terraced", "tiered",
})

# v0.3 Storybook Prime demotions (kept in T2/T3/T4 for capacity, demoted out of Tier 1 Prime!)
PRIME_DEMOTE_NOUNS = frozenset({
    "beam", "fluid", "striker", "bran", "supermarket", "chinchilla", "anaconda",
    "platypus", "axolotl", "throttle", "kibble", "gauntlet", "eyepiece", "socket",
    "pawn", "nylon", "mantle", "outfit", "poster", "spindle", "towboat", "bobsled",
    "clothespin", "archipelago", "cooker", "vacuum", "blender", "toaster", "printer",
    "reactor", "piston", "valve", "dynamo", "generator", "flywheel", "bellows",
    # v0.3.1 spot-audit demotions (events, roles, obscure critters, dull/clinical items)
    "birth", "concert", "teller", "loot", "fixture", "girdle", "pimento", "stencil",
    "snapshot", "flytrap", "turbine", "headlight", "backseat", "corridor", "barrier",
    "sturgeon", "crawfish", "crayfish", "anchovy", "sardine", "mackerel", "herring",
    "halibut", "haddock", "flounder", "mullet", "minnow", "guppy", "catfish",
    "piranha", "barnacle", "krill", "mussel", "scallop", "locust", "hornet", "wasp",
    "spider", "scorpion", "snorer", "washcloth", "backroom", "hairspray", "treadmill",
    "mousetrap", "clipboard", "blowtorch", "eggplant", "turnip", "radish", "parsnip",
    "rutabaga", "jicama", "cassava", "taro", "okra", "kale", "chard", "endive",
    "arugula", "shallot", "leek", "chive", "fennel", "caper", "gherkin", "canola",
    "millet", "spelt", "quinoa", "tripe", "brisket", "salami", "pastrami", "kipper",
    "caviar", "kefir", "muesli", "grits", "polenta", "couscous", "chutney", "pesto",
    "fondue", "goulash", "gumbo", "chowder", "tamale", "enchilada", "calzone",
    "ravioli", "risotto", "paella", "pilaf", "tempura", "teriyaki", "kimchi",
    "brioche", "strudel", "baklava", "halva", "nougat", "praline", "marzipan",
    "dorm", "laser", "repairer", "lozenge", "borax", "talc", "lacquer", "seltzer",
    "chevron", "squeegee", "placard", "spackle", "earplug", "mothball", "deadbolt",
    "pantsuit", "jumpsuit", "bankbook", "checkbook", "workbook", "playbook", "logbook",
    "handset", "clicker", "desktop", "airstrip", "airbase", "airfield", "turnpike",
    "blacktop", "pavement", "stairwell", "playroom", "ballroom", "newsroom", "drugstore",
    "eatery", "nightclub", "armory", "barrack", "shipyard", "barnyard", "pueblo",
    "commode", "dustbin", "scrubber", "hauler", "sweeper", "paver", "groomer",
    "brigade", "quintet", "ballgame", "croquet", "lacrosse", "pinball", "swimwear",
    "eyewear", "woodwork", "postage", "postmark", "shipment", "telegram", "pamphlet",
    "specimen", "backdrop", "hemline", "ponytail", "kerchief", "stinger", "footstep",
    "sunspot", "crevice", "sinkhole", "molehill", "bullion", "cacti", "foliage",
    "pigment", "textile", "corduroy", "cassette", "joystick", "recorder", "intercom",
    "bullhorn", "cowbell", "goalpost", "plywood", "vitamin", "router", "cleanser",
    "graffiti", "cookout", "crabmeat", "cornmeal", "breadbox", "matchbox", "fishbowl",
    "birdcage", "doghouse", "catwalk", "footpath", "walkway", "pathway", "poolside",
    "hayloft", "longhorn", "humpback", "cylinder", "triangle", "pedestal", "abacus",
})
PRIME_DEMOTE_VERBS = frozenset({
    "banded", "jointed", "propped", "revealed", "detected", "anchored", "braced",
    "clamped", "taped", "linked", "tested", "solved", "faced", "counted", "warned",
    "hailed", "rounded", "crumpled", "mashed", "blocked", "bumped", "tipped",
    "zipped", "marked", "laced", "glued", "dimmed", "etched", "pinned", "shoved",
    # v0.3.1 spot-audit demotions (awkward/technical/weak-imagery transitive verbs)
    "poised", "blurred", "streaked", "tagged", "raked", "snagged", "tangled",
    "muffled", "angled", "ringed", "flanked", "veiled", "warped", "hemmed",
    "hinged", "rimmed", "dented", "straddled", "wedged", "buckled", "poked",
    "yanked", "dragged", "dunked", "honed", "cranked", "fused", "reaped",
    "bagged", "printed", "added", "minded", "scored", "checked", "copied",
    "aged", "jotted", "paired", "clipped", "fastened", "softened", "hardened",
    "powered", "contained", "flattened", "widened", "narrowed", "loosened",
    "tightened", "shortened", "lengthened", "aligned", "centered", "grouped",
    "matched", "merged", "welded", "bolted", "soldered", "riveted", "caulked",
    "grouted", "plastered", "mortared", "shingled", "slated", "planked", "decked",
    "floored", "paved", "fenced", "walled", "hedged", "gated", "tunneled",
    "trenched", "dredged", "excavated", "quarried", "mined", "panned", "winnowed",
    "threshed", "baled", "racked", "shelved", "crated", "boxed", "sacked",
    "barreled", "casked", "kegged", "jarred", "corked", "stoppered", "capped",
    "lidded", "swaddled", "lashed", "belted", "cinched", "girded", "harnessed",
    "yoked", "hitched", "bridled", "saddled", "reined", "haltered", "leashed",
    "tethered", "penned", "corralled", "stabled", "kenneled", "fished", "reeled",
    "snapped", "stowed", "untied", "swiped", "rubbed", "drained", "bowed",
    "bought", "sold", "sent", "met", "won", "changed", "formed", "stopped",
})
PRIME_DEMOTE_ADJS = frozenset({
    "steely", "bubbly", "squat", "buoyant", "knotty", "rural", "retro", "handheld",
    "tubular", "clunky", "craggy", "droopy", "flaky", "gritty", "lumpy", "murky",
    "papery", "porous", "puny", "rubbery", "scaly", "soapy", "sooty", "soupy",
    "spongy", "stubby", "stumpy", "tinny", "tubby", "tufty", "waxy", "weedy",
    "wiry", "wrinkly", "chummy", "gruff", "nosy", "pesky", "scrappy", "sneaky",
    # v0.3.1 spot-audit demotions (awkward/jarring/over-specific adjectives)
    "spiny", "spiky", "sporty", "molten", "choppy", "patchy", "inky", "dressy",
    "urban", "liquid", "ashy", "ashen", "stark", "sedate", "swampy", "marshy",
    "nippy", "raspy", "oblong", "frothy", "cushy", "jazzy", "idle", "indoor",
    "outdoor", "concrete", "mineral", "handmade", "homemade", "western", "eastern",
    "southern", "northern", "modern", "chunky", "snappy", "bent", "shaggy",
    "comfy", "bulky", "bumpy", "boxy", "bendy", "blunt", "brittle", "coarse",
    "creaky", "crinkly", "crooked", "crumbly", "crusty", "dense", "dizzy",
    "drafty", "drippy", "dull", "filmy", "fizzy", "fragile", "giddy", "grainy",
    "hefty", "humid", "jagged", "jaunty", "lanky", "leaky", "limber", "matte",
    "opaque", "peppy", "perky", "plucky", "pointy", "prickly", "rigid", "roomy",
    "ruddy", "rusty", "salty", "sepia", "sheer", "slick", "slender", "smoky",
    "soggy", "sparse", "stiff", "stocky", "stoic", "stout", "stray", "stretchy",
    "stubborn", "sunken", "supple", "tacky", "tame", "tangy", "tartan", "teeny",
    "teensy", "thorny", "tight", "tough", "tropic", "tropical", "umber", "upbeat",
    "upright", "wary", "watery", "zippy", "zigzag", "full", "empty", "firm",
})

# Extra vivid visual/sensory adjectives to ensure clean 750 after purging non-visuals
EXTRA_VISUAL_ADJS = [
    "amber", "aqua", "arctic", "ashy", "auburn", "autumn", "azure", "balmy",
    "beaded", "beige", "bendy", "big", "black", "blue", "blunt", "bold",
    "bouncy", "boxy", "brassy", "brave", "breezy", "bright", "brisk",
    "brittle", "broad", "bronze", "brown", "bubbly", "bulky", "bumpy",
    "buoyant", "bushy", "buttery", "calico", "calm", "chalky", "cheery",
    "cheesy", "chewy", "chilly", "chunky", "citrus", "clean", "clear",
    "clever", "cloudy", "clunky", "coarse", "coastal", "cobalt", "cold",
    "colorful", "comfy", "compact", "concrete", "cool", "copper", "coral",
    "cotton", "cozy", "craggy", "creaky", "creamy", "crimson", "crinkly",
    "crisp", "crispy", "crooked", "crumbly", "crunchy", "crusty", "crystal",
    "cuddly", "curious", "curly", "curved", "cushy", "cute", "dainty",
    "damp", "dapper", "dark", "deep", "delicate", "denim", "dense", "dewy",
    "dim", "dizzy", "drafty", "dreamy", "dressy", "drippy", "droopy",
    "drowsy", "dry", "dull", "dusky", "dusty", "earthy", "ebony", "elegant",
    "emerald", "empty", "enormous", "fancy", "fast", "feisty", "fertile",
    "festive", "fiery", "filmy", "firm", "fizzy", "flaky", "flat", "floral",
    "fluffy", "fluid", "foamy", "foggy", "fond", "fragile", "fresh",
    "friendly", "frigid", "frilly", "frizzy", "frosty", "frothy", "fruity",
    "full", "funny", "fuzzy", "gallant", "gentle", "giant", "giddy",
    "gigantic", "glacial", "glassy", "gleeful", "glossy", "golden",
    "graceful", "grainy", "grand", "grassy", "green", "gritty", "gruff",
    "gusty", "handsome", "happy", "hazel", "hazy", "healthy", "hearty",
    "heavy", "hefty", "herbal", "heroic", "hidden", "high", "hilly",
    "hollow", "homey", "honest", "hopeful", "huge", "humble", "humid",
    "hungry", "husky", "icy", "idyllic", "immense", "indigo", "indoor",
    "inky", "ivory", "jade", "jagged", "jaunty", "jazzy", "jolly", "jovial",
    "joyful", "jumbo", "keen", "khaki", "kind", "kindly", "knotty", "lacy",
    "lanky", "large", "lavish", "lazy", "leafy", "leaky", "lean", "lemony",
    "light", "lilac", "limber", "linen", "little", "lively", "lofty",
    "long", "loud", "lovely", "low", "loyal", "lucky", "lumpy", "lunar",
    "lush", "magenta", "magic", "magical", "marble", "marine", "maroon",
    "marshy", "massive", "matte", "mauve", "meek", "mellow", "merry",
    "metallic", "mighty", "mild", "milky", "mini", "minty", "misty",
    "modern", "modest", "molten", "moonlit", "mossy", "muddy", "murky",
    "musical", "mystic", "narrow", "natural", "navy", "neat", "neon",
    "nimble", "nippy", "noble", "noisy", "nordic", "northern", "nosy",
    "nutty", "oaken", "oblong", "ochre", "old", "opaque", "open", "orange",
    "organic", "ornate", "outdoor", "oval", "pale", "papery", "pastel",
    "patchy", "patient", "peaceful", "peachy", "pearly", "peppy", "perky",
    "pesky", "pewter", "pink", "placid", "plaid", "playful", "pleasant",
    "plucky", "plush", "pointy", "polar", "polite", "porous", "prickly",
    "pristine", "proud", "puffy", "puny", "pure", "purple", "quaint",
    "quartz", "quick", "quiet", "radiant", "rainy", "rapid", "red", "regal",
    "retro", "rich", "rigid", "ripe", "robust", "rocky", "roomy", "rosy",
    "rough", "round", "royal", "rubbery", "ruby", "ruddy", "rural",
    "russet", "rustic", "rusty", "salty", "sandy", "satin", "savory",
    "scaly", "scarlet", "scenic", "scrappy", "secret", "sedate", "sepia",
    "serene", "shady", "shadowy", "shaggy", "shallow", "sharp", "sheer",
    "shiny", "short", "shy", "silent", "silken", "silky", "silly", "silver",
    "silvery", "sleek", "sleepy", "slender", "slick", "slim", "slow",
    "small", "smart", "smoky", "smooth", "snappy", "sneaky", "snowy",
    "snug", "soapy", "soft", "solar", "solemn", "solid", "sooty", "soupy",
    "southern", "sparkly", "speedy", "spicy", "spiky", "spiny", "spiral",
    "splendid", "spongy", "sporty", "spotless", "springy", "spry", "spunky",
    "square", "squat", "stable", "starlit", "starry", "stately", "steady",
    "steely", "steep", "stellar", "stocky", "stoic", "stony", "stormy",
    "stout", "stray", "stretchy", "strong", "stubborn", "stubby", "stumpy",
    "sturdy", "suede", "sugary", "sunken", "sunlit", "sunny", "supple",
    "swampy", "swift", "sylvan", "syrupy", "tall", "tame", "tan", "tangy",
    "tartan", "tasty", "tawny", "teal", "teeny", "teensy", "tender",
    "thick", "thin", "thirsty", "thorny", "tidy", "tinny", "tiny", "toasty",
    "topaz", "tough", "tranquil", "trim", "tropic", "tropical", "trusty",
    "tubby", "tufty", "tuneful", "turquoise", "umber", "upbeat", "upright",
    "urban", "valiant", "vast", "velvet", "velvety", "verdant", "vibrant",
    "vintage", "violet", "vivid", "warm", "wary", "watery", "wavy", "waxy",
    "weedy", "western", "whimsical", "white", "wide", "wild", "windy",
    "wintry", "wiry", "wise", "wispy", "witty", "wooden", "woodland",
    "woodsy", "woolly", "woven", "wrinkly", "yellow", "yummy", "zesty",
    "zigzag", "zippy",
    # Extra 100% curated visual/shape/nature/sensory adjectives (NO raw Brysbaert sweep!)
    "angular", "aquatic", "cerulean", "circular", "conical", "coppery",
    "downy", "flaxen", "flowery", "fragrant", "glittery", "harmonic",
    "leathery", "luminous", "majestic", "maritime", "melodic", "oceanic",
    "pastoral", "pebbly", "powdery", "resilient", "rhythmic", "satiny",
    "sonorous", "spacious", "squiggly", "tuneful", "twinkly", "volcanic",
    "windswept", "piney", "reddish", "bluish", "greenish", "brownish",
    "splashy", "elastic", "pliant", "silvery", "metallic", "ceramic",
    "organic", "feathery", "rubbery", "papery", "wobbly", "streaky",
    "twisty", "squishy", "drippy", "choppy", "raspy", "musky", "stringy",
    "blurry", "shaky", "jerky", "inland", "ashen", "showy", "glam",
    "handheld", "portable", "foldable", "miniature", "colossal", "towering",
    "meandering", "idyllic", "whimsical", "buoyant", "supple", "pliable",
    "porous", "timeless", "radiant", "luminous", "dazzling", "restful",
    "peaceful", "serene", "tranquil", "placid", "cheerful", "joyful",
    "wonderful", "fantastic", "beautiful", "brilliant", "pleasant",
    "terrific", "awesome", "superb", "homemade", "handmade", "artistic",
    "historic", "regional", "ambient", "durable", "tubular", "medieval",
    "artisan", "vertical", "climatic", "washable", "readable", "galactic",
]

# Strictly exclude bad adverbs (discourse fillers, negative/taboo, awkward -ily)
BAD_ADVERBS_STAGE1 = frozenset({
    "really", "only", "actually", "probably", "definitely", "especially",
    "obviously", "apparently", "personally", "basically", "generally",
    "literally", "seriously", "certainly", "possibly", "normally", "usually",
    "hardly", "nearly", "barely", "mostly", "lately", "recently", "finally",
    "totally", "absolutely", "entirely", "purely", "merely", "simply",
    "mainly", "firstly", "lastly", "sexually", "unseemly", "terribly",
    "badly", "sadly", "madly", "rudely", "vilely", "nastily", "falsely",
    "severely", "unfairly", "cheaply", "homely", "comely", "dandily",
    "sandily", "wordily", "shriekily", "freakily", "cockily", "rowdily",
    "shiftily", "moodily", "early", "daily", "nightly", "weekly", "monthly",
    "yearly", "hourly", "lovely", "lonely", "friendly", "kindly", "lively",
    "orderly", "stately", "timely", "earthly", "worldly", "costly", "deadly",
    "ugly", "silly", "jolly", "chilly", "hilly", "curly", "burly", "surly",
    "holy", "oily", "scaly", "woolly", "manly", "ghostly", "beastly",
    "elderly", "scholarly", "masterly", "likely", "unlikely", "singly",
    "doubly", "triply", "wholly", "solely", "duly", "truly", "fully",
    "justly", "rightly", "slightly", "directly", "exactly", "closely",
    "strictly", "straightly", "strongly", "manfully", "rightfully",
    "crumpledly", "hushedly", "dimply", "limply", "plumply", "palely",
    "agilely", "fragilely", "jollily", "sillily", "frillily", "chillily",
    "speedily", "greedily", "noisily", "choppily", "frostily", "mistily",
    "dustily", "rustily", "gustily", "snappily", "zippily", "peppily",
    "perkily", "quirkily", "pluckily", "airily", "breezily", "cheerily",
    "daintily", "tidily", "cozily", "snugly", "warily", "lazily", "busily",
    "sleepily", "dreamily", "happily", "merrily", "easily", "steadily",
    "readily", "heavily", "luckily", "sturdily", "handily", "thriftily",
    "heartily", "sportily", "jauntily", "craftily", "hastily",
    # Epistemic / discourse / non-manner fillers excluded for crisp SVO-Adv imagery
    "surely", "rarely", "oddly", "frankly", "fairly", "shortly", "vastly",
    "aptly", "amply", "jointly", "equally", "notably", "suitably",
    "favorably", "strangely", "sensibly", "subtly",
})
# Keep the ultra-familiar, clean, natural 2-3 syllable -ily adverbs everyone spells effortlessly!
KEEP_EASY_ILY_ADVERBS = frozenset({
    "happily", "merrily", "easily", "steadily", "readily", "heavily",
    "lazily", "busily", "sleepily", "dreamily", "tidily",
    "cozily", "snugly", "warily", "sturdily", "handily", "heartily",
    "daintily", "cheerily", "breezily", "airily", "jauntily", "hastily",
    "craftily", "noisily", "speedily",
})
BAD_ADVERBS_FINAL = BAD_ADVERBS_STAGE1 - KEEP_EASY_ILY_ADVERBS


def speech_imagery_bonus(word: str, d: dict | None, cmu: dict[str, list[str]]) -> float:
    """Reward crisp 1-2 syllable speech clarity, spelling transparency & low Conc.SD consensus."""
    pts = 0.0
    syl = syllable_count(word, cmu)
    if syl <= 1:
        pts += 10.0
    elif syl == 2:
        pts += 7.0
    elif syl == 3:
        pts -= 4.0
    else:
        pts -= 16.0

    if word not in cmu:
        pts -= 18.0
    if is_spelling_tricky(word):
        pts -= 22.0
    if len(word) >= 9:
        pts -= 16.0
    elif len(word) <= 6:
        pts += 5.0
    if d is not None:
        conc_sd = d.get("conc_sd", 1.0)
        # Low Conc.SD (0.2..0.6) = crisp shared mental picture across human raters!
        pts += max(-8.0, min(10.0, (1.0 - conc_sd) * 14.0))
    return pts


def main() -> None:
    cmu = load_cmudict(CMU)
    brys = load_brysbaert(BRYSBAERT)
    animals_raw = set(ANIMALS_FILE.read_text(encoding="utf-8").splitlines())

    # Global cross-slot phonetic & orthographic reservation tables!
    used_words: set[str] = set()
    used_prons: dict[str, str] = {}

    # ------------------------------------------------------------------
    # 1. PREPOSITIONS (prep.txt, 26) — ZERO adverbs in v0.3!
    # ------------------------------------------------------------------
    prep_cands = [w for w in SPATIAL_PREPS if is_valid_prep(w)]
    preps, prep_drop = deduplicate_phonetic(prep_cands, cmu, used_prons)
    assert len(preps) == PREP_COUNT, f"Expected {PREP_COUNT} preps, got {len(preps)}"
    used_words.update(preps)
    advs: list[str] = []  # v0.3 eliminates adverbs globally!

    # Rebuild exact reserved pron map from committed slots (preps)
    used_prons.clear()
    deduplicate_phonetic(preps, cmu, used_prons)

    # ------------------------------------------------------------------
    # 3. VISUAL / SENSORY ATTRIBUTIVE ADJECTIVES (adj.txt, 600)
    #    Driven directly by 6-dataset + Lancaster + 4-axis GPT-2 `data/generated/adjs_scored.tsv`!
    #    Blocks: 205 R1_UNIV (175 Prime) + 65 R1_MOOD (55 Prime) + 175 R2_UNIV (145 Prime)
    #            + 35 R2_TASTE (30 Prime) = 480 Habited Core (405 Prime!) + 120 T4 tail = 600!
    # ------------------------------------------------------------------
    adjs_tsv = GEN_DIR / "adjs_scored.tsv"
    assert adjs_tsv.exists(), "Run pipeline/build_adjs_lexicon.py first to generate adjs_scored.tsv"
    scored_r1_univ: list[str] = []
    scored_r1_mood: list[str] = []
    scored_r2_univ: list[str] = []
    scored_r2_taste: list[str] = []
    with adjs_tsv.open(encoding="utf-8") as af:
        ahdr = af.readline().rstrip("\n").split("\t")
        for line in af:
            cols = line.rstrip("\n").split("\t")
            row = dict(zip(ahdr, cols))
            w = row["word"]
            ac = row["adj_class"]
            if w in used_words or not is_valid_adj(w):
                continue
            if ac == "R1_UNIV":
                scored_r1_univ.append(w)
            elif ac == "R1_MOOD":
                scored_r1_mood.append(w)
            elif ac == "R2_UNIV":
                scored_r2_univ.append(w)
            elif ac == "R2_TASTE":
                scored_r2_taste.append(w)

    # Deduplicate all 4 scored blocks cleanly against preps (preserving exact merit order inside each!)
    temp_prons = dict(used_prons)
    r1u_kept, _ = deduplicate_phonetic(scored_r1_univ, cmu, temp_prons)
    r1m_kept, _ = deduplicate_phonetic(scored_r1_mood, cmu, temp_prons)
    r2u_kept, _ = deduplicate_phonetic(scored_r2_univ, cmu, temp_prons)
    r2t_kept, _ = deduplicate_phonetic(scored_r2_taste, cmu, temp_prons)

    assert len(r1u_kept) >= A_R1_UNIV_COUNT, f"R1 Univ: {len(r1u_kept)} < {A_R1_UNIV_COUNT}"
    assert len(r1m_kept) >= A_R1_MOOD_COUNT, f"R1 Mood: {len(r1m_kept)} < {A_R1_MOOD_COUNT}"
    assert len(r2u_kept) >= A_R2_UNIV_COUNT, f"R2 Univ: {len(r2u_kept)} < {A_R2_UNIV_COUNT}"
    assert len(r2t_kept) >= A_R2_TASTE_COUNT, f"R2 Taste: {len(r2t_kept)} < {A_R2_TASTE_COUNT}"

    a_r1_univ = r1u_kept[:A_R1_UNIV_COUNT]
    a_r1_mood = r1m_kept[:A_R1_MOOD_COUNT]
    a_r2_univ = r2u_kept[:A_R2_UNIV_COUNT]
    a_r2_taste = r2t_kept[:A_R2_TASTE_COUNT]

    t4_adj_pool = (
        r1u_kept[A_R1_UNIV_COUNT:]
        + r2u_kept[A_R2_UNIV_COUNT:]
        + r1m_kept[A_R1_MOOD_COUNT:]
        + r2t_kept[A_R2_TASTE_COUNT:]
    )
    need_a_t4 = A_TOTAL_COUNT - A_HAB_COUNT
    assert len(t4_adj_pool) >= need_a_t4, f"A T4 pool: {len(t4_adj_pool)} < {need_a_t4}"
    a_t3 = t4_adj_pool[:need_a_t4]

    adjs = a_r1_univ + a_r1_mood + a_r2_univ + a_r2_taste + a_t3
    used_words.update(adjs)
    used_prons.clear()
    deduplicate_phonetic(preps + advs + adjs, cmu, used_prons)

    # ------------------------------------------------------------------
    # 4. TRANSITIVE PAST VERBS (verb.txt, 600: 80 V_PHYS + 360 V_AGENT + 160 T4)
    #    Driven directly by 6-dataset + 4-axis GPT-2 `data/generated/verbs_scored.tsv`!
    # ------------------------------------------------------------------
    verbs_tsv = GEN_DIR / "verbs_scored.tsv"
    assert verbs_tsv.exists(), "Run pipeline/build_verbs_lexicon.py first to generate verbs_scored.tsv"
    scored_v_phys: list[str] = []
    scored_v_agent: list[str] = []
    scored_v_intr: list[str] = []
    with verbs_tsv.open(encoding="utf-8") as vf:
        vhdr = vf.readline().rstrip("\n").split("\t")
        for line in vf:
            cols = line.rstrip("\n").split("\t")
            row = dict(zip(vhdr, cols))
            w = row["word"]
            sc_cls = row["slot_class"]
            if w in used_words or w in V03_BANNED_VERBS:
                continue
            if sc_cls == "V_PHYS" and is_valid_verb(w):
                scored_v_phys.append(w)
            elif sc_cls == "V_AGENT" and is_valid_verb(w):
                scored_v_agent.append(w)
            elif sc_cls == "V_INTR" and is_valid_verb_intr(w):
                scored_v_intr.append(w)

    # Reserve phonetic keys of our 345 verified 10yo animals BEFORE selecting verbs,
    # so NO new verb can ever steal a phonetic key from a 10-year-old animal!
    animals_tsv = GEN_DIR / "animals_scored.tsv"
    assert animals_tsv.exists(), "Run pipeline/build_animals_lexicon.py first to generate animals_scored.tsv"
    verified_animals_ordered: list[str] = []
    verified_animals_meta: dict[str, dict] = {}
    with animals_tsv.open(encoding="utf-8") as af:
        hdr = af.readline().rstrip("\n").split("\t")
        for line in af:
            cols = line.rstrip("\n").split("\t")
            row = dict(zip(hdr, cols))
            w = row["word"]
            if w in used_words or not is_valid_noun(w):
                continue
            verified_animals_ordered.append(w)
            verified_animals_meta[w] = row

    anim_reserve_prons = dict(used_prons)
    anim_kept_pre, _ = deduplicate_phonetic(verified_animals_ordered, cmu, anim_reserve_prons)
    assert len(anim_kept_pre) >= N_ANIM_COUNT, f"Only {len(anim_kept_pre)} clean 10yo animals; need {N_ANIM_COUNT}"
    n_anim_locked = anim_kept_pre[:N_ANIM_COUNT]
    locked_animal_words = set(n_anim_locked)
    # Build verb reservation map containing preps + adjs + ALL 345 locked animals!
    verb_reserve_prons: dict[str, str] = {}
    deduplicate_phonetic(preps + advs + adjs + n_anim_locked, cmu, verb_reserve_prons)

    # Deduplicate V_PHYS first (all 80 are 10yo-verified inanimate-capable physical verbs),
    # then V_AGENT (all 360 Habited Core + overflow into T4), then clean Brysbaert fallback for remaining T4 ocean tail!
    v_phys_kept, _ = deduplicate_phonetic(
        [w for w in scored_v_phys if w not in locked_animal_words], cmu, verb_reserve_prons
    )
    assert len(v_phys_kept) >= V_PHYS_COUNT, f"Expected >= {V_PHYS_COUNT} V_PHYS, got {len(v_phys_kept)}"
    v_phys = v_phys_kept[:V_PHYS_COUNT]
    v_phys_overflow = v_phys_kept[V_PHYS_COUNT:]

    v_agent_kept, _ = deduplicate_phonetic(
        [w for w in (scored_v_agent + v_phys_overflow) if w not in locked_animal_words],
        cmu,
        verb_reserve_prons,
    )
    assert len(v_agent_kept) >= V_AGENT_COUNT, f"Expected >= {V_AGENT_COUNT} V_AGENT, got {len(v_agent_kept)}"
    v_agent = v_agent_kept[:V_AGENT_COUNT]
    v_t3_scored = v_agent_kept[V_AGENT_COUNT:]

    # ------------------------------------------------------------------
    # 5. INTRANSITIVE PAST VERBS (verb_intr.txt, 180)
    #    Selected BEFORE Tier 4 ocean-tail verb fallback so Tier 1 Prime intransitives
    #    (like `waved`!) NEVER lose a phonetic key to a Tier-4 fallback verb (`waived`)!
    # ------------------------------------------------------------------
    core_v_words = used_words | locked_animal_words | set(v_phys) | set(v_agent)
    vi_reserve_prons: dict[str, str] = {}
    deduplicate_phonetic(preps + advs + adjs + v_phys + v_agent + n_anim_locked, cmu, vi_reserve_prons)
    vi_kept, vi_drop = deduplicate_phonetic(
        [w for w in scored_v_intr if w not in core_v_words],
        cmu,
        vi_reserve_prons,
    )
    assert len(vi_kept) >= VI_COUNT, f"Only {len(vi_kept)} clean intransitive verbs; need {VI_COUNT}"
    verbs_intr = vi_kept[:VI_COUNT]

    # Top up Tier 4 Wilderness/Ocean tail [440..600) cleanly AFTER locking ALL Habited verbs + VI + Animals!
    t3_reserve_prons: dict[str, str] = {}
    deduplicate_phonetic(preps + advs + adjs + v_phys + v_agent + verbs_intr + n_anim_locked, cmu, t3_reserve_prons)
    used_before_t3 = core_v_words | set(verbs_intr)
    v_t3_scored_clean, _ = deduplicate_phonetic(
        [w for w in v_t3_scored if w not in used_before_t3], cmu, t3_reserve_prons
    )
    need_t3 = V_TOTAL_COUNT - V_HAB_COUNT
    if len(v_t3_scored_clean) < need_t3:
        banned_v = EXTRA_VERB_BLOCKLIST | BANNED_POOR_VERBS | BAD_VERBS_STAGE1 | V03_BANNED_VERBS
        used_v_and_intr = used_before_t3 | set(v_t3_scored_clean)
        fb_pool: set[str] = set()
        for w in list(TRANSITIVE_ED_VERBS) + list(HIGH_VERSATILITY_VERBS) + list(CLEAN_IRREGULAR_PAST_VERBS):
            if w not in used_v_and_intr and w not in banned_v and is_valid_verb(w):
                fb_pool.add(w)
        for w, d in brys.items():
            if (
                w not in used_v_and_intr
                and w not in banned_v
                and w.endswith("ed")
                and d["pos"] == "Verb"
                and d["pk"] >= 0.90
                and d["conc"] >= 2.7
                and is_valid_verb(w)
                and not is_spelling_tricky(w)
            ):
                fb_pool.add(w)
        fb_scored = []
        for w in fb_pool:
            eff_freq, pk, is_true_v = verb_brys_lookup(w, brys)
            if pk < 0.88:
                continue
            d = brys.get(w)
            sc = freq_points(eff_freq) * 0.9 + known_points(pk) * 0.9 + brevity_points(w, cmu) + speech_imagery_bonus(w, d, cmu) + (8.0 if is_true_v else -8.0)
            fb_scored.append((sc, w))
        fb_scored.sort(key=lambda x: (-x[0], x[1]))
        fb_kept, _ = deduplicate_phonetic([w for _, w in fb_scored], cmu, t3_reserve_prons)
        v_t3 = (v_t3_scored_clean + fb_kept)[:need_t3]
    else:
        v_t3 = v_t3_scored_clean[:need_t3]

    assert len(v_phys) == V_PHYS_COUNT, f"Expected {V_PHYS_COUNT} V_PHYS, got {len(v_phys)}"
    assert len(v_agent) == V_AGENT_COUNT, f"Expected {V_AGENT_COUNT} V_AGENT, got {len(v_agent)}"
    assert len(v_t3) == need_t3, f"Expected {need_t3} V_T3, got {len(v_t3)}"

    verbs = v_phys + v_agent + v_t3
    used_words.update(verbs)
    used_words.update(verbs_intr)
    used_prons.clear()
    deduplicate_phonetic(preps + advs + adjs + verbs + verbs_intr, cmu, used_prons)

    # ------------------------------------------------------------------
    # 6. CONCRETE NOUNS (noun.txt, 8,600)
    #    - [0..345)   N_ANIM  driven by 4-dataset `animals_scored.tsv` (bit-for-bit locked!)
    #    - [345..480) N_FORCE (135), [480..825) N_FOOD (345), [825..2300) N_OBJ_T1 (1,475),
    #      plus top N_OBJ_T2 driven by 6-dataset + WordNet Supersense + 4-axis GPT-2 `nouns_scored.tsv`!
    #    - Remaining T2/T3/T4 tail filled cleanly from Brysbaert (minus hard bans & animals)!
    # ------------------------------------------------------------------
    temp_prons = dict(used_prons)
    anim_kept, anim_drop = deduplicate_phonetic(verified_animals_ordered, cmu, temp_prons)
    assert len(anim_kept) >= N_ANIM_COUNT, f"Only {len(anim_kept)} phonetically clean 10yo animals; need {N_ANIM_COUNT}"
    n_anim = anim_kept[:N_ANIM_COUNT]
    assert n_anim == n_anim_locked, "Locked 345 animals must remain 100% invariant!"
    all_verified_anim_set = set(verified_animals_ordered)
    # Lock phonetic keys of ALL 345 chosen animals so zero non-animal nouns collide with them!
    used_prons.clear()
    deduplicate_phonetic(preps + advs + adjs + verbs + verbs_intr + n_anim, cmu, used_prons)
    used_words.update(n_anim)

    nouns_tsv = GEN_DIR / "nouns_scored.tsv"
    assert nouns_tsv.exists(), "Run pipeline/build_nouns_lexicon.py first to generate nouns_scored.tsv"
    import csv as _csv
    scored_noun_rows: list[dict] = []
    with nouns_tsv.open(encoding="utf-8") as nf:
        for row in _csv.DictReader(nf, delimiter="\t"):
            w = row["word"]
            if w in used_words or w in all_verified_anim_set or not is_valid_noun(w):
                continue
            scored_noun_rows.append(row)

    # Deduplicate phonetically across N_FORCE + N_FOOD + N_OBJ in GLOBAL MERIT SCORE ORDER
    # so the highest-merit word ALWAYS wins homophone ties (e.g. `beach` > `beech`, `flower` > `flour`!)
    rows_by_global_score = sorted(scored_noun_rows, key=lambda r: (-float(r["score"]), r["word"]))
    temp_prons = dict(used_prons)
    kept_scored_order, _ = deduplicate_phonetic([r["word"] for r in rows_by_global_score], cmu, temp_prons)
    kept_scored_set = set(kept_scored_order)

    scored_force = [r["word"] for r in scored_noun_rows if r["noun_class"] == "N_FORCE" and r["word"] in kept_scored_set]
    scored_food = [r["word"] for r in scored_noun_rows if r["noun_class"] == "N_FOOD" and r["word"] in kept_scored_set]
    scored_obj = [r["word"] for r in scored_noun_rows if r["noun_class"] == "N_OBJ" and r["word"] in kept_scored_set]

    assert len(scored_force) >= N_FORCE_COUNT, f"Only {len(scored_force)} scored N_FORCE; need {N_FORCE_COUNT}"
    assert len(scored_food) >= N_FOOD_COUNT, f"Only {len(scored_food)} scored N_FOOD; need {N_FOOD_COUNT}"

    n_force = scored_force[:N_FORCE_COUNT]
    n_food = scored_food[:N_FOOD_COUNT]
    # Overflow from N_FORCE / N_FOOD flows cleanly into T2/T3 concrete object tail (not Prime T1!)
    overflow_scored = scored_force[N_FORCE_COUNT:] + scored_food[N_FOOD_COUNT:]

    need_obj_t1 = N_T1_PRIME - (len(n_anim) + len(n_force) + len(n_food))
    assert len(scored_obj) >= need_obj_t1, f"Only {len(scored_obj)} scored N_OBJ for T1 Prime; need {need_obj_t1}"
    n_obj_t1 = scored_obj[:need_obj_t1]
    scored_t2_pool = scored_obj[need_obj_t1:] + overflow_scored

    # Lock all scored nouns committed so far before topping up remaining T2/T3/T4 tail from Brysbaert!
    committed_nouns = n_anim + n_force + n_food + n_obj_t1 + scored_t2_pool
    used_n_all = used_words | set(committed_nouns) | all_verified_anim_set
    tail_prons: dict[str, str] = {}
    deduplicate_phonetic(preps + advs + adjs + verbs + verbs_intr + committed_nouns, cmu, tail_prons)

    from build_nouns_lexicon import NOUN_HARD_BANS
    obj_pri = set(OBJECT_PRIORITY)
    ocean_tech = set(OCEAN_TECH_PRIORITY)
    banned_n = EXTRA_NOUN_BLOCKLIST | VAGUE_OR_NONTHING_NOUNS | STAGE1_EXTRA_BAD_NOUNS | NOUN_HARD_BANS

    def score_tail_noun(w: str, d: dict) -> float:
        fp = freq_points(d["freq"]) * 0.85
        kp = known_points(d["pk"]) * 0.95
        bp = brevity_points(w, cmu) * 1.1
        sp = speech_imagery_bonus(w, d, cmu)
        conc = d["conc"]
        conc_pts = max(-10.0, (conc - 2.0) / 3.0 * 30.0)
        if conc < 3.65:
            conc_pts -= (3.65 - conc) * 28.0
        pos_pts = 8.0 if d["pos"] == "Noun" else -8.0
        bonus = -18.0 if w in ocean_tech else (10.0 if w in obj_pri and d["pk"] >= 0.90 else 0.0)
        return fp + kp + bp + sp + conc_pts + pos_pts + bonus

    tail_scored: list[tuple[float, str]] = []
    for w, d in brys.items():
        if w in used_n_all or w in banned_n or is_role_noun(w) or not is_valid_noun(w):
            continue
        if d["pos"] == "Noun" and d["pk"] >= 0.72:
            tail_scored.append((score_tail_noun(w, d), w))
        elif d["pos"] == "#N/A" and d["conc"] >= 3.9 and d["pk"] >= 0.90 and w in cmu:
            tail_scored.append((score_tail_noun(w, d) - 10.0, w))

    tail_scored.sort(key=lambda x: (-x[0], x[1]))
    tail_kept, _ = deduplicate_phonetic([w for _, w in tail_scored], cmu, tail_prons)

    rem_after_t1 = scored_t2_pool + tail_kept
    need_obj_t2 = N_T2_URBAN - N_T1_PRIME
    need_obj_t3 = N_T3_RURAL - N_T2_URBAN
    need_t4 = N_TOTAL_COUNT - N_T3_RURAL
    assert len(rem_after_t1) >= need_obj_t2 + need_obj_t3 + need_t4, (
        f"Only {len(rem_after_t1)} clean tail nouns; need {need_obj_t2 + need_obj_t3 + need_t4}"
    )

    n_obj_t2 = rem_after_t1[:need_obj_t2]
    n_obj_t3 = rem_after_t1[need_obj_t2 : need_obj_t2 + need_obj_t3]
    n_deep_t4 = rem_after_t1[need_obj_t2 + need_obj_t3 : need_obj_t2 + need_obj_t3 + need_t4]

    assert len(n_anim) == N_ANIM_COUNT, f"N_ANIM: {len(n_anim)} != {N_ANIM_COUNT}"
    assert len(n_force) == N_FORCE_COUNT, f"N_FORCE: {len(n_force)} != {N_FORCE_COUNT}"
    assert len(n_food) == N_FOOD_COUNT, f"N_FOOD: {len(n_food)} != {N_FOOD_COUNT}"
    assert len(n_obj_t1) == need_obj_t1
    assert len(n_obj_t2) == need_obj_t2
    assert len(n_obj_t3) == need_obj_t3
    assert len(n_deep_t4) == need_t4

    nouns = n_anim + n_force + n_food + n_obj_t1 + n_obj_t2 + n_obj_t3 + n_deep_t4
    assert len(nouns) == N_TOTAL_COUNT

    # Final global verification: 0 overlaps AND 0 exact US/RP homophones across ALL 5 lists!
    all_5 = [("prep", preps), ("adj", adjs), ("verb", verbs), ("verb_intr", verbs_intr), ("noun", nouns)]
    seen_all = set()
    for slot, lst in all_5:
        for w in lst:
            assert w not in seen_all, f"Cross-slot overlap: {w} in {slot}"
            seen_all.add(w)
    check_prons: dict[str, str] = {}
    _, global_drops = deduplicate_phonetic([w for _, lst in all_5 for w in lst], cmu, check_prons)
    assert len(global_drops) == 0, f"Global homophone leak: {global_drops[:10]}"

    # Write all 5 wordlists (and remove obsolete adv.txt if present)
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    adv_file = GEN_DIR / "adv.txt"
    if adv_file.exists():
        adv_file.unlink()
    for fname, lst in [
        ("prep.txt", preps),
        ("adj.txt", adjs),
        ("verb.txt", verbs),
        ("verb_intr.txt", verbs_intr),
        ("noun.txt", nouns),
    ]:
        (GEN_DIR / fname).write_text("\n".join(lst) + "\n", encoding="utf-8")

    # Build compact phonetic map (word -> primary stress-stripped ARPAbet) for Stage 5 speech recovery!
    phon_lines = []
    for _, lst in all_5:
        for w in lst:
            prons = cmu.get(w)
            if prons:
                phon_lines.append(f"{w}\t{prons[0]}")
    (GEN_DIR / "phonemes.tsv").write_text("\n".join(phon_lines) + "\n", encoding="utf-8")

    # Summary stats
    t1_nouns = nouns[:N_T1_PRIME]
    avg_conc_t1 = sum((brys[w]["conc"] if w in brys else 4.75) for w in t1_nouns) / len(t1_nouns)
    avg_sd_t1 = sum((brys[w]["conc_sd"] if w in brys else 0.55) for w in t1_nouns) / len(t1_nouns)
    avg_syl_t1 = sum(syllable_count(w, cmu) for w in t1_nouns) / len(t1_nouns)
    tricky_t1 = sum(1 for w in t1_nouns if is_spelling_tricky(w))

    print("=== v0.3 STAGE 1 GLOBAL 5-SLOT STORYBOOK LEXICON BUILT (0 ADVERBS, 0 CROSS-SLOT HOMOPHONES!) ===")
    print(f"  prep.txt      : {len(preps):5d} | {preps}")
    print(f"  adj.txt       : {len(adjs):5d} | R1_U={len(a_r1_univ)}, R1_M={len(a_r1_mood)}, R2_U={len(a_r2_univ)}, R2_T={len(a_r2_taste)}, T4={len(a_t3)}")
    print(f"                  R1 head: {a_r1_univ[:12]} | R2 head: {a_r2_univ[:12]}")
    print(f"  verb.txt      : {len(verbs):5d} | V_PHYS={len(v_phys)}, V_AGENT={len(v_agent)}, T4={len(v_t3)}")
    print(f"                  PHYS head: {v_phys[:12]} | AGENT head: {v_agent[:12]}")
    print(f"  verb_intr.txt : {len(verbs_intr):5d} | head: {verbs_intr[:14]} | tail: {verbs_intr[-8:]}")
    print(f"  noun.txt      : {len(nouns):5d} | Anim={len(n_anim)}, Force={len(n_force)}, Food={len(n_food)}, T1_Obj={len(n_obj_t1)}, T2_Obj={len(n_obj_t2)}, T3_Obj={len(n_obj_t3)}, T4={len(n_deep_t4)}")
    print(f"                  Anim head: {n_anim[:12]} | Force head: {n_force[:12]} | Food head: {n_food[:12]} | T1 Obj head: {n_obj_t1[:12]} | T1 Obj tail: {n_obj_t1[-12:]}")
    print(f"  Tier 1 Prime  : {len(t1_nouns)} nouns | avgConc={avg_conc_t1:.2f}, avgConcSD={avg_sd_t1:.2f}, avgSyl={avg_syl_t1:.2f}, trickySpelling={tricky_t1}/{len(t1_nouns)} ({tricky_t1/len(t1_nouns)*100:.1f}%)")
    print(f"  phonemes.tsv  : {len(phon_lines):5d} CMUdict entries ({(GEN_DIR / 'phonemes.tsv').stat().st_size / 1024:.1f} KB raw)")


if __name__ == "__main__":
    main()
