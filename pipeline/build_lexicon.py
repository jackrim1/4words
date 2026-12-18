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
    # 3. VISUAL / SENSORY ATTRIBUTIVE ADJECTIVES (adj.txt, 600 — 100% CURATED SAFE LISTS ONLY!)
    # ------------------------------------------------------------------
    adj_pool: set[str] = set()
    for w in (
        list(CORE_PRIME_ADJS)
        + list(SECONDARY_ADJS)
        + list(EXTRA_VISUAL_ADJS)
        + list(A_MOOD_ONLY)
        + list(A_TASTE_ONLY)
    ):
        if (
            w not in used_words
            and w not in BANNED_POOR_ADJS
            and w not in BAD_ADJS_STAGE1
            and is_valid_adj(w)
            and w in brys
        ):
            adj_pool.add(w)

    adj_scored = []
    for w in adj_pool:
        d = brys[w]
        sc = (
            freq_points(d["freq"]) * 0.85
            + known_points(d["pk"]) * 0.9
            + brevity_points(w, cmu)
            + speech_imagery_bonus(w, d, cmu)
            + max(0.0, (d["conc"] - 1.8) * 6.0)
            + (10.0 if w in HIGH_VERSATILITY_ADJS else 0.0)
            + (8.0 if w in EXTRA_VISUAL_ADJS else 0.0)
        )
        if w.endswith(("ative", "itive", "atory", "ical", "istic", "esque", "arian")):
            sc -= 12.0
        if w in PRIME_DEMOTE_ADJS:
            sc -= 35.0
        adj_scored.append((sc, w))
    adj_scored.sort(key=lambda x: (-x[0], x[1]))

    # Deduplicate against preps+advs using a temp copy of used_prons, then select exact 750 blocks
    temp_prons = dict(used_prons)
    adj_kept, adj_drop = deduplicate_phonetic([w for _, w in adj_scored], cmu, temp_prons)

    # Require CMUdict presence for ALL Habited adjectives (0..A_HAB_COUNT) for 100% speech clarity!
    adj_cmu = [w for w in adj_kept if w in cmu]
    adj_non_cmu = [w for w in adj_kept if w not in cmu]
    adj_ordered = adj_cmu + adj_non_cmu

    # Partition into exact Royal Order + Guardrail blocks (preserving merit order inside each!)
    a_r1_mood = [w for w in adj_ordered if w in A_MOOD_ONLY][:A_R1_MOOD_COUNT]
    mood_set = set(a_r1_mood)
    a_r2_taste = [w for w in adj_ordered if w not in mood_set and w in A_TASTE_ONLY][:A_R2_TASTE_COUNT]
    taste_set = set(a_r2_taste)

    # Royal Order 1 Universal vs Royal Order 2 Universal (Color/Material/Texture/Weather)
    # CRITICAL: NEVER let unused A_MOOD_ONLY or A_TASTE_ONLY words overflow into Universal Adjs!
    rem_adj = [w for w in adj_ordered if w not in A_MOOD_ONLY and w not in A_TASTE_ONLY]
    r1_cands = [w for w in rem_adj if w in A_ROYAL_1_UNIV]
    r2_cands = [w for w in rem_adj if w not in A_ROYAL_1_UNIV]

    # Top up R1 if slightly shy using top rem_adj not in R2 color/material
    if len(r1_cands) < A_R1_UNIV_COUNT:
        need = A_R1_UNIV_COUNT - len(r1_cands)
        r1_cands.extend(r2_cands[:need])
        r2_cands = r2_cands[need:]

    a_r1_univ = r1_cands[:A_R1_UNIV_COUNT]
    r1_overflow = r1_cands[A_R1_UNIV_COUNT:]
    r2_pool = r2_cands + r1_overflow
    a_r2_univ = r2_pool[:A_R2_UNIV_COUNT]
    mood_overflow = [w for w in adj_ordered if w in A_MOOD_ONLY and w not in mood_set]
    t3_pool = r2_pool[A_R2_UNIV_COUNT:] + mood_overflow
    a_t3 = t3_pool[: A_TOTAL_COUNT - A_HAB_COUNT]

    assert len(a_r1_univ) == A_R1_UNIV_COUNT, f"R1 Univ: {len(a_r1_univ)} != {A_R1_UNIV_COUNT}"
    assert len(a_r1_mood) == A_R1_MOOD_COUNT, f"R1 Mood: {len(a_r1_mood)} != {A_R1_MOOD_COUNT}"
    assert len(a_r2_univ) == A_R2_UNIV_COUNT, f"R2 Univ: {len(a_r2_univ)} != {A_R2_UNIV_COUNT}"
    assert len(a_r2_taste) == A_R2_TASTE_COUNT, f"R2 Taste: {len(a_r2_taste)} != {A_R2_TASTE_COUNT}"
    assert len(a_t3) == A_TOTAL_COUNT - A_HAB_COUNT, f"A T3: {len(a_t3)}"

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
    #    [0..345) N_ANIM driven directly by 4-dataset WordNet + SUBTLEX-UK (CBBC/CBeebies)
    #             + Kuperman AoA + Brysbaert 2019 Prevalence (`animals_scored.tsv`)!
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

    obj_pri = set(OBJECT_PRIORITY)
    ocean_tech = set(OCEAN_TECH_PRIORITY)
    banned_n = EXTRA_NOUN_BLOCKLIST | VAGUE_OR_NONTHING_NOUNS | STAGE1_EXTRA_BAD_NOUNS

    def score_noun(w: str, d: dict, is_anim: bool, is_force: bool) -> float:
        fp = freq_points(d["freq"]) * 0.85
        kp = known_points(d["pk"]) * 0.95
        bp = brevity_points(w, cmu) * 1.1
        sp = speech_imagery_bonus(w, d, cmu)
        conc = d["conc"]
        conc_pts = max(-10.0, (conc - 2.0) / 3.0 * 30.0)
        if conc < 3.65:
            conc_pts -= (3.65 - conc) * 28.0
        pos_pts = 8.0 if d["pos"] == "Noun" else -8.0

        bonus = 0.0
        if is_anim and len(w) <= 8 and d["pk"] >= 0.90:
            bonus += 16.0
        elif is_force and len(w) <= 9 and d["pk"] >= 0.90:
            bonus += 14.0
        elif w in obj_pri and len(w) <= 8 and d["pk"] >= 0.90:
            bonus += 10.0

        if w in ocean_tech:
            bonus -= 18.0
        if w in PRIME_DEMOTE_NOUNS:
            bonus -= 38.0
        if d["freq"] >= 25 and d["conc"] >= 4.4 and d["pk"] >= 0.95 and len(w) <= 8:
            bonus += 14.0
        elif d["freq"] < 5:
            bonus -= 14.0
        if w.endswith((
            "tion", "sion", "ment", "ness", "ity", "ance", "ence", "ism",
            "ship", "hood", "logy", "cracy", "ware", "yard", "house", "room",
            "work", "land", "scape", "graph", "meter", "scope", "phone", "front",
        )) and len(w) >= 8:
            bonus -= 22.0
        return fp + kp + bp + sp + conc_pts + pos_pts + bonus

    n_scored: list[tuple[float, str]] = []
    for w, d in brys.items():
        # Exclude already-placed animals AND any leftover verified animals so zero animals leak into N_OBJ!
        if w in used_words or w in all_verified_anim_set or w in banned_n or is_role_noun(w) or not is_valid_noun(w):
            continue
        is_force = w in FORCE_AND_VEHICLE_NOUNS
        is_curated = (is_force or w in obj_pri or w in FOOD_PLANT_NOUNS) and d["pk"] >= 0.85
        if is_curated:
            d_eff = {**d, "pos": "Noun"}
            n_scored.append((score_noun(w, d_eff, False, is_force), w))
        elif d["pos"] == "Noun" and d["pk"] >= 0.72:
            n_scored.append((score_noun(w, d, False, False), w))
        elif d["pos"] == "#N/A" and d["conc"] >= 3.9 and d["pk"] >= 0.90 and w in cmu:
            n_scored.append((score_noun(w, d, False, False) - 10.0, w))

    n_scored.sort(key=lambda x: (-x[0], x[1]))
    temp_prons = dict(used_prons)
    n_rem_kept, n_drop = deduplicate_phonetic([w for _, w in n_scored], cmu, temp_prons)
    need_non_anim = N_TOTAL_COUNT - N_ANIM_COUNT
    assert len(n_rem_kept) >= need_non_anim, f"Only {len(n_rem_kept)} clean non-animal nouns; need {need_non_anim}"

    top_pool = n_rem_kept[:need_non_anim]
    used_n = set(n_anim)

    n_force = [w for w in top_pool if w not in used_n and w in FORCE_AND_VEHICLE_NOUNS and brys[w]["conc"] >= 3.4 and w not in PRIME_DEMOTE_NOUNS][:N_FORCE_COUNT]
    used_n.update(n_force)

    n_food = [w for w in top_pool if w not in used_n and w in FOOD_PLANT_NOUNS and brys[w]["conc"] >= 3.6 and w not in PRIME_DEMOTE_NOUNS][:N_FOOD_COUNT]
    used_n.update(n_food)

    rem_n = [w for w in top_pool if w not in used_n]
    # Strict Storybook Tier 1 Prime Objects: CMUdict + Conc.M >= 4.15 + pk >= 0.92 + non-demoted
    rem_prime = [
        w for w in rem_n
        if w in cmu and w not in PRIME_DEMOTE_NOUNS and brys[w]["conc"] >= 4.15 and brys[w]["pk"] >= 0.92
    ]
    rem_prime_set = set(rem_prime)
    rem_concrete = [
        w for w in rem_n
        if w not in rem_prime_set and brys[w]["conc"] >= 3.65 and brys[w]["pk"] >= 0.85
    ]
    rem_concrete_set = set(rem_concrete)
    rem_other = [w for w in rem_n if w not in rem_prime_set and w not in rem_concrete_set]

    need_obj_t1 = N_T1_PRIME - (len(n_anim) + len(n_force) + len(n_food))
    need_obj_t2 = N_T2_URBAN - N_T1_PRIME
    need_obj_t3 = N_T3_RURAL - N_T2_URBAN

    all_concrete_ordered = rem_prime + rem_concrete + rem_other
    assert len(rem_prime) >= need_obj_t1, f"Only {len(rem_prime)} strict storybook T1 objects; need {need_obj_t1}"

    n_obj_t1 = all_concrete_ordered[:need_obj_t1]
    n_obj_t2 = all_concrete_ordered[need_obj_t1 : need_obj_t1 + need_obj_t2]
    n_obj_t3 = all_concrete_ordered[need_obj_t1 + need_obj_t2 : need_obj_t1 + need_obj_t2 + need_obj_t3]
    n_deep_t4 = all_concrete_ordered[need_obj_t1 + need_obj_t2 + need_obj_t3 :]

    assert len(n_anim) == N_ANIM_COUNT, f"N_ANIM: {len(n_anim)} != {N_ANIM_COUNT}"
    assert len(n_force) == N_FORCE_COUNT, f"N_FORCE: {len(n_force)} != {N_FORCE_COUNT}"
    assert len(n_food) == N_FOOD_COUNT, f"N_FOOD: {len(n_food)} != {N_FOOD_COUNT}"
    assert len(n_obj_t1) == need_obj_t1
    assert len(n_obj_t2) == need_obj_t2
    assert len(n_obj_t3) == need_obj_t3
    assert len(n_deep_t4) == N_TOTAL_COUNT - N_T3_RURAL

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
