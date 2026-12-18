"""Build a Comprehensive, Expansion-First, Psycholinguistically Grounded + GPT-2 Probed Lexicon
of Concrete, 10-Year-Old-Understandable English Nouns (`data/generated/nouns_scored.tsv`).

6-Dataset + WordNet 26-Supersense + 4-Axis Neural Methodology (parallel to `build_animals_lexicon.py`,
`build_verbs_lexicon.py`, and `build_adjs_lexicon.py`):
  1. Princeton WordNet 3.1 (`index.noun`, `data.noun`) — full universe of ~60k single-word nouns
     with exact lexicographer supersenses (`artifact`, `food`, `plant`, `object`, `phenomenon`,
     `location`, `substance` vs. `person`, `body`, `act`, `event`, `cognition`, `state`, etc.).
  2. SUBTLEX-UK (van Heuven et al., 2014) — CBBC (ages 6-12) & CBeebies (<6) children's TV
     exposure, dispersion (CD), Zipf scores, and `uk_dom_pos`.
  3. Kuperman et al. (2012) Age of Acquisition (`kuperman_aoa_51715.csv`).
  4. Brysbaert et al. (2019) English Word Prevalence (`brysbaert_prevalence_2019.txt`).
  5. Brysbaert et al. (2014) Concreteness (`data/raw/brysbaert_concreteness.tsv`).
  6. Lancaster Sensorimotor Norms (Lynott et al., 2020) — `Visual`, `Haptic`, `Auditory`,
     `Gustatory`, `Olfactory` perceptual strength.
  7. Offline 4-Axis GPT-2 Noun Prober (cached in `data/cache/norms/`):
     - Axis 1: Physical Drawability / Scene Visualizability (`"A vivid painting of the {n}."` vs `"An abstract concept of {n}."`).
     - Axis 2: Countable vs. Mass Naturalness (`"A big {n}"` vs `"The big {n}"`).
     - Axis 3: Multi-Template Storybook Object/Spatial Versatility (`"The fox found the {n}."`, `"The lantern beside the {n}."`).
     - Axis 4: Semantic Block Verification (`N_FORCE` moving vehicle/natural force vs `N_FOOD` food/plant vs `N_OBJ` physical object/place).

Preserves ALL 345 verified 10yo animals (`animals_scored.tsv`), ALL 405 Prime adjectives (`adj.txt`),
ALL 280 Prime transitive verbs (`verb.txt`), ALL 150 Prime intransitives (`verb_intr.txt`), and
ALL 26 prepositions (`prep.txt`) bit-for-bit!

Outputs:
  - data/cache/norms/gpt2_noun_probes_v1_<hash>.npz
  - data/generated/nouns_scored.tsv

Usage:
  /Users/j/code/paint-outline/.venv/bin/python pipeline/build_nouns_lexicon.py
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
from build_lexicon import STAGE1_EXTRA_BAD_NOUNS
from build_nouns import BANNED_SUBSTRINGS, EXTRA_NOUN_BLOCKLIST, OBJECT_PRIORITY, OCEAN_TECH_PRIORITY
from build_verbs_lexicon import load_lancaster
from semantic_classes import FOOD_PLANT_NOUNS, FORCE_AND_VEHICLE_NOUNS
from word_filters import (
    is_spelling_tricky,
    is_valid_noun,
    load_cmudict,
    uk_rp_keys,
)
from word_scoring import VAGUE_OR_NONTHING_NOUNS, is_role_noun, load_brysbaert, syllable_count

NORMS_DIR = ROOT / "data/cache/norms"
RAW_DIR = ROOT / "data/raw"
GEN_DIR = ROOT / "data/generated"
WN_ZIP = NORMS_DIR / "wordnet.zip"

ASCII_NOUN_RE = re.compile(r"^[a-z]{3,12}$")

LEX_NAMES = {
    3: "Tops", 4: "act", 5: "animal", 6: "artifact", 7: "attribute", 8: "body",
    9: "cognition", 10: "communication", 11: "event", 12: "feeling", 13: "food",
    14: "group", 15: "location", 16: "motive", 17: "object", 18: "person",
    19: "phenomenon", 20: "plant", 21: "possession", 22: "process", 23: "quantity",
    24: "relation", 25: "shape", 26: "state", 27: "substance", 28: "time",
}
CONCRETE_LEX = frozenset({"artifact", "food", "plant", "object", "substance", "phenomenon", "location"})
BAD_NONCONC_LEX = frozenset({
    "act", "event", "cognition", "communication", "attribute", "feeling",
    "state", "person", "body", "process", "time", "quantity", "relation",
    "motive", "possession", "group",
})

# Iconic 10-year-old countable + storybook mass nouns rescued from legacy v0.1 EXTRA_NOUN_BLOCKLIST!
RESCUED_COUNTABLE_NOUNS = frozenset({
    "cloud", "storm", "ocean", "sea", "sky", "tide", "tram", "tsunami",
    "slide", "comb", "sail", "straw", "home", "airport", "cloth", "tie",
    "bluebell", "world", "land", "earth", "space", "fire", "fog", "mist",
    "granite", "pebble", "boulder", "rainbow", "waterfall", "lighthouse",
    "windmill", "campfire", "sunrise", "sunset", "twilight", "eclipse",
    "avalanche", "blizzard", "tornado", "hurricane", "thunderstorm",
    "helicopter", "motorcycle", "spaceship", "motorboat", "skateboard",
    "ambulance", "steamboat", "lifeboat", "houseboat", "hovercraft",
    "spacecraft", "snowmobile", "surfboard", "snowboard", "steamroller",
    "telescope", "wheelbarrow", "cauliflower", "wildflower", "chocolate",
    "farmhouse", "riverbank", "candlestick", "honeycomb", "skyscraper",
    "candlelight", "mountainside", "xylophone", "microphone", "photograph",
    "telephone", "thermometer", "tablecloth", "beanbag", "birdcage",
    "doghouse", "footstool", "chalkboard", "lampshade", "windowsill",
    "hairbrush", "ornament", "barnyard", "stepladder", "wristwatch",
    "barbershop", "footpath", "wallpaper", "highchair", "schoolbag",
    "paintbox", "firecracker", "typewriter", "paperclip", "starship",
    "lasagna", "croissant", "baguette",
})

# ~35 universally beloved storybook mass foods, drinks & nature substances (approved by user!)
ICONIC_MASS_FOODS = frozenset({
    "honey", "milk", "bread", "cheese", "soup", "butter", "rice", "coffee",
    "corn", "juice", "sugar", "jam", "syrup", "tea", "chocolate", "popcorn",
    "spaghetti", "macaroni", "oatmeal", "granola", "porridge", "cereal",
    "bacon", "ham", "sauce", "custard", "caramel", "toffee", "cocoa",
    "lemonade", "spinach", "lettuce", "broccoli", "celery", "garlic",
    "salt", "flour", "wheat", "stew", "jelly", "cinnamon", "vanilla",
    "ginger", "parsley", "basil", "ketchup", "mustard", "fudge", "taffy",
    "marshmallow", "butterscotch", "applesauce", "guacamole", "hummus",
})
ICONIC_MASS_FORCES = frozenset({
    "wind", "rain", "snow", "hail", "fog", "mist",
})
ICONIC_MASS_NATURE_OBJECTS = frozenset({
    "water", "ice", "sand", "mud", "grass", "paper", "soap", "chalk",
    "clay", "frost", "steam", "smoke", "cloth", "hay", "straw", "wax",
    "leather", "ink", "paint", "glue", "dust", "gravel", "moss", "wool",
    "silk", "cotton", "linen", "fur", "gold", "silver", "copper", "bronze",
    "wood", "steel", "timber", "glitter", "rainwater", "seawater", "sunshine",
    "moonlight", "starlight", "sunlight", "daylight", "firewood", "driftwood",
})
ALL_RESCUED_MASS_NOUNS = ICONIC_MASS_FOODS | ICONIC_MASS_FORCES | ICONIC_MASS_NATURE_OBJECTS

# Strictly allow physical storybook objects whose WordNet primary supersense is communication/possession/event/time
PHYSICAL_OBJECT_EXEMPTIONS = frozenset({
    "pearl", "coin", "dollar", "penny", "badge", "medal", "letter", "postcard",
    "booklet", "textbook", "cookbook", "storybook", "notebook", "journal",
    "diary", "atlas", "map", "calendar", "signpost", "buoy", "campfire",
    "carnival", "festival", "glitter", "ribbon", "trophy", "stamp", "ticket",
    "envelope", "scroll", "painting", "drawing", "cartoon", "movie", "camera",
    "photo", "photograph", "poster", "billboard", "sunrise", "sunset",
    "sundown", "daybreak", "twilight", "rainbow", "eclipse", "blizzard",
    "tornado", "hurricane", "avalanche", "mudslide", "landslide",
    "thunderstorm", "earthquake", "wildfire", "volcano", "monsoon", "cyclone",
    "typhoon", "tsunami", "whirlwind", "whirlpool", "geyser", "aurora",
    "firework", "parade", "circus", "picnic", "bonfire", "spotlight",
    "sunbeam", "moonbeam", "shadow", "footprint", "puddle", "waterfall",
    "fountain", "banner", "flag", "pennant", "plaque", "emblem", "crest",
    "jewel", "gem", "diamond", "emerald", "ruby", "sapphire", "opal", "locket",
    "crown", "tiara", "necklace", "bracelet", "ring", "brooch", "pendant",
    "treasure", "gift", "prize", "award", "parcel", "package",
    "card", "menu", "chart", "blueprint", "magazine", "newspaper", "comic",
    "novel", "book", "dictionary", "encyclopedia", "sticker", "magnet",
    "puzzle", "domino", "dice", "chessboard", "checkerboard", "kite", "toy",
    "doll", "teddy", "robot", "puppet", "balloon", "pinwheel", "marbles",
    "sandcastle", "snowman", "scarecrow", "statue", "sculpture", "mural",
    "mosaic", "tapestry", "quilt", "blanket", "pillow", "cushion",
})

# Hard-banned leaks discovered in v0.3.3 audit: poisons, medical/body, alcohol/drugs/gambling,
# military, human roles, actions/sports/sounds/facial expressions, abstract measurements/docs, & yielded `tee` -> `tea`!
NOUN_HARD_BANS = frozenset({
    # Yield golf `tee` (#1172) to unlock iconic 10yo beverage `tea`!
    "tee",
    # Poisonous / medical / body / gross / unpleasant
    "hemlock", "lesion", "clot", "plasma", "serum", "pimple", "sunburn",
    "goatee", "afro", "pinkie", "freckle", "waistline", "hairline", "pee",
    "poop", "garbage", "trash", "junk", "waste", "rubbish", "litter", "slime",
    "mucus", "scab", "wart", "blister", "bruise", "rash", "scar", "acne",
    "dandruff", "earwax", "booger", "snot", "spit", "drool", "sweat",
    "lard", "turpentine", "butane", "propane", "toner", "bleach", "ammonia",
    "asbestos", "arsenic", "cyanide", "radon", "uranium", "plutonium",
    # Alcohol, drugs, tobacco, gambling, military/weapons
    "cognac", "sherry", "keg", "hemp", "roulette", "platoon", "warship",
    "battleship", "destroyer", "gunboat", "torpedo", "missile", "cannonball",
    "grenade", "bazooka", "bayonet", "musket", "shotgun", "revolver",
    "whiskey", "whisky", "vodka", "rum", "gin", "tequila", "brandy", "bourbon",
    "scotch", "lager", "ale", "stout", "cider", "mead", "sake", "martini",
    "mojito", "margarita", "champagne", "espresso_ok", "cigar", "cigarette",
    "tobacco", "snuff", "opium", "cannabis", "marijuana", "cocaine", "heroin",
    "casino", "blackjack", "poker", "baccarat", "slot", "lottery",
    # Human roles / people / family / insults
    "auntie", "momma", "mama", "papa", "daddy", "mommy", "granny", "nanny",
    "vet", "welder", "courier", "bellhop", "talker", "loon", "albino",
    "vermin", "primate", "mermaid", "pirate", "ninja", "wizard", "witch",
    "knight", "viking", "cowboy", "sheriff", "bandit", "outlaw", "thief",
    "robber", "burglar", "crook", "villain", "monster", "zombie", "vampire",
    "ghost", "goblin", "troll", "ogre", "elf", "fairy", "pixie", "gnome",
    "dwarf", "giant", "angel", "demon", "devil", "angel", "hero", "champ",
    "chef", "cook", "baker", "butcher", "barber", "tailor", "cobbler",
    "plumber", "carpenter", "mason", "painter", "sculptor", "potter", "weaver",
    "sailor", "captain", "admiral", "pilot", "driver", "rider", "skier",
    "skater", "swimmer", "runner", "jumper", "diver", "boxer", "wrestler",
    "golfer", "bowler", "archer", "hunter", "trapper", "fisher", "angler",
    "ranger", "scout", "guide", "guard", "sentry", "warden", "keeper",
    "herder", "shepherd", "rancher", "planter", "grower", "florist", "grocer",
    "vendor", "dealer", "broker", "banker", "teller", "clerk", "cashier",
    "waiter", "host", "guest", "visitor", "tourist", "traveler", "camper",
    "hiker", "biker", "cyclist", "motorist", "pedestrian", "commuter",
    "student", "pupil", "scholar", "teacher", "tutor", "mentor", "coach",
    "trainer", "doctor", "dentist", "surgeon", "medic", "chemist", "scientist",
    "biologist", "physicist", "botanist", "geologist", "astronomer", "inventor",
    "engineer", "mechanic", "technician", "operator", "programmer", "hacker",
    "writer", "author", "poet", "novelist", "editor", "reporter", "journalist",
    "blogger", "anchor", "speaker", "orator", "singer", "vocalist", "drummer",
    "guitarist", "pianist", "violinist", "cellist", "flutist", "trumpeter",
    "dancer", "actor", "actress", "comic", "jester", "acrobat", "juggler",
    "magician", "artist", "illustrator", "animator", "director", "producer",
    "mayor", "governor", "senator", "president", "monarch", "emperor", "prince",
    "princess", "duke", "duchess", "baron", "earl", "count", "lord", "lady",
    "sir", "madam", "miss", "buddy", "pal", "mate", "chum", "friend", "foe",
    "enemy", "rival", "neighbor", "stranger", "citizen", "resident", "native",
    "nomad", "pioneer", "settler", "explorer", "voyager", "astronaut",
    "mariner", "skipper", "helmsman", "deckhand", "steward", "porter", "valet",
    "butler", "maid", "janitor", "custodian", "caretaker", "gardener",
    "toddler", "infant", "baby", "kid", "youth", "teen", "adult", "senior",
    "elder", "twin", "sibling", "cousin", "nephew", "niece", "uncle", "aunt",
    "parent", "mother", "father", "sister", "brother", "spouse", "bride",
    "groom", "fiance", "widow", "orphan", "heir", "mascot", "avatar",
    # Actions, events, sports, games, sounds, facial expressions, measurements, abstract docs
    "nudge", "bite", "sip", "squat", "limp", "crouch", "snort", "smirk",
    "blush", "curtsy", "handshake", "handstand", "hiccup", "yodel", "burp",
    "sneeze", "cough", "yawn", "wink", "blink", "nod", "shrug", "frown",
    "grin", "smile", "laugh", "giggle", "chuckle", "whisper", "shout", "yell",
    "scream", "cheer", "applause", "clap", "snap", "tap", "knock", "thud",
    "bang", "boom", "crash", "splash", "drip", "drop", "spill", "leak",
    "dive", "stretch", "crack", "mix", "spray", "slap", "kick", "punch",
    "poke", "pinch", "tickle", "hug", "kiss", "pat", "rub", "scrub",
    "golf", "soccer", "hockey", "rugby", "judo", "polo", "stickball",
    "backstroke", "kickoff", "waltz", "tango", "salsa_dance", "ballet",
    "tennis", "baseball", "football", "basketball", "volleyball", "softball",
    "handball", "dodgeball", "kickball", "paintball", "cricket_sport",
    "bowling", "boxing", "fencing", "rowing", "skiing", "skating", "surfing",
    "cycling", "diving", "hiking", "camping", "fishing", "hunting", "sailing",
    "scuba", "snorkel_act", "karate", "kungfu", "jujitsu", "taekwondo",
    "quiz", "exam", "test", "trial", "match", "bout", "race", "relay",
    "sprint", "marathon", "derby", "regatta", "tournament", "championship",
    "pileup", "jam_traffic", "detour", "delay", "pause", "break", "rest",
    "nap", "siesta", "slumber", "doze", "snooze", "dream", "nightmare",
    "ton", "pint", "quart", "gallon", "liter", "ounce", "pound", "gram",
    "kilogram", "inch", "foot", "yard_unit", "mile", "meter", "centimeter",
    "acre", "hectare", "dozen", "score", "gross", "pair", "couple", "trio",
    "quartet", "quintet", "sextet", "octet", "decade", "century", "millennium",
    "digit", "comma", "period", "colon", "hyphen", "apostrophe", "slash",
    "peso", "euro", "yen", "franc", "rupee", "ruble", "lira", "krone",
    "typeface", "font", "visa", "ballot", "coupon", "voucher", "receipt",
    "invoice", "bill", "check", "cheque", "banknote", "currency", "coinage",
    "screenplay", "script", "text", "graph", "chart_abs", "diagram", "logo",
    "emblem_abs", "monogram", "slogan", "motto", "proverb", "riddle", "pun",
    "joke", "story", "tale", "fable", "myth", "legend", "poem", "verse",
    "rhyme", "lyric", "song", "tune", "melody", "chord", "note_mus", "beat",
    "rhythm", "tempo", "harmony", "symphony", "opera", "sonata", "ballad",
    "manual", "brochure", "pamphlet", "leaflet", "flyer", "flier", "handout",
    "catalog", "catalogue", "directory", "almanac", "gazette", "guidebook",
    "yearbook", "handbook", "ledger", "register", "roster", "schedule",
    "agenda", "itinerary", "menu_abs", "recipe", "formula", "equation",
    "diploma", "degree", "certificate", "license", "permit", "passport",
    "patent", "copyright", "trademark", "contract", "treaty", "charter",
    "crossword", "sudoku", "anagram", "acronym", "cipher", "code", "password",
    "shipload", "boatload", "truckload", "carload", "busload", "armful",
    "handful", "spoonful", "cupful", "bucketful", "mouthful", "pocketful",
    "bushel", "peck", "barrel_unit", "mite", "haircut", "shave", "trim",
    "braid_act", "perm", "manicure", "pedicure", "facial", "massage",
    "inkblot", "smudge", "stain", "smear", "blot", "streak", "scratch",
    "dent", "chip", "nick", "notch", "slit", "tear", "rip", "hole", "gap",
    "slot", "crack", "crevice", "fissure", "crater_ok", "fingerprint",
    "tip", "area", "edge", "end", "front", "back", "side", "top", "bottom",
    "middle", "center", "centre", "corner_ok", "place", "spot", "site",
    "zone", "sector", "region", "district", "county", "state", "province",
    "nation", "country", "realm", "empire", "kingdom", "republic", "colony",
    "scene", "view", "sight", "vision", "glimpse", "glance", "stare", "gaze",
    "piece", "part", "bit", "chunk", "lump", "blob", "glob", "clump",
    "slice", "slab", "strip", "shard", "scrap", "shred", "crumb", "morsel",
    "flake", "speck", "grain", "drop", "droplet", "bead", "ball_ok",
    "stuff", "thing", "object", "item", "article", "unit", "element",
    "component", "module", "segment", "section", "portion", "fraction",
    "base", "bar", "match", "wetter", "mine", "device", "gadget", "widget",
    "apparatus", "appliance", "instrument_gen", "equipment", "gear", "kit",
    "outfit", "rig", "setup", "system", "network", "grid", "array", "matrix",
    "cutout", "auto", "flap", "vitamin", "mineral", "protein", "calcium",
    "sodium", "potassium", "oxygen", "hydrogen", "nitrogen", "carbon",
    "helium", "neon", "argon", "mercury_chem", "chlorine", "fluorine",
    "iodine", "sulfur", "phosphorus", "silicon", "titanium", "platinum",
    "cobalt", "nickel_chem", "zinc", "chromium", "aluminum", "aluminium",
    "tinfoil", "cellophane", "styrofoam", "fiberglass", "plexiglass",
    "plywood", "drywall", "asphalt", "tarmac", "grout", "mortar", "plaster",
    "putty", "caulk", "varnish", "lacquer", "enamel", "primer", "stain_wood",
    "modem", "router", "server", "browser", "cursor", "pixel", "byte",
    "megabyte", "gigabyte", "algorithm", "database", "software", "hardware",
    "firmware", "malware", "virus", "spam", "email", "voicemail", "podcast",
    "webcast", "blog", "vlog", "meme", "selfie", "emoji", "hashtag",
    "supermarket", "drugstore", "pharmacy", "hospital", "clinic", "asylum",
    "prison", "jail", "morgue", "cemetery", "graveyard", "mortuary",
    "cubicle", "office_abs", "boardroom", "newsroom", "courtroom", "courthouse",
    "armory", "barrack", "barracks", "bunker", "trench", "foxhole",
    "slaw", "entree", "patty", "gyro", "pita", "flan", "brie", "tofu",
    "mocha", "latte", "cumin", "thyme", "saffron", "truffle", "sorbet",
    "soybean", "algae", "laurel", "dogwood", "teakwood", "whetstone",
    "armoire", "futon", "cabana", "citadel", "chateau", "onyx", "henna",
    "cashmere", "fedora", "pewter", "talisman", "roadmap", "airbag",
    "paycheck", "backstreet", "floodlight", "freighter", "ballpoint",
    # Audit round 2 scrubs (generic category / abstract / gross / ambiguous)
    "animal", "mildew", "sty", "floater", "punt", "gill", "jack", "bob",
    "birdie", "checkout", "wreck", "rodeo", "bait", "pew", "abode", "sinker",
    "embroidery", "roadblock", "backseat", "danger", "horror", "emergency",
    "event", "action", "presence", "episode", "movement", "chase", "fashion",
    "level", "construction", "obstacle", "invention", "reflection", "link",
    "scan", "splat", "zip", "cycle", "environment", "range", "craft", "fare",
    "thaw", "blockage", "rumble", "clutch", "mirage", "passage", "pattern",
    "shade", "scoop", "pitch", "strand",
    # Final safety & gross/parasite/animal-skin/sport scrubs
    "jockstrap", "spitball", "hairball", "pigskin", "sheepskin", "bearskin",
    "snakeskin", "racquetball", "shot", "tick", "gargle", "cabbie", "larvae",
    "wrinkle", "pentagram", "antifreeze", "groomer", "polisher", "limerick",
    "roundabout", "codfish", "flounder", "rush", "highchair", "tenderloin",
    "throttle", "pawn", "bran", "guardhouse", "crawlspace", "beanpole",
    "hangout", "offstage", "slideshow", "airbase",
    # Ambiguous adj/time words with Conc.M < 3.5 (`current` 3.16, `present` 3.39)
    "current", "present",
}) - {
    "espresso_ok", "salsa_dance", "cricket_sport", "snorkel_act", "jam_traffic",
    "yard_unit", "chart_abs", "emblem_abs", "note_mus", "menu_abs",
    "barrel_unit", "crater_ok", "corner_ok", "ball_ok", "instrument_gen",
    "mercury_chem", "nickel_chem", "stain_wood", "office_abs",
}

# Explicit, curated 10-year-old-friendly Active Moving Vehicles & Natural Forces (N_FORCE!)
# Strictly excludes stationary appliances (lamp, clock, stove, oven, toaster, fan)!
CURATED_FORCE_VEHICLE_NOUNS = (set(FORCE_AND_VEHICLE_NOUNS) | {
    "cloud", "storm", "wind", "rain", "snow", "hail", "tide", "tram", "tsunami",
    "helicopter", "motorcycle", "thunderstorm", "spaceship", "motorboat",
    "skateboard", "ambulance", "steamboat", "lifeboat", "houseboat",
    "hovercraft", "spacecraft", "snowmobile", "surfboard", "snowboard",
    "steamroller", "starship", "tractor", "bulldozer", "forklift", "snowplow",
    "submarine", "sailboat", "rowboat", "speedboat", "tugboat", "riverboat",
    "ferry", "canoe", "kayak", "raft", "yacht", "ship", "boat", "barge",
    "car", "truck", "van", "taxi", "cab", "jeep", "train", "locomotive",
    "trolley", "subway", "plane", "airplane", "jet", "glider", "biplane",
    "blimp", "airship", "balloon", "rocket", "comet", "meteor", "asteroid",
    "planet", "moon", "sun", "star", "sunbeam", "moonbeam", "rainbow",
    "breeze", "gust", "gale", "blizzard", "tornado", "hurricane", "cyclone",
    "typhoon", "whirlwind", "whirlpool", "avalanche", "landslide", "earthquake",
    "volcano", "glacier", "waterfall", "river", "stream", "creek", "brook",
    "wave", "thunder", "wildfire", "eclipse", "bicycle", "tricycle",
    "unicycle", "scooter", "carriage", "chariot", "sleigh", "toboggan",
    "stagecoach", "caboose", "catamaran", "galleon", "rickshaw", "wheelchair",
    "drone", "satellite", "fireball", "spark", "flame", "blaze", "ember",
}) - {
    "warship", "schooner", "flagship", "monorail", "railcar", "nebula",
    "aurora", "gondola", "dinghy", "probe", "sidecar", "streetcar", "clipper",
    "cruiser", "lamp", "clock", "stove", "oven", "toaster", "fan", "blender",
    "vacuum", "mixer", "printer", "radio", "camera", "lantern", "candle",
    "wheelbarrow", "pushcart", "steamer", "harvester",
}

# Explicit, curated 10-year-old-friendly Foods, Fruits, Veggies, Baked Goods, Drinks, Flowers & Trees (N_FOOD!)
CURATED_FOOD_PLANT_NOUNS = (set(FOOD_PLANT_NOUNS) | ICONIC_MASS_FOODS | {
    "chocolate", "cauliflower", "wildflower", "bluebell", "lasagna", "croissant",
    "baguette", "strawberry", "blueberry", "raspberry", "blackberry", "cranberry",
    "watermelon", "pineapple", "grapefruit", "tangerine", "clementine", "avocado",
    "broccoli", "cucumber", "mushroom", "cabbage", "lettuce", "spinach", "pumpkin",
    "squash", "zucchini", "potato", "tomato", "carrot", "onion", "garlic", "celery",
    "pepper", "radish", "turnip", "beet", "bean", "pea", "peanut", "walnut",
    "almond", "chestnut", "hazelnut", "pecan", "cashew", "pistachio", "coconut",
    "acorn", "pinecone", "apple", "pear", "peach", "plum", "cherry", "apricot",
    "nectarine", "mango", "papaya", "banana", "lemon", "lime", "grape", "fig",
    "olive", "date", "raisin", "prune", "berry", "fruit", "pancake", "cupcake",
    "brownie", "muffin", "waffle", "cookie", "pretzel", "popcorn", "bagel",
    "biscuit", "scone", "noodle", "spaghetti", "macaroni", "sandwich", "burger",
    "hotdog", "taco", "burrito", "pizza", "pasta", "pie", "cake", "toast",
    "cracker", "chip", "crisps", "lollipop", "marshmallow", "caramel", "toffee",
    "fudge", "taffy", "candy", "jellybean", "gumdrop", "licorice", "pudding_no",
    "custard", "sundae", "milkshake", "lemonade", "smoothie", "cocoa", "tea",
    "coffee", "milk", "juice", "soda", "honey", "syrup", "jam", "jelly",
    "butter", "cheese", "bread", "rice", "corn", "soup", "stew", "salad",
    "oatmeal", "granola", "porridge", "cereal", "bacon", "ham", "steak",
    "sausage_no", "meatball", "nugget", "drumstick", "pickle", "relish",
    "ketchup", "mustard", "sauce", "gravy", "frosting_no", "icing_no",
    "sunflower", "daffodil", "dandelion", "buttercup", "lavender", "marigold",
    "tulip", "daisy", "lily", "poppy", "clover", "violet_no", "orchid", "peony",
    "pansy", "petunia", "begonia", "jasmine", "magnolia", "hibiscus", "azalea",
    "cactus", "fern", "ivy", "vine", "moss", "bush", "shrub", "hedge",
    "tree", "oak", "maple", "birch", "pine", "willow", "cedar", "spruce",
    "elm", "beech", "redwood", "sequoia", "palm", "cypress", "poplar",
    "sycamore", "hickory", "mahogany", "eucalyptus", "leaf", "petal", "blossom",
    "flower", "bud", "twig", "branch", "trunk", "bark", "root", "stem", "seed",
    "sprout", "bouquet", "wreath", "orchard", "garden_no", "meadow_no",
}) - {
    "hemlock", "tofu", "mocha", "latte", "thyme", "lotus", "guava", "slaw",
    "cumin", "soybean", "sorbet", "gyro", "pita", "patty", "saffron", "truffle",
    "bonsai", "flan", "laurel", "brie", "algae", "entree", "dogwood",
    "pudding_no", "sausage_no", "frosting_no", "icing_no", "violet_no",
    "garden_no", "meadow_no",
    # Non-food wooden/serving/event items that belong in N_OBJ, NOT N_FOOD!
    "shell", "plank", "firewood", "timber", "driftwood", "lumber", "platter",
    "ash", "cane", "picnic", "buffet", "feast", "banquet", "orchard", "log",
    "rush", "codfish", "flounder",
}

# Non-edible plants inside N_FOOD (allowed with taste/plant adjs? No — blocked from eating verbs in build_neural_tables!)
NON_EDIBLE_PLANTS = frozenset({
    "oak", "maple", "birch", "pine", "willow", "cedar", "spruce", "elm", "beech",
    "redwood", "sequoia", "palm", "cypress", "poplar", "sycamore", "hickory",
    "mahogany", "eucalyptus", "tree", "fern", "cactus", "ivy", "vine", "moss",
    "bush", "shrub", "hedge", "sunflower", "daffodil", "dandelion", "buttercup",
    "bluebell", "wildflower", "lavender", "marigold", "tulip", "daisy", "lily",
    "poppy", "clover", "orchid", "peony", "pansy", "petunia", "begonia",
    "jasmine", "magnolia", "hibiscus", "azalea", "flower", "blossom", "petal",
    "leaf", "bud", "twig", "branch", "trunk", "bark", "root", "stem", "seed",
    "sprout", "bouquet", "wreath", "acorn", "pinecone", "thistle", "heather",
    "crocus", "hyacinth", "iris", "zinnia", "dahlia", "primrose", "gardenia",
    "hydrangea", "wisteria", "baobab", "banyan", "aspen", "alder", "larch",
    "juniper", "yew", "holly", "mistletoe", "bramble", "briar", "reed",
    "bulrush", "cattail", "seaweed", "kelp", "lichen", "clover", "orchard",
})


@torch.no_grad()
def run_gpt2_4axis_noun_probes(words: list[str]) -> dict[str, dict[str, float]]:
    """Run fast, exact, batched 4-Axis GPT-2 diagnostic probes on all candidate concrete nouns.

    Caches output to `data/cache/norms/gpt2_noun_probes_v1_<hash>.npz` (~35-55s on CPU).
    """
    sig = hashlib.sha256(("\n".join(words)).encode("utf-8")).hexdigest()[:12]
    cache_path = NORMS_DIR / f"gpt2_noun_probes_v1_{sig}.npz"
    if cache_path.exists():
        print(f"Loading cached GPT-2 4-axis noun probes from {cache_path.name}...")
        data = np.load(cache_path)
        keys = list(data.files)
        return {w: {k: float(data[k][i]) for k in keys} for i, w in enumerate(words)}

    print(f"Running offline GPT-2 4-Axis noun prober on {len(words)} candidates...")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained("gpt2", local_files_only=True)
    model.eval()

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

    # Fast prefix-to-word exact log P(n | prefix) across all 4 axes!
    # Axis 1: Physical Drawability vs Abstract Concept
    vis_prefs = [
        "A vivid painting of the",
        "A colorful drawing of the",
        "A clear photograph of the",
    ]
    abs_prefs = [
        "An abstract concept of",
        "The legal definition of",
    ]
    # Axis 2: Countable ("A big {n}") vs Mass ("The big {n}" / "Some fresh {n}")
    cnt_prefs = ["A big", "A small"]
    the_prefs = ["The big", "The small"]
    # Axis 3: Multi-template Storybook Versatility (SVO object + Spatial landmark)
    obj_prefs = [
        "The fox found the",
        "The lantern beside the",
        "The owl watched the",
    ]
    # Axis 4: Food/Eating vs Force/Movement verification
    food_prefs = ["The bear ate the sweet", "The fox tasted the fresh"]
    force_prefs = ["The mighty", "Suddenly, the"]

    all_prefs = vis_prefs + abs_prefs + cnt_prefs + the_prefs + obj_prefs + food_prefs + force_prefs
    p_scores = score_prefix_to_words(all_prefs, words)

    off = 0
    vis_lp = p_scores[off : off + len(vis_prefs)].mean(axis=0); off += len(vis_prefs)
    abs_lp = p_scores[off : off + len(abs_prefs)].mean(axis=0); off += len(abs_prefs)
    cnt_lp = p_scores[off : off + len(cnt_prefs)].mean(axis=0); off += len(cnt_prefs)
    the_lp = p_scores[off : off + len(the_prefs)].mean(axis=0); off += len(the_prefs)
    obj_lp = p_scores[off : off + len(obj_prefs)].mean(axis=0); off += len(obj_prefs)
    food_lp = p_scores[off : off + len(food_prefs)].mean(axis=0); off += len(food_prefs)
    force_lp = p_scores[off : off + len(force_prefs)].mean(axis=0); off += len(force_prefs)

    vis_vs_abs = vis_lp - abs_lp
    cnt_vs_the = cnt_lp - the_lp
    food_vs_obj = food_lp - obj_lp

    arrays = {
        "vis_lp": vis_lp,
        "abs_lp": abs_lp,
        "vis_vs_abs": vis_vs_abs,
        "cnt_lp": cnt_lp,
        "the_lp": the_lp,
        "cnt_vs_the": cnt_vs_the,
        "obj_lp": obj_lp,
        "food_lp": food_lp,
        "food_vs_obj": food_vs_obj,
        "force_lp": force_lp,
    }
    np.savez_compressed(cache_path, **arrays)
    print(f"  GPT-2 4-Axis noun probes finished in {time.time() - t0:.1f}s -> cached at {cache_path.name}")
    return {w: {k: float(v[i]) for k, v in arrays.items()} for i, w in enumerate(words)}


def build_nouns_dataset() -> tuple[list[dict], dict[str, int]]:
    subtlex_uk = build_or_load_subtlex_uk()
    kuperman = load_kuperman_aoa()
    prevalence = load_brysbaert_prevalence_2019()
    brys = load_brysbaert(RAW_DIR / "brysbaert_concreteness.tsv")
    lancaster = load_lancaster()
    cmu = load_cmudict(RAW_DIR / "cmudict.dict")

    # Parse WordNet single-word nouns + exact 26 lexicographer supersenses!
    wn_noun_lex: dict[str, list[str]] = {}
    with zipfile.ZipFile(WN_ZIP) as zf:
        syn_lex: dict[str, str] = {}
        for line in zf.read("wordnet/data.noun").decode("utf-8").splitlines():
            if not line or line.startswith(" "):
                continue
            parts = line.split()
            syn_lex[parts[0]] = LEX_NAMES.get(int(parts[1]), parts[1])
        for line in zf.read("wordnet/index.noun").decode("utf-8").splitlines():
            if not line or line.startswith(" "):
                continue
            parts = line.split()
            w = parts[0].lower()
            if not ASCII_NOUN_RE.match(w):
                continue
            s_cnt = int(parts[2])
            wn_noun_lex[w] = [syn_lex.get(o, "") for o in parts[-s_cnt:]]

    # Load ALL other committed slots + ALL verified animals (bit-for-bit protected!)
    preps = (GEN_DIR / "prep.txt").read_text(encoding="utf-8").splitlines()
    adjs = (GEN_DIR / "adj.txt").read_text(encoding="utf-8").splitlines()
    verbs = (GEN_DIR / "verb.txt").read_text(encoding="utf-8").splitlines()
    verbs_intr = (GEN_DIR / "verb_intr.txt").read_text(encoding="utf-8").splitlines()
    v033_nouns = (GEN_DIR / "noun.txt").read_text(encoding="utf-8").splitlines()
    v033_idx = {w: i for i, w in enumerate(v033_nouns)}

    animals_all: set[str] = set()
    with (GEN_DIR / "animals_scored.tsv").open(encoding="utf-8") as af:
        hdr = af.readline().rstrip("\n").split("\t")
        iw = hdr.index("word")
        for line in af:
            cols = line.rstrip("\n").split("\t")
            if len(cols) > iw and cols[iw]:
                animals_all.add(cols[iw])
    locked_animals = v033_nouns[:345]

    locked_words: set[str] = set(preps) | set(adjs) | set(verbs) | set(verbs_intr) | set(locked_animals) | animals_all
    locked_prons: dict[str, str] = {}
    for sl, lst in [
        ("prep", preps),
        ("adj", adjs),
        ("verb", verbs),
        ("vi", verbs_intr),
        ("anim", locked_animals),
    ]:
        for w in lst:
            pr = cmu.get(w)
            if pr:
                for k in uk_rp_keys(pr):
                    locked_prons.setdefault(k, f"{sl}:{w}")

    # Legacy bans (including STAGE1_EXTRA_BAD_NOUNS!) minus explicitly rescued countable & storybook mass nouns!
    rescued_all = RESCUED_COUNTABLE_NOUNS | ALL_RESCUED_MASS_NOUNS | CURATED_FORCE_VEHICLE_NOUNS | CURATED_FOOD_PLANT_NOUNS
    effective_bans = (
        (EXTRA_NOUN_BLOCKLIST | VAGUE_OR_NONTHING_NOUNS | STAGE1_EXTRA_BAD_NOUNS | NOUN_HARD_BANS) - rescued_all
    ) | NOUN_HARD_BANS  # NOUN_HARD_BANS always wins (e.g. `hemlock`, `tee`, `lesion`, `clot`, `nudge`, `bite`!)

    def v033_block(i: int) -> str:
        if i < 345: return f"v033_anim#{i}"
        if i < 460: return f"v033_force#{i}"
        if i < 780: return f"v033_food#{i}"
        if i < 2200: return f"v033_t1#{i}"
        if i < 3600: return f"v033_t2#{i}"
        if i < 5200: return f"v033_t3#{i}"
        return f"v033_t4#{i}"

    # Candidate universe: WordNet nouns + Brysbaert nouns + curated pools
    universe = set(wn_noun_lex.keys()) | set(brys.keys()) | rescued_all | set(OBJECT_PRIORITY) | set(OCEAN_TECH_PRIORITY)

    rejected: dict[str, int] = {}
    def rej(r: str) -> None:
        rejected[r] = rejected.get(r, 0) + 1

    pre_cands: list[tuple[str, dict]] = []
    for w in sorted(universe):
        if w in locked_words:
            rej("locked_other_slot_or_animal")
            continue
        if w in effective_bans:
            rej("hard_or_legacy_ban")
            continue
        if not ASCII_NOUN_RE.match(w) or not is_valid_noun(w):
            rej("invalid_noun_orthography_or_safety")
            continue
        if is_role_noun(w) and w not in rescued_all:
            rej("role_noun")
            continue
        if any(sub in w for sub in BANNED_SUBSTRINGS) and w not in rescued_all:
            rej("banned_substring")
            continue
        pr = cmu.get(w)
        if pr:
            coll = next((locked_prons[k] for k in uk_rp_keys(pr) if k in locked_prons), None)
            if coll is not None:
                rej(f"homophone_{coll.split(':')[0]}")
                continue

        lexs = wn_noun_lex.get(w, [])
        lex0 = lexs[0] if lexs else ""
        lex_set = set(lexs)
        # Exclude any WordNet animal primary sense that escaped animals_scored.tsv
        if lex0 == "animal" and w not in rescued_all:
            rej("unlisted_animal")
            continue
        # Exclude pure person / body / non-concrete WordNet nouns unless explicitly exempted physical object!
        if w not in PHYSICAL_OBJECT_EXEMPTIONS and w not in rescued_all:
            if lex0 in ("person", "body"):
                rej(f"wn_{lex0}")
                continue
            if lex0 in BAD_NONCONC_LEX and not (lex_set & CONCRETE_LEX):
                rej(f"wn_nonconc_{lex0}")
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
        lanc_ext_p = max(lanc_vis, lanc_hap, lanc_aud, lanc_gust, lanc_olf)
        strict_pk = prev_pk if prev_pk is not None else (brys_pk if brys_pk is not None else (kup.get("aoa_pk") or 0.0))

        is_curated = w in rescued_all or w in PHYSICAL_OBJECT_EXEMPTIONS
        # Reject strongly non-noun surface POS (e.g. dominant verb/adj/adverb) unless curated
        if not is_curated and uk_dom_pos not in ("noun", "name", "") and brys_pos != "Noun":
            rej("non_noun_pos")
            continue

        # Must have real psycholinguistic concreteness/perceptual imagery!
        if not is_curated:
            if strict_pk < 0.78:
                rej("low_prevalence")
                continue
            # Strictly reject low-concreteness abstract nouns (even if Lancaster visual is high, like `danger`/`horror`!)
            if conc_m is not None and conc_m < 3.85:
                rej("low_concreteness")
                continue
            if conc_m is None and lanc_ext_p < 3.50:
                rej("no_concreteness_signal")
                continue
            # If WordNet primary sense is abstract/event/state/act/cognition, require ultra-high Brysbaert concreteness (>= 4.25)!
            if lex0 in BAD_NONCONC_LEX and lex0 not in ("communication", "possession", "group"):
                if conc_m is None or conc_m < 4.25:
                    rej(f"wn_lowconc_{lex0}")
                    continue
            # Require at least one concrete WordNet sense OR high Brysbaert concreteness (>= 4.25)
            if not (lex_set & CONCRETE_LEX) and (conc_m is None or conc_m < 4.25):
                rej("not_concrete_wn_or_brys")
                continue

        # Multi-signal 10-Year-Old Recognizability Rule (parallel to animals/verbs/adjs!)
        path_a = (
            (aoa is not None and aoa <= 9.8 and strict_pk >= 0.88 and (kids_cd >= 2 or us_zipf >= 2.3 or uk_zipf >= 2.3))
            or (aoa is not None and aoa <= 10.8 and kids_cd >= 8 and strict_pk >= 0.85)
        )
        path_b = (
            (kids_cd >= 10 and strict_pk >= 0.86 and (aoa is None or aoa <= 11.4))
            or (kids_cd >= 20 and strict_pk >= 0.82)
        )
        path_c = (
            strict_pk >= 0.94
            and (lanc_ext_p >= 3.45 or (conc_m is not None and conc_m >= 4.45))
            and (aoa is None or aoa <= 11.0)
            and (kids_freq >= 2 or us_zipf >= 2.4 or uk_zipf >= 2.4)
        )
        passes_10yo = path_a or path_b or path_c

        # Keep clean concrete core candidates (T1/T2/T3 up to ~5,500) to probe with GPT-2
        in_core_band = (
            passes_10yo
            or is_curated
            or (strict_pk >= 0.86 and (conc_m is not None and conc_m >= 3.75))
            or (w in v033_idx and v033_idx[w] < 5200)
        )
        if not in_core_band:
            rej("below_core_threshold")
            continue

        pre_cands.append((w, {
            "word": w,
            "v033_status": v033_block(v033_idx[w]) if w in v033_idx else "new_discovery",
            "passes_10yo": passes_10yo,
            "paths": "".join(["A" if path_a else "", "B" if path_b else "", "C" if path_c else ""]),
            "lex0": lex0,
            "has_conc_lex": bool(lex_set & CONCRETE_LEX),
            "prim_conc_lex": lex0 in CONCRETE_LEX,
            "is_mass": w in ALL_RESCUED_MASS_NOUNS,
            "is_curated": is_curated,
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
            "lanc_ext_p": lanc_ext_p,
            "in_cmu": w in cmu,
            "syl": syllable_count(w, cmu),
            "tricky": is_spelling_tricky(w),
            "is_ocean_tech": w in OCEAN_TECH_PRIORITY,
        }))

    print(f"Pre-filtered concrete noun candidates sent to GPT-2 4-Axis Prober: {len(pre_cands)}")
    gpt = run_gpt2_4axis_noun_probes([w for w, _ in pre_cands])

    # Classify into exact noun blocks: N_FORCE, N_FOOD, N_OBJ!
    rows: list[dict] = []
    for w, m in pre_cands:
        g = gpt[w]

        # GPT-2 Physical Drawability Gate on uncurated discoveries (catches sneaky abstract/event nouns!)
        if not m["is_curated"] and w not in PHYSICAL_OBJECT_EXEMPTIONS:
            if not m["prim_conc_lex"] and g["vis_vs_abs"] < -0.5:
                rej("abstract_gpt2")
                continue
            if g["vis_lp"] < -16.5 and not m["passes_10yo"]:
                rej("low_visual_fluency_gpt2")
                continue

        if w in CURATED_FORCE_VEHICLE_NOUNS:
            n_class = "N_FORCE"
        elif w in CURATED_FOOD_PLANT_NOUNS or (
            m["lex0"] in ("food", "plant")
            and w not in CURATED_FORCE_VEHICLE_NOUNS
            and w not in {"shell", "plank", "firewood", "timber", "driftwood", "lumber", "platter", "ash", "cane", "picnic", "buffet", "feast", "banquet", "orchard", "log", "rush", "codfish", "flounder", "snowball", "puffball", "cotton", "linen", "paper", "straw", "hay"}
            and (g["food_vs_obj"] >= 0.4 or m["lanc_gust"] >= 2.8)
        ):
            n_class = "N_FOOD"
        else:
            n_class = "N_OBJ"

        is_non_edible_plant = (n_class == "N_FOOD") and (w in NON_EDIBLE_PLANTS or (m["lex0"] == "plant" and m["lanc_gust"] < 1.8 and w not in ICONIC_MASS_FOODS))

        # Composite 10-Year-Old Storybook Concrete Noun Score!
        # Rewards: early AoA, CBBC/CBeebies exposure, >=95% prevalence, high Brysbaert Conc.M + low Conc.SD,
        # high Lancaster Visual/Haptic perceptual strength, 1-2 syllable crispness, GPT-2 visual drawability!
        eff_aoa = m["aoa"] if m["aoa"] is not None else (7.8 if m["kids_cd"] >= 15 else 10.6)
        aoa_pts = max(0.0, 12.8 - eff_aoa) * 3.1
        kids_pts = min(14.0, m["kids_zipf"] * 2.8) + min(12.0, math.log1p(m["kids_cd"]) * 2.3)
        prev_pts = (m["strict_pk"] - 0.78) * 30.0
        eff_conc = m["conc_m"] if m["conc_m"] is not None else (4.65 if m["is_curated"] else 4.10)
        eff_sd = m["conc_sd"] if m["conc_sd"] is not None else 0.70
        conc_pts = (eff_conc - 3.3) * 11.0 + max(-5.0, min(6.0, (0.95 - eff_sd) * 8.0))
        lanc_pts = (m["lanc_ext_p"] - 2.6) * 6.0 + (m["lanc_vis"] - 2.6) * 3.0 if m["lanc_ext_p"] > 0 else 2.5
        syl_pts = 8.0 if m["syl"] == 1 else (6.5 if m["syl"] == 2 else (2.5 if m["syl"] == 3 else -4.0))
        len_pen = max(0, len(w) - 9) * 1.4 + (7.5 if m["tricky"] else 0.0) + (0.0 if m["in_cmu"] else 4.0)
        vis_fluency_pts = max(-8.0, min(12.0, (g["vis_lp"] + 13.5) * 1.3 + min(5.0, g["vis_vs_abs"] * 1.4)))
        tier10_bonus = 22.0 if m["passes_10yo"] else -22.0
        lex_bonus = 6.0 if m["prim_conc_lex"] else (2.0 if (m["has_conc_lex"] or w in PHYSICAL_OBJECT_EXEMPTIONS) else -10.0)
        curated_bonus = 5.0 if m["is_curated"] else 0.0
        ocean_pen = -25.0 if m["is_ocean_tech"] else 0.0

        score = aoa_pts + kids_pts + prev_pts + conc_pts + lanc_pts + syl_pts + vis_fluency_pts + tier10_bonus + lex_bonus + curated_bonus + ocean_pen - len_pen

        rows.append({
            "word": w,
            "noun_class": n_class,
            "score": round(score, 2),
            "passes_10yo": 1 if m["passes_10yo"] else 0,
            "paths": m["paths"],
            "is_mass": 1 if m["is_mass"] else 0,
            "non_edible_plant": 1 if is_non_edible_plant else 0,
            "lex0": m["lex0"],
            "aoa": round(m["aoa"], 2) if m["aoa"] is not None else None,
            "kids_freq": m["kids_freq"],
            "kids_cd": m["kids_cd"],
            "cbbc_zipf": round(m["cbbc_zipf"], 2),
            "cbeebies_zipf": round(m["cbeebies_zipf"], 2),
            "prev_pk": round(m["prev_pk"], 3) if m["prev_pk"] is not None else None,
            "us_zipf": round(m["us_zipf"], 2),
            "uk_zipf": round(m["uk_zipf"], 2),
            "conc_m": round(m["conc_m"], 2) if m["conc_m"] is not None else None,
            "conc_sd": round(m["conc_sd"], 2) if m["conc_sd"] is not None else None,
            "lanc_vis": round(m["lanc_vis"], 2),
            "lanc_ext_p": round(m["lanc_ext_p"], 2),
            "gpt_vis_lp": round(g["vis_lp"], 2),
            "gpt_vis_vs_abs": round(g["vis_vs_abs"], 2),
            "gpt_cnt_vs_the": round(g["cnt_vs_the"], 2),
            "gpt_obj_lp": round(g["obj_lp"], 2),
            "in_cmu": 1 if m["in_cmu"] else 0,
            "syl": m["syl"],
            "v033_status": m["v033_status"],
        })

    cls_ord = {"N_FORCE": 0, "N_FOOD": 1, "N_OBJ": 2}
    rows.sort(key=lambda r: (cls_ord[r["noun_class"]], -r["score"], r["word"]))
    return rows, rejected


def main() -> None:
    t0 = time.time()
    rows, rejected = build_nouns_dataset()

    out_tsv = GEN_DIR / "nouns_scored.tsv"
    cols = [
        "rank", "word", "noun_class", "score", "passes_10yo", "paths",
        "is_mass", "non_edible_plant", "lex0", "aoa", "kids_freq", "kids_cd",
        "cbbc_zipf", "cbeebies_zipf", "prev_pk", "us_zipf", "uk_zipf",
        "conc_m", "conc_sd", "lanc_vis", "lanc_ext_p", "gpt_vis_lp",
        "gpt_vis_vs_abs", "gpt_cnt_vs_the", "gpt_obj_lp", "in_cmu", "syl",
        "v033_status",
    ]
    lines = ["\t".join(cols)]
    by_cls_rk: dict[str, int] = {}
    for r in rows:
        c = r["noun_class"]
        by_cls_rk[c] = by_cls_rk.get(c, 0) + 1
        vals = [str(by_cls_rk[c])] + ["" if r[k] is None else str(r[k]) for k in cols[1:]]
        lines.append("\t".join(vals))
    out_tsv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"\n=== 10-YEAR-OLD CONCRETE NOUN LEXICON AUDIT ({len(rows)} TOTAL in {time.time() - t0:.1f}s) ===")
    print("Rejection breakdown:", dict(sorted(rejected.items(), key=lambda x: -x[1])[:16]))
    for cls in ["N_FORCE", "N_FOOD", "N_OBJ"]:
        sub = [r for r in rows if r["noun_class"] == cls]
        n10 = sum(r["passes_10yo"] for r in sub)
        nmass = sum(r["is_mass"] for r in sub)
        print(f"  {cls:8s}: {len(sub):4d} total | {n10:4d} pass 10yo gate | {nmass:3d} mass nouns")

    for cls, show_n in [("N_FORCE", 130), ("N_FOOD", 40), ("N_OBJ", 40)]:
        sub = [r for r in rows if r["noun_class"] == cls]
        print(f"\n--- TOP {show_n} {cls} ---")
        for i, r in enumerate(sub[:show_n], 1):
            print(
                f"  #{i:3d} {r['word']:14s} | sc={r['score']:5.1f} | 10yo={r['passes_10yo']} m={r['is_mass']} | "
                f"AoA={str(r['aoa']):>5s} | cd={r['kids_cd']:4d} | vis={r['lanc_vis']:.2f} | lex={r['lex0']:10s} | {r['v033_status']}"
            )


if __name__ == "__main__":
    main()
