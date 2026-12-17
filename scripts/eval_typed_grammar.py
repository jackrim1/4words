"""Step 3 prototype: Run Option A (Zero-KB Typed Grammar) on the exact 1,000 Habited control grids
(<= 75 km) and compare side-by-side against the current live Habited phrases!
Does NOT modify any production files.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path("/Users/j/code/fourwords")
sys.path.insert(0, str(ROOT / "pipeline"))
from word_filters import is_valid_adj, is_valid_noun, load_cmudict
from word_scoring import (
    BANNED_POOR_ADJS,
    brevity_points,
    freq_points,
    known_points,
    load_brysbaert,
)

# ---------------------------------------------------------------------------
# 1. Stray / offensive / awkward words spotted during audit
# ---------------------------------------------------------------------------
STRICT_BAD_ADJS = {
    "panty", "pelvic", "racy", "teenage", "drunken", "gory", "skimpy", "chesty",
    "scabby", "gimpy", "horrid", "ghastly", "heathen", "afghan", "apache",
    "pagan", "godly", "holy", "chaste", "girly", "macho", "sicken", "relent",
    "hurtful", "porky", "wormy", "grubby", "weepy", "childish", "wimpy",
    "snide", "crummy", "screwy", "daft", "loopy", "kooky", "viral", "saline",
    "facial", "vice", "just", "left", "ahead", "outside", "nearby", "upward",
    "past", "mere", "prior", "dual", "mid", "hind", "lax", "iffy", "privy",
    "trite", "obtuse", "causal", "hooky", "tartar", "soy", "hula", "duplex",
    "fawn", "berry", "ocean", "roast", "cream", "psychic", "martial", "dire",
    "severe", "absurd", "absent", "faulty", "serial", "retail", "false",
    "possible", "similar", "different", "opposite", "amateur", "errant",
    "benign", "immune", "vocal", "spoken", "likely", "urgent", "valid",
    "correct", "utmost", "chosen", "random", "partial", "separate",
}

BANNED_NEW_NOUNS = {
    "hogtie", "negro", "redskin", "dike", "attacker", "cannibal", "peon",
    "melanoma", "cholera", "ailment", "hippie", "frat", "hiker", "boater",
    "techie", "weightlifter", "manufacturer", "buyer", "fellow", "slugger",
    "goner", "doodler", "canner", "kneader", "kneeler", "rescuer", "hitcher",
    "honker", "silencer", "lavatory", "bullfight", "sweetie", "yahoo",
    "outbox", "voicemail", "email", "webcast", "sublet", "promo", "swag",
    "midst", "safety", "advance", "slumber", "version", "remedy", "mirth",
    "edict", "lifetime", "feat", "hunch", "fad", "niche", "ovation", "excerpt",
    "ceremony", "science", "talent", "anatomy", "digest", "brawn", "limbo",
    "scripture", "quad", "area", "segment", "batch", "ounce", "perm", "cramp",
    "nudge", "hoot", "sprint", "hug", "stash", "wad", "dole", "fluke",
    "facedown", "closeup", "mockup", "shutout", "misfire", "slosh", "sprawl",
    "predawn", "downriver", "bleach", "smog", "grub", "bait", "psalm",
}

EXTRA_GOOD_UNIV_ADJS = [
    "ornate", "homemade", "stellar", "moonlit", "alpine", "gallant", "orderly",
    "distinct", "digital", "organic", "physical", "bluish", "gusty", "hilly",
    "frothy", "creaky", "filmy", "spiny", "patchy", "frugal", "tactful",
    "wishful", "soulful", "concise", "diverse", "positive", "frequent",
    "specific", "typical", "logical", "glam", "punchy", "tepid", "uneven",
    "watery", "unlit", "uncut", "unseen", "untold", "emerald", "cobalt",
    "indigo", "ivory", "coral", "crimson", "scarlet", "magenta", "ochre",
    "pewter", "silvery", "gilded", "starlit", "checkered", "striped",
    "spotted", "speckled", "dappled", "carved", "painted", "quilted",
    "knitted", "braided", "pleated", "domed", "arched", "curved", "tapered",
    "glossy", "matte", "velvety", "glassy", "brassy", "chalky", "woody",
    "foamy", "savory", "creamy", "juicy", "sugary", "buttery", "garlicky",
    "peppery", "tranquil", "jaunty", "dapper", "cozy", "timeless", "endless",
    "spotless", "flawless", "precious", "glorious", "charming", "striking",
    "glowing", "gleaming", "shining", "sparkling", "vibrant", "radiant",
    "luminous", "celestial", "ethereal", "whimsical", "jovial", "buoyant",
    "resilient", "steadfast", "stalwart", "intrepid", "dauntless", "gracious",
    "courteous", "generous", "curious", "patient", "devoted", "serene",
    "placid", "mellow", "rustic", "scenic", "idyllic", "pastoral", "verdant",
    "sylvan", "maritime", "nautical", "glacial", "boreal", "vernal",
    "autumnal", "nocturnal", "diurnal",
]

# ---------------------------------------------------------------------------
# 2. Adjective Semantic Classes
# ---------------------------------------------------------------------------
A_ANIMATE_ONLY = {
    "happy", "glad", "shy", "brave", "proud", "wise", "silly", "funny", "kind",
    "fond", "merry", "jolly", "awake", "asleep", "hungry", "thirsty",
    "sleepy", "drowsy", "alert", "lazy", "busy", "honest", "loyal", "faithful",
    "clever", "smart", "eager", "careful", "polite", "gentle", "goofy", "witty",
    "humble", "modest", "perky", "aware", "helpful", "joyful",
    "tame", "feisty", "agile", "social", "cheery", "crafty",
    "grateful", "friendly", "peppy", "hopeful", "nosy", "meek", "kindly",
    "sassy", "nimble", "naive", "bashful", "playful", "spry", "giddy",
    "healthy", "sneaky", "cheerful", "wary", "lucid", "tardy", "pesky",
    "heroic", "thankful", "avid", "mindful", "solemn", "gutsy", "candid",
    "shrewd", "thrifty", "hoarse", "content", "cuddly", "scrappy", "stoic",
    "sedate", "handsome", "fluent", "sincere", "chummy",
    "astute", "chatty", "brainy", "adept", "gleeful", "cheeky", "spunky",
    "artsy", "placid", "wry", "capable", "athletic", "blissful", "limber",
    "valiant", "stubborn", "thoughtful", "ardent", "prudent", "earnest",
    "innocent", "cordial", "rational", "creative", "frank", "able",
    "sure", "alive", "alone", "gruff", "brash", "idle", "hasty", "trusty",
    "wealthy", "grizzly", "horsey", "foxy", "beady", "lanky", "gangly",
    "stocky", "tubby", "puny", "itchy", "dreamy", "daring", "fearless",
    "alien", "romantic", "familiar", "thorough", "dapper", "handy", "keen",
    "gallant", "tactful", "wishful", "frugal", "jovial", "gracious",
    "courteous", "generous", "curious", "patient", "devoted", "intrepid",
    "dauntless", "stalwart", "steadfast", "resilient", "jaunty",
}

A_FOOD_ONLY = {
    "tasty", "yummy", "spicy", "salty", "tangy", "zesty", "minty", "fruity",
    "nutty", "cheesy", "crispy", "crunchy", "flaky", "crumbly", "chewy",
    "ripe", "toasty", "peachy", "crusty", "soupy", "fizzy", "bland",
    "edible", "hearty", "herbal", "savory", "creamy", "juicy", "sugary",
    "buttery", "garlicky", "peppery",
}

A_PLACE_WEATHER_ONLY = {
    "sunny", "rainy", "windy", "snowy", "foggy", "misty", "cloudy", "breezy",
    "stormy", "chilly", "frosty", "balmy", "humid", "arid", "wintry", "dewy",
    "hazy", "starry", "sunlit", "coastal", "arctic", "polar", "tropic",
    "tidal", "urban", "rural", "northern", "southern", "eastern", "western",
    "indoor", "outdoor", "scenic", "roomy", "vacant", "shady", "shadowy",
    "rocky", "sandy", "muddy", "mossy", "leafy", "grassy", "woodsy",
    "swampy", "weedy", "steep", "shallow", "vast", "fertile", "drafty",
    "choppy", "nippy", "local", "global", "central", "remote", "distant",
    "nightly", "eternal", "earthly", "worldly", "lunar", "solar", "cosmic",
    "afloat", "adrift", "sunken", "dormant", "alpine", "hilly", "gusty",
    "moonlit", "starlit", "glacial", "boreal", "maritime", "nautical",
    "pastoral", "idyllic", "verdant", "sylvan",
}

# ---------------------------------------------------------------------------
# 3. Verb Semantic Classes (Obj / Dyn / Sentient-only)
# ---------------------------------------------------------------------------
V_OBJ_REALLY_GOOD = {
    "held", "hid", "covered", "framed", "shaded", "matched", "mirrored",
    "sheltered", "enclosed", "contained", "blocked", "shielded", "guarded",
    "protected", "anchored", "linked", "joined", "paired", "connected",
    "bridged", "divided", "crossed", "sealed", "lined", "faced", "veiled",
    "cloaked", "wrapped", "draped", "outlined", "crowned", "topped",
    "shadowed", "masked", "concealed", "uncovered", "bounded", "circled",
    "banded", "meshed", "aligned", "centered", "spaced", "grouped",
    "attached", "affixed", "fastened", "secured", "wedged", "braced",
    "balanced", "lodged", "seated", "suspended", "sheathed", "padded",
    "coated", "plated", "glazed", "crusted", "hooked", "snagged", "caught",
    "warmed", "cooled", "chilled", "filled", "darkened", "dimmed",
    "softened", "sweetened", "tinted", "marked", "stamped", "branded",
    "shaped", "enriched", "enhanced", "adorned", "decorated", "trimmed",
    "dazzled", "impressed", "amused", "thrilled", "calmed", "soothed",
    "welcomed", "lured", "attracted", "revealed", "disclosed", "displayed",
    "pictured", "captured", "preserved", "kept", "muffled", "silenced",
    "roused", "combined", "merged", "fused", "united", "blended", "mixed",
    "parted", "tangled", "dangled", "tilted", "tipped", "toppled",
    "struck", "cracked", "broke", "shook", "rattled", "snapped",
    "dropped", "lifted", "raised", "lowered", "pushed", "pulled", "prodded",
    "thumped", "grazed", "brushed", "scuffed", "scraped", "chipped",
    "notched", "squeezed", "bounced", "rolled", "turned", "swung", "waved",
    "twirled", "rustled", "ruffled", "swished", "dried", "soaked", "drenched",
    "splashed", "spilled", "melted", "froze", "thawed", "drained", "blurred",
    "smudged", "warped", "crinkled", "wrinkled", "crumpled", "dampened",
    "diluted", "dissolved", "diffused", "dispersed", "scattered", "immersed",
    "submerged", "quenched", "ignited", "kindled", "powered", "carried",
    "brought", "gave", "lent", "added", "passed", "reached", "opened",
    "closed", "stalled", "stopped", "changed", "altered", "replaced",
    "renewed", "restored", "saved", "helped", "healed", "blessed",
    "spared", "uplifted", "refreshed", "revived", "released", "loosened",
    "tightened", "expanded", "widened", "enlarged", "shortened", "lessened",
    "doubled", "outgrew", "exceeded", "prolonged", "tempered", "modified",
    "adjusted", "refined", "strained", "deterred", "fended", "opposed",
    "defended", "relieved", "endowed", "isolated", "reopened", "reshaped",
    "unlocked", "unsealed", "beamed", "guided", "rang", "sank", "blew",
    "tore", "fed", "piled", "moved", "rotated", "pinned", "clamped",
    "slotted", "tethered", "knotted", "coiled", "curled", "looped",
    "clothed", "furnished", "equipped", "produced", "created", "made",
    "spotted", "starred", "warned", "tracked", "timed",
}

V_DYN_CLEAN = {
    "towed", "hauled", "dragged", "heaved", "hoisted", "cranked", "landed",
    "entered", "settled", "returned", "reversed", "flung", "tossed", "shoved",
    "yanked", "wrenched", "delivered", "sent", "shipped", "loaded", "unloaded",
    "emptied", "cleared", "churned", "stirred", "poured", "sprinkled",
    "spouted", "clipped", "etched", "engraved", "printed", "scanned",
    "logged", "clocked", "measured", "weighed", "mapped", "charted",
    "detected", "located", "sighted", "targeted", "uploaded", "reloaded",
    "dispensed", "uprooted", "subdued", "cornered", "pursued", "avoided",
    "overtook", "scaled", "paced", "paved", "fenced", "milled", "aired",
    "vented", "fanned", "steamed", "launched", "steered",
}

# ---------------------------------------------------------------------------
# 4. Noun Semantic Classes (Dynamic/Vehicles/Places/Nature & Food/Plant)
# ---------------------------------------------------------------------------
DYN_PLACE_NATURE_WORDS = {
    "car", "bus", "van", "cab", "jet", "ship", "boat", "raft", "sled", "tram",
    "taxi", "jeep", "tank", "bike", "cart", "plow", "truck", "train", "plane",
    "ferry", "yacht", "canoe", "kayak", "skiff", "barge", "sloop", "ketch",
    "wagon", "buggy", "coach", "coupe", "sedan", "moped", "vespa", "rover",
    "blimp", "glider", "rocket", "shuttle", "tractor", "trolley", "caboose",
    "scooter", "bicycle", "tricycle", "unicycle", "tandem", "chariot", "carriage",
    "sleigh", "toboggan", "dinghy", "rowboat", "sailboat", "schooner", "galleon",
    "catamaran", "gondola", "clipper", "frigate", "cruiser", "tugboat", "steamer",
    "tanker", "freighter", "lifeboat", "airship", "biplane", "chopper", "copter",
    "capsule", "satellite", "probe", "drone", "subway", "monorail", "tramway",
    "locomotive", "ambulance", "limo", "minivan", "pickup", "camper", "trailer",
    "caravan", "rickshaw", "bobsled", "bobsleigh", "snowplow", "forklift",
    "bulldozer", "backhoe", "crane", "derrick", "conveyor", "elevator", "escalator",
    "catapult", "trebuchet", "pendulum", "turbine", "engine", "motor", "dynamo",
    "piston", "rotor", "propeller", "windmill", "waterwheel", "generator",
    "furnace", "boiler", "kiln", "oven", "stove", "toaster", "blender", "mixer",
    "dryer", "washer", "vacuum", "mower", "trimmer", "chainsaw", "drill", "lathe",
    "press", "loom", "printer", "scanner", "camera", "projector", "radar", "sonar",
    "laser", "magnet", "compass", "clock", "watch", "timer", "alarm", "beacon",
    "lantern", "lamp", "torch", "candle", "lighthouse", "spotlight", "searchlight",
    "mirror", "prism", "lens", "telescope", "microscope", "periscope", "radio",
    "stereo", "speaker", "jukebox", "organ", "piano", "harp", "guitar", "violin",
    "cello", "flute", "trumpet", "horn", "bugle", "bell", "chime", "gong", "drum",
    "cymbal", "whistle", "siren", "megaphone", "microphone", "computer", "laptop",
    "server", "router", "robot", "android", "cyborg", "automaton",
    "sun", "moon", "star", "comet", "meteor", "planet", "nebula", "galaxy",
    "orbit", "eclipse", "aurora", "rainbow", "cloud", "breeze", "gust", "gale",
    "squall", "cyclone", "typhoon", "monsoon", "tornado", "twister", "whirlwind",
    "blizzard", "hailstorm", "snowdrift", "avalanche", "glacier", "iceberg",
    "floe", "river", "creek", "brook", "stream", "rapids", "cascade", "waterfall",
    "spring", "geyser", "fountain", "pond", "lake", "lagoon", "bay", "cove",
    "inlet", "fjord", "strait", "channel", "estuary", "delta", "harbor", "port",
    "pier", "dock", "wharf", "marina", "jetty", "quay", "reef", "atoll", "shoal",
    "wave", "swell", "surf", "tide", "riptide", "current", "eddy", "whirlpool",
    "beach", "shore", "coast", "coastline", "cliff", "bluff", "ridge", "crest",
    "peak", "summit", "crag", "mesa", "butte", "knoll", "hill", "mound", "dune",
    "slope", "valley", "vale", "glen", "dale", "dell", "gorge", "ravine", "chasm",
    "canyon", "gulch", "crater", "volcano", "cavern", "cave", "grotto", "hollow",
    "meadow", "field", "pasture", "prairie", "steppe", "savanna", "tundra",
    "plain", "heath", "moor", "marsh", "swamp", "bog", "fen", "bayou", "oasis",
    "desert", "jungle", "forest", "woods", "grove", "glade", "thicket", "orchard",
    "vineyard", "garden", "park", "lawn", "yard", "plaza", "square", "market",
    "bazaar", "arcade", "alley", "alleyway", "lane", "road", "street", "avenue",
    "highway", "freeway", "path", "trail", "track", "walkway", "sidewalk",
    "boardwalk", "bridge", "viaduct", "overpass", "tunnel", "arch", "archway",
    "gate", "gateway", "portal", "door", "doorway", "porch", "patio", "deck",
    "balcony", "veranda", "terrace", "gazebo", "pergola", "pavilion", "arbor",
    "trellis", "fence", "wall", "hedge", "ditch", "trench", "canal", "lock",
    "dam", "levee", "well", "cistern", "pool", "basin", "courtyard",
    "house", "home", "cabin", "cottage", "chalet", "villa", "manor", "mansion",
    "palace", "castle", "fort", "fortress", "citadel", "tower", "turret", "spire",
    "steeple", "belfry", "dome", "rotunda", "barn", "shed", "shack", "hut",
    "igloo", "yurt", "tent", "lodge", "inn", "hotel", "motel", "hostel", "resort",
    "ranch", "farm", "estate", "village", "town", "city", "hamlet",
    "station", "depot", "terminal", "airport", "hangar", "garage", "workshop",
    "studio", "gallery", "museum", "library", "school", "college", "campus",
    "academy", "hall", "theater", "cinema", "arena", "stadium", "rink", "gym",
    "bakery", "cafe", "bistro", "diner", "eatery", "deli", "kitchen", "pantry",
    "cellar", "attic", "loft", "room", "lobby", "foyer", "parlor", "lounge",
    "den", "study", "office", "shop", "store", "mart", "booth", "kiosk", "stall",
    "stand", "chapel", "abbey", "cloister", "greenhouse", "hothouse", "nursery",
    "kennel", "stable", "coop", "hive", "nest", "burrow", "lair",
    "island", "isle", "islet", "peninsula", "cape", "headland", "promontory",
    "horizon", "sunrise", "sunset", "dawn", "dusk", "twilight", "moonbeam",
    "sunbeam", "ray", "beam", "glow", "blaze", "flame", "spark", "ember",
    "boulder", "pebble", "stone", "rock", "crystal", "gem", "jewel", "diamond",
    "emerald", "sapphire", "opal", "pearl", "quartz", "agate", "topaz", "garnet",
    "sandstone", "limestone", "basalt", "obsidian", "sleet", "frost", "snow",
    "rain", "hail", "mist", "fog", "dew", "wind", "storm", "thunder", "lightning",
    "shipwreck", "mirage", "country", "county", "border", "frontier", "pueblo",
    "bunker", "outpost", "camp", "campsite", "base", "dockyard", "shipyard",
    "darkroom", "woodshop", "brewery", "winery", "dairy", "mill",
    "foundry", "forge", "smithy", "mine", "quarry", "goldmine",
}

FOOD_PLANT_WORDS = {
    "apple", "pear", "plum", "peach", "cherry", "mango", "papaya", "guava",
    "fig", "date", "banana", "lemon", "lime", "orange", "melon", "berry",
    "grape", "kiwi", "lychee", "quince", "apricot", "nectarine", "pineapple",
    "pomegranate", "persimmon", "kumquat", "tangerine", "grapefruit", "citron",
    "avocado", "olive", "coconut", "almond", "walnut", "pecan", "cashew",
    "peanut", "hazelnut", "chestnut", "pistachio", "acorn", "pinecone",
    "blueberry", "blackberry", "raspberry", "strawberry", "cranberry",
    "huckleberry", "mulberry", "gooseberry", "elderberry", "boysenberry",
    "cantaloupe", "honeydew", "watermelon", "raisin", "prune", "currant",
    "citrus", "pomelo", "clementine", "mandarin", "plantain", "durian",
    "tomato", "potato", "yam", "turnip", "radish", "carrot", "parsnip", "beet",
    "beetroot", "onion", "shallot", "garlic", "leek", "chive", "celery",
    "fennel", "broccoli", "cabbage", "lettuce", "spinach", "kale", "chard",
    "arugula", "endive", "artichoke", "asparagus", "pumpkin", "squash",
    "zucchini", "cucumber", "eggplant", "pepper", "chili", "jalapeno",
    "pimento", "okra", "pea", "bean", "lentil", "chickpea", "soybean",
    "corn", "cob", "maize", "mushroom", "truffle", "morel", "chanterelle",
    "shiitake", "portobello", "ginger", "turmeric", "cinnamon", "nutmeg",
    "clove", "cardamom", "cumin", "coriander", "paprika", "saffron",
    "vanilla", "anise", "basil", "thyme", "rosemary", "oregano", "sage",
    "mint", "parsley", "cilantro", "dill", "tarragon", "sorrel", "rhubarb",
    "jicama", "cassava", "taro", "rutabaga", "kohlrabi", "scallion", "sprout",
    "caper", "pickle", "gherkin", "canola", "millet", "barley", "oat", "rye",
    "spelt", "quinoa", "sesame", "poppy",
    "pie", "tart", "cake", "cupcake", "muffin", "scone", "biscuit", "cookie",
    "brownie", "blondie", "fudge", "toffee", "caramel", "taffy", "candy",
    "lollipop", "gumdrop", "jellybean", "licorice", "marshmallow", "praline",
    "nougat", "halva", "baklava", "strudel", "danish", "croissant", "brioche",
    "baguette", "ciabatta", "focaccia", "pretzel", "bagel", "roll", "bun",
    "loaf", "toast", "crouton", "cracker", "wafer", "waffle", "pancake",
    "crepe", "flapjack", "donut", "beignet", "churro", "eclair", "cannoli",
    "macaron", "meringue", "souffle", "mousse", "pudding", "custard", "flan",
    "tiramisu", "cheesecake", "shortcake", "poundcake", "fruitcake",
    "gingerbread", "shortbread", "cornbread", "flatbread", "naan", "pita",
    "tortilla", "taco", "burrito", "tamale", "enchilada", "quesadilla",
    "nacho", "salsa", "guacamole", "hummus", "falafel", "kebab", "gyro",
    "pizza", "calzone", "stromboli", "pasta", "noodle", "macaroni", "spaghetti",
    "lasagna", "ravioli", "gnocchi", "risotto", "paella", "pilaf", "biryani",
    "curry", "ramen", "udon", "pho", "dumpling", "wonton", "gyoza", "sushi",
    "sashimi", "tempura", "teriyaki", "tofu", "miso", "kimchi", "quiche",
    "omelet", "frittata", "salad", "slaw", "coleslaw", "sandwich", "burger",
    "hotdog", "sub", "hoagie", "panini", "wrap", "chowder", "bisque", "broth",
    "gumbo", "jambalaya", "goulash", "casserole", "potpie", "meatloaf",
    "meatball", "cutlet", "schnitzel", "sausage", "salami", "pepperoni",
    "bologna", "pastrami", "prosciutto", "steak", "roast", "chop", "rib",
    "brisket", "jerky", "patty", "nugget", "wing", "drumstick", "fillet",
    "kipper", "anchovy", "sardine", "caviar", "cheddar", "brie", "gouda",
    "swiss", "feta", "ricotta", "parmesan", "mozzarella", "provolone",
    "gorgonzola", "camembert", "fondue", "yogurt", "kefir", "sorbet", "gelato",
    "sherbet", "sundae", "parfait", "milkshake", "smoothie", "latte", "mocha",
    "espresso", "cappuccino", "cocoa", "cider", "lemonade", "limeade", "punch",
    "nectar", "chai", "matcha", "oatmeal", "porridge", "granola", "muesli",
    "cereal", "grits", "polenta", "couscous", "popcorn", "chip", "crisp",
    "pastry", "cobbler", "crumble", "compote", "chutney", "relish", "pesto",
    "aioli", "mayo", "mustard", "ketchup", "vinegar", "margarine", "frosting",
    "icing", "glaze", "ganache", "butterscotch", "marzipan", "fondant",
    "meal", "feast", "banquet", "picnic", "lunch", "dinner", "supper",
    "breakfast", "brunch", "snack", "treat", "morsel", "tidbit", "bite",
    "smorgasbord", "buffet", "platter", "entree", "dessert", "appetizer",
    "tree", "oak", "elm", "ash", "yew", "fir", "pine", "cedar", "spruce",
    "maple", "birch", "beech", "alder", "aspen", "poplar", "willow", "linden",
    "hickory", "sycamore", "cypress", "redwood", "sequoia", "baobab", "banyan",
    "palm", "mangrove", "eucalyptus", "acacia", "juniper", "hemlock", "larch",
    "laurel", "holly", "hawthorn", "dogwood", "magnolia", "bonsai", "bamboo",
    "cane", "reed", "rush", "sedge", "fern", "bracken", "moss", "lichen",
    "kelp", "seaweed", "algae", "ivy", "vine", "creeper", "brier", "bramble",
    "thorn", "thistle", "nettle", "clover", "shamrock", "dandelion", "buttercup",
    "daisy", "tulip", "daffodil", "crocus", "hyacinth", "iris", "lily", "lotus",
    "orchid", "peony", "rose", "marigold", "sunflower", "zinnia", "dahlia",
    "begonia", "petunia", "pansy", "violet", "primrose", "bluebell", "snowdrop",
    "foxglove", "snapdragon", "lavender", "jasmine", "camellia", "hibiscus",
    "azalea", "gardenia", "hydrangea", "wisteria", "lilac", "heather",
    "honeysuckle", "aster", "cosmos", "salvia", "verbena", "geranium",
    "carnation", "freesia", "gladiolus", "anemone", "clematis", "poinsettia",
    "cactus", "succulent", "aloe", "agave", "yucca", "shrub", "bush",
    "sapling", "seedling", "bud", "bloom", "blossom", "petal", "leaf", "frond",
    "twig", "branch", "bough", "limb", "trunk", "stump", "root", "bulb",
    "tuber", "seed", "pod", "husk", "shell", "nut", "kernel", "grain", "sheaf",
    "stalk", "cornstalk", "stem", "bouquet", "garland", "wreath", "corsage",
    "balsam", "mimosa", "sumac", "teak", "mahogany", "ebony", "sandalwood",
    "rosewood", "driftwood", "firewood", "timber", "lumber", "log", "plank",
}


def feistel_permute(x: int, domain: int, bits: int, key: int) -> int:
    half_l = bits // 2
    half_r = bits - half_l
    mask_l = (1 << half_l) - 1
    mask_r = (1 << half_r) - 1

    def rf(r: int, rnd: int) -> int:
        z = (r ^ (key + rnd * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        z = z ^ (z >> 31)
        return z & mask_l

    cur = x
    while True:
        L = (cur >> half_r) & mask_l
        R = cur & mask_r
        for rnd in range(4):
            nL = R & mask_l
            nR = (L ^ rf(R, rnd)) & mask_r
            L, R = nL, nR
        cur = (L << half_r) | R
        if cur < domain:
            return cur


def unpack_typed(
    idx: int,
    n_anim: list[str],
    n_dyn: list[str],
    n_food: list[str],
    n_obj: list[str],
    v_obj: list[str],
    v_dyn: list[str],
    v_sent: list[str],
    a_univ: list[str],
    a_anim: list[str],
    a_food: list[str],
    a_place: list[str],
) -> tuple[str, str, str, str, str, str]:
    NA, ND, NF, NO = len(n_anim), len(n_dyn), len(n_food), len(n_obj)
    VO, VD, VS = len(v_obj), len(v_dyn), len(v_sent)
    AU, AA, AF, AP = len(a_univ), len(a_anim), len(a_food), len(a_place)

    all_n = n_anim + n_dyn + n_food + n_obj
    all_v = v_obj + v_dyn + v_sent
    N_ALL = len(all_n)
    V_ALL = len(all_v)

    P2_FULL = N_ALL * AU + NA * AA + NF * AF + ND * AP
    P2_EXCL = [
        P2_FULL - (AU + AA),
        P2_FULL - (AU + AP),
        P2_FULL - (AU + AF),
        P2_FULL - AU,
    ]
    boxes = [
        ("Anim", 0, NA, V_ALL, P2_EXCL[0]),
        ("Dyn",  NA, ND, VO + VD, P2_EXCL[1]),
        ("Food", NA + ND, NF, VO, P2_EXCL[2]),
        ("Obj",  NA + ND + NF, NO, VO, P2_EXCL[3]),
    ]

    rem = idx
    for cls_name, n_off, n_cnt, v_cnt, p2_cnt in boxes:
        box_size = n_cnt * v_cnt * p2_cnt
        if rem < box_size:
            p1_local = rem // p2_cnt
            p2_local = rem % p2_cnt
            n1_local = p1_local // v_cnt
            v_idx = p1_local % v_cnt
            n1_idx = n_off + n1_local

            s0 = AU * (N_ALL - 1)
            if p2_local < s0:
                a_i = p2_local // (N_ALL - 1)
                n2_i = p2_local % (N_ALL - 1)
                if n2_i >= n1_idx:
                    n2_i += 1
                return all_n[n1_idx], all_v[v_idx], a_univ[a_i], all_n[n2_i], cls_name, "Univ"
            p2_local -= s0

            na_eff = NA - (1 if cls_name == "Anim" else 0)
            s1 = AA * na_eff
            if p2_local < s1:
                a_i = p2_local // na_eff
                n2_l = p2_local % na_eff
                if cls_name == "Anim" and n2_l >= n1_local:
                    n2_l += 1
                return all_n[n1_idx], all_v[v_idx], a_anim[a_i], n_anim[n2_l], cls_name, "Anim"
            p2_local -= s1

            nf_eff = NF - (1 if cls_name == "Food" else 0)
            s2 = AF * nf_eff
            if p2_local < s2:
                a_i = p2_local // nf_eff
                n2_l = p2_local % nf_eff
                if cls_name == "Food" and n2_l >= n1_local:
                    n2_l += 1
                return all_n[n1_idx], all_v[v_idx], a_food[a_i], n_food[n2_l], cls_name, "Food"
            p2_local -= s2

            nd_eff = ND - (1 if cls_name == "Dyn" else 0)
            a_i = p2_local // nd_eff
            n2_l = p2_local % nd_eff
            if cls_name == "Dyn" and n2_l >= n1_local:
                n2_l += 1
            return all_n[n1_idx], all_v[v_idx], a_place[a_i], n_dyn[n2_l], cls_name, "Place"
        rem -= box_size
    raise ValueError("Out of range")


def main() -> None:
    brys = load_brysbaert(ROOT / "data/raw/brysbaert_concreteness.tsv")
    cmu = load_cmudict(ROOT / "data/raw/cmudict.dict")

    raw_adjs = (ROOT / "data/generated/adj.txt").read_text().splitlines()
    raw_verbs = (ROOT / "data/generated/verb.txt").read_text().splitlines()
    raw_nouns = (ROOT / "data/generated/noun.txt").read_text().splitlines()
    animals_file = set((ROOT / "data/generated/animals.txt").read_text().splitlines())

    # 1. Clean 800-word Adjective list
    base_adjs = [a for a in raw_adjs if a not in STRICT_BAD_ADJS]
    adj_set = set(base_adjs)
    verb_set = set(raw_verbs)
    noun_set = set(raw_nouns)
    extras = []
    for w in EXTRA_GOOD_UNIV_ADJS:
        if w not in adj_set and w not in verb_set and w not in noun_set and is_valid_adj(w):
            extras.append(w)
            adj_set.add(w)
    if len(base_adjs) + len(extras) < 800:
        cands = []
        for w, d in brys.items():
            if d["pos"] != "Adjective":
                continue
            if w in adj_set or w in verb_set or w in noun_set or w in BANNED_POOR_ADJS or w in STRICT_BAD_ADJS:
                continue
            if not is_valid_adj(w) or d["pk"] < 0.90 or len(w) > 9:
                continue
            if w.startswith("un") or w.endswith(("ish", "esque", "less")):
                continue
            sc = freq_points(d["freq"]) + known_points(d["pk"]) + brevity_points(w, cmu)
            cands.append((sc, w))
        cands.sort(reverse=True)
        for _, w in cands:
            if len(base_adjs) + len(extras) >= 800:
                break
            extras.append(w)
            adj_set.add(w)

    all_clean_adjs = base_adjs + extras
    a_anim = [a for a in all_clean_adjs if a in A_ANIMATE_ONLY]
    a_food = [a for a in all_clean_adjs if a in A_FOOD_ONLY and a not in A_ANIMATE_ONLY]
    a_place = [a for a in all_clean_adjs if a in A_PLACE_WEATHER_ONLY and a not in A_ANIMATE_ONLY and a not in A_FOOD_ONLY]
    used_a = set(a_anim) | set(a_food) | set(a_place)
    a_univ = [a for a in all_clean_adjs if a not in used_a]

    # 2. Strict Verb classes (600 verbs)
    v_obj = [v for v in raw_verbs if v in V_OBJ_REALLY_GOOD]
    v_dyn = [v for v in raw_verbs if v in V_DYN_CLEAN and v not in set(v_obj)]
    v_sent = [v for v in raw_verbs if v not in set(v_obj) and v not in set(v_dyn)]

    # 3. Clean Habited Nouns
    clean_nouns = [n for n in raw_nouns if n not in BANNED_NEW_NOUNS]
    forbidden = adj_set | verb_set
    extra_animals = sorted(
        [a for a in animals_file if a not in set(raw_nouns) and a not in forbidden and is_valid_noun(a) and len(a) <= 9],
        key=lambda w: (len(w), w),
    )[:140]

    EXTRA_ANIM = animals_file | {
        "puppy", "kitten", "mare", "colt", "foal", "mutt", "hound", "bunny",
        "fowl", "hen", "rooster", "ram", "ewe", "sow", "boar", "buck", "doe",
        "stag", "bull", "calf", "heifer", "steer", "ox", "pony", "bronco",
        "mustang", "stallion", "gelding", "filly", "mule", "donkey", "burro",
        "dog", "cat", "pig", "cow", "rat", "bat", "fox", "duck", "snake",
        "wolf", "frog", "hawk", "goat", "crane", "worm", "bee", "mouse",
        "shark", "swan", "sheep", "ape", "toad", "crab", "elk", "owl",
        "goose", "lion", "dove", "ant", "crow", "tiger", "clam", "moose",
        "hog", "slug", "mole", "eagle", "tuna", "robin", "monkey", "skunk",
        "wasp", "trout", "moth", "rabbit", "shrimp", "turkey", "turtle",
        "cod", "snail", "squid", "camel", "dragon", "unicorn", "phoenix",
        "griffin", "pegasus", "kraken", "yeti", "mermaid", "centaur",
        "mammoth", "meerkat", "alligator", "chinchilla", "salamander",
        "earthworm", "snowbird", "marlin", "bird", "fish", "bug", "pet",
        "beast", "animal", "creature", "duckling", "gosling", "piglet",
        "lamb", "cub", "pup", "joey", "owlet", "eaglet", "corgi", "poodle",
        "beagle", "terrier", "collie", "bulldog", "retriever", "spaniel",
        "pug", "dachshund", "greyhound", "mastiff", "tabby", "calico",
    }

    hab_pool = clean_nouns[:4860] + [a for a in extra_animals if a not in set(clean_nouns[:4860])]
    n_anim = [w for w in hab_pool if w in EXTRA_ANIM]
    used_n = set(n_anim)
    n_dyn = [w for w in hab_pool if w not in used_n and w in DYN_PLACE_NATURE_WORDS]
    used_n |= set(n_dyn)
    n_food = [w for w in hab_pool if w not in used_n and w in FOOD_PLANT_WORDS]
    used_n |= set(n_food)
    n_obj = [w for w in hab_pool if w not in used_n]

    NA, ND, NF, NO = len(n_anim), len(n_dyn), len(n_food), len(n_obj)
    VO, VD, VS = len(v_obj), len(v_dyn), len(v_sent)
    AU, AA, AF, AP = len(a_univ), len(a_anim), len(a_food), len(a_place)
    N_ALL = NA + ND + NF + NO
    V_ALL = VO + VD + VS
    P2_FULL = N_ALL * AU + NA * AA + NF * AF + ND * AP
    TOTAL_HAB = (
        NA * V_ALL * (P2_FULL - AU - AA)
        + ND * (VO + VD) * (P2_FULL - AU - AP)
        + NF * VO * (P2_FULL - AU - AF)
        + NO * VO * (P2_FULL - AU)
    )
    TARGET = 3_684_358_589_440

    print("=== TYPED GRAMMAR PROTOTYPE SUMMARY ===")
    print(f"Adjs ({AU+AA+AF+AP}): Univ={AU}, Anim={AA}, Food={AF}, Place={AP}")
    print(f"Verbs ({V_ALL}): Obj={VO}, Dyn={VD}, Sentient-only={VS}")
    print(f"Nouns ({N_ALL}): Anim={NA}, Dyn/Place={ND}, Food/Plant={NF}, Obj={NO}")
    print(f"Habited Capacity: {TOTAL_HAB:,} ({TOTAL_HAB/1e12:.3f}T) vs Target {TARGET:,} ({TARGET/1e12:.3f}T) -> margin {(TOTAL_HAB-TARGET)/1e9:+.1f}B")
    if TOTAL_HAB < TARGET:
        print("NOTE: Below target! Exiting before sampling.")
        return

    node_code = r"""
    import fs from 'node:fs';
    import { FourWordsCodec } from './src/core/codec.js';
    import { TierMask } from './src/core/mask.js';
    const ctrl = JSON.parse(fs.readFileSync('data/eval/control_group.json', 'utf8'));
    const mask = new TierMask(fs.readFileSync('data/generated/tier_mask.bin'));
    const adjs = fs.readFileSync('data/generated/adj.txt', 'utf8').trim().split('\n');
    const verbs = fs.readFileSync('data/generated/verb.txt', 'utf8').trim().split('\n');
    const nouns = fs.readFileSync('data/generated/noun.txt', 'utf8').trim().split('\n');
    const codec = new FourWordsCodec({ mask, adjs, verbs, nouns });
    const out = [];
    for (const g of ctrl.land) {
      const r = codec.encodeGridId(g.gridId, false);
      if (r.tier === 1) {
        out.push({ lat: g.lat, lon: g.lon, tierIdx: r.tierLocalIdx.toString(), live: r.phrase });
      }
    }
    console.log(JSON.stringify(out));
    """
    res = subprocess.run(
        ["node", "--input-type=module", "-e", node_code],
        cwd=str(ROOT), capture_output=True, text=True, check=True,
    )
    hab_samples = json.loads(res.stdout)
    print(f"\nHabited control grids (Tier 1 <= 75 km): {len(hab_samples)}")

    typed_phrases = []
    cls_counts: dict[str, int] = {}
    p2_counts: dict[str, int] = {}
    for s in hab_samples:
        t_idx = int(s["tierIdx"])
        perm = feistel_permute(t_idx, TOTAL_HAB, 42, 0x51A7F3C9B2E4810D)
        n1, v, a, n2, c1, c2 = unpack_typed(
            perm, n_anim, n_dyn, n_food, n_obj,
            v_obj, v_dyn, v_sent,
            a_univ, a_anim, a_food, a_place,
        )
        typed_phrases.append((s["live"], f"{n1} {v} {a} {n2}", c1, c2))
        cls_counts[c1] = cls_counts.get(c1, 0) + 1
        p2_counts[c2] = p2_counts.get(c2, 0) + 1

    print("Subject class mix:", {k: f"{v/len(hab_samples)*100:.1f}%" for k, v in cls_counts.items()})
    print("Pair 2 class mix :", {k: f"{v/len(hab_samples)*100:.1f}%" for k, v in p2_counts.items()})

    sent_set = set(v_sent)
    anim_set = set(n_anim)
    a_anim_set = set(a_anim)
    a_food_set = set(a_food)
    food_set = set(n_food)

    def stats(phrases: list[str], label: str) -> None:
        words_all = [p.split() for p in phrases]
        avg_len = sum(len(w) for ws in words_all for w in ws) / (4 * len(words_all))
        all_le8 = sum(1 for ws in words_all if all(len(w) <= 8 for w in ws)) / len(words_all) * 100
        all_le7 = sum(1 for ws in words_all if all(len(w) <= 7 for w in ws)) / len(words_all) * 100
        inanim_sent = sum(1 for ws in words_all if ws[0] not in anim_set and ws[1] in sent_set) / len(words_all) * 100
        adj_anim_cl = sum(1 for ws in words_all if ws[2] in a_anim_set and ws[3] not in anim_set) / len(words_all) * 100
        adj_food_cl = sum(1 for ws in words_all if ws[2] in a_food_set and ws[3] not in food_set) / len(words_all) * 100
        print(
            f"  {label:16s} | avgLen={avg_len:.2f} | all<=8={all_le8:4.1f}% | all<=7={all_le7:4.1f}% | "
            f"Inanim+SentVerb={inanim_sent:4.1f}% | AnimAdj+Inanim={adj_anim_cl:4.1f}% | FoodAdj+NonFood={adj_food_cl:4.1f}%"
        )

    print("\n=== QUALITY & SEMANTIC CLASH METRICS (same Habited grids) ===")
    stats([x[0] for x in typed_phrases], "LIVE (current)")
    stats([x[1] for x in typed_phrases], "OPTION A (Typed)")

    print("\n=== 40 SIDE-BY-SIDE EXAMPLES (SAME EXACT 4m HABITED GRIDS) ===")
    print(f"{'#':>2}  {'LIVE (current)':38s}  {'OPTION A (Typed Grammar)':38s}  {'Tags'}")
    print("-" * 98)
    for i in range(40):
        live, typed, c1, c2 = typed_phrases[i]
        print(f"{i+1:2d}  {live:38s}  {typed:38s}  [{c1}/{c2}]")


if __name__ == "__main__":
    main()
