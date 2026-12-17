"""Step 1b-iii: Assemble data/generated/noun.txt (500 animals + 4,200 objects + 3,800 ocean/tech = 8,500)."""

from __future__ import annotations

import csv
import random
from pathlib import Path

from word_filters import (
    deduplicate_phonetic,
    is_valid_noun,
    load_cmudict,
)
from word_scoring import (
    VAGUE_OR_NONTHING_NOUNS,
    brevity_points,
    freq_points,
    is_role_noun,
    known_points,
    load_brysbaert,
)
from semantic_classes import (
    EXTRA_ANIMATE_NOUNS,
    FOOD_PLANT_NOUNS,
    N_ANIM_COUNT,
    N_FOOD_COUNT,
    N_HAB_COUNT,
    N_OTHER_COUNT,
)

ROOT = Path(__file__).resolve().parent.parent
BRYSBAERT = ROOT / "data/raw/brysbaert_concreteness.tsv"
CMU = ROOT / "data/raw/cmudict.dict"
WEB2 = Path("/usr/share/dict/web2")
ADJ_FILE = ROOT / "data/generated/adj.txt"
VERB_FILE = ROOT / "data/generated/verb.txt"
ANIMALS_FILE = ROOT / "data/generated/animals.txt"
OUT = ROOT / "data/generated/noun.txt"

# Spec examples & prime everyday concrete objects (guaranteed in Noun[500..4699])
OBJECT_PRIORITY = [
    "teapot", "trombone", "anvil", "kayak", "compass", "lantern", "tractor",
    "espresso", "kettle", "mug", "teacup", "saucer", "pitcher", "carafe",
    "goblet", "chalice", "tumbler", "flask", "thermos", "canteen", "jug",
    "jar", "bottle", "decanter", "cruet", "bowl", "platter", "tray",
    "plate", "dish", "skillet", "griddle", "wok", "cauldron", "colander",
    "strainer", "sieve", "grater", "whisk", "ladle", "spatula", "spoon",
    "fork", "chopstick", "tongs", "scoop", "funnel", "mortar", "pestle",
    "toaster", "blender", "mixer", "oven", "stove", "hearth", "chimney",
    "umbrella", "parasol", "raincoat", "poncho", "scarf", "mitten", "glove",
    "bonnet", "beret", "fedora", "sombrero", "helmet", "apron", "smock",
    "jacket", "coat", "parka", "sweater", "cardigan", "vest", "tunic",
    "cloak", "cape", "shawl", "sash", "belt", "buckle", "button",
    "zipper", "boot", "sandal", "slipper", "clog", "moccasin", "sneaker",
    "backpack", "satchel", "knapsack", "suitcase", "trunk", "hamper", "basket",
    "crate", "barrel", "keg", "bucket", "pail", "tub", "basin",
    "trough", "cistern", "vase", "planter", "flowerpot", "wheelbarrow", "trowel",
    "spade", "shovel", "rake", "hoe", "wateringcan", "hosepipe", "sprinkler",
    "violin", "cello", "viola", "harp", "lute", "banjo", "mandolin",
    "ukulele", "guitar", "sitar", "zither", "piano", "organ", "accordion",
    "harmonica", "flute", "piccolo", "oboe", "clarinet", "bassoon", "saxophone",
    "trumpet", "cornet", "bugle", "tuba", "horn", "cymbal", "gong",
    "tambourine", "marimba", "xylophone", "timpani", "metronome", "easel", "palette",
    "paintbrush", "crayon", "pastel", "charcoal", "sketchbook", "notebook", "journal",
    "almanac", "atlas", "globe", "map", "scroll", "quill", "inkwell",
    "bookmark", "envelope", "postcard", "stamp", "parcel", "ribbon", "twine",
    "yarn", "spool", "bobbin", "thimble", "loom", "shuttle", "spindle",
    "cushion", "pillow", "blanket", "quilt", "hammock", "mattress", "cradle",
    "chair", "stool", "bench", "sofa", "settee", "armchair", "rocker",
    "table", "desk", "bureau", "cabinet", "cupboard", "bookcase", "shelf",
    "wardrobe", "dresser", "mirror", "clock", "sundial", "hourglass", "watch",
    "locket", "brooch", "bracelet", "necklace", "pendant", "tiara", "crown",
    "lamp", "candle", "taper", "torch", "beacon", "lighthouse", "windmill",
    "waterwheel", "bridge", "archway", "pergola", "gazebo", "pavilion", "greenhouse",
    "cabin", "chalet", "igloo", "yurt", "tent", "teepee", "wagon",
    "carriage", "chariot", "sled", "sleigh", "toboggan", "scooter", "tricycle",
    "unicycle", "tandem", "trolley", "tram", "caboose", "locomotive", "ferry",
    "barge", "canoe", "skiff", "dinghy", "rowboat", "sailboat", "schooner",
    "galleon", "catamaran", "gondola", "raft", "buoy", "anchor", "rudder",
    "oar", "paddle", "sail", "mast", "pulley", "winch", "lever",
    "gear", "cog", "wheel", "axle", "hubcap", "pedal", "handlebar",
    "telescope", "microscope", "prism", "lens", "kaleidoscope", "periscope", "binoculars",
    "camera", "tripod", "projector", "radio", "gramophone", "phonograph", "jukebox",
    "typewriter", "abacus", "ruler", "caliper", "plumbbob", "chisel", "mallet",
    "hammer", "wrench", "spanner", "pliers", "clamp", "vise", "sawhorse",
    "workbench", "bellows", "furnace", "kiln", "crucible", "tongs", "magnet",
    "battery", "bulb", "switch", "socket", "dial", "gauge", "barometer",
    "thermometer", "weathervane", "windsock", "kite", "pinwheel", "balloon", "blimp",
    "zepplin", "glider", "biplane", "parachute", "rocket", "satellite", "capsule",
    "acorn", "pinecone", "chestnut", "walnut", "hazelnut", "pecan", "almond",
    "coconut", "apple", "pear", "quince", "plum", "peach", "apricot",
    "nectarine", "cherry", "mango", "papaya", "guava", "fig", "date",
    "banana", "pineapple", "pomegranate", "persimmon", "lychee", "kumquat", "tangerine",
    "grapefruit", "lemon", "lime", "citron", "avocado", "olive", "tomato",
    "potato", "turnip", "radish", "carrot", "parsnip", "beetroot", "onion",
    "shallot", "garlic", "leek", "celery", "fennel", "broccoli", "cabbage",
    "lettuce", "spinach", "artichoke", "asparagus", "pumpkin", "squash", "zucchini",
    "cucumber", "eggplant", "pepper", "mushroom", "truffle", "morel", "chanterelle",
    "pretzel", "bagel", "croissant", "brioche", "muffin", "scone", "biscuit",
    "waffle", "pancake", "crepe", "dumpling", "ravioli", "noodle", "macaroni",
    "spaghetti", "pizza", "quiche", "tart", "pie", "strudel", "cupcake",
    "brownie", "macaron", "eclair", "cannoli", "churro", "tiramisu", "pudding",
    "custard", "sorbet", "gelato", "sundae", "lollipop", "toffee", "caramel",
    "marshmallow", "gingerbread", "shortbread", "oatmeal", "granola", "porridge",
    "daffodil", "tulip", "crocus", "hyacinth", "iris", "lily", "lotus",
    "orchid", "peony", "poppy", "daisy", "marigold", "sunflower", "zinnia",
    "dahlia", "begonia", "petunia", "pansy", "violet", "primrose", "bluebell",
    "buttercup", "clover", "dandelion", "thistle", "heather", "lavender", "jasmine",
    "camellia", "magnolia", "hibiscus", "azalea", "gardenia", "hydrangea", "wisteria",
    "fern", "bonsai", "cactus", "succulent", "bamboo", "willow", "birch",
    "maple", "oak", "elm", "beech", "cedar", "spruce", "cypress",
    "redwood", "sequoia", "baobab", "banyan", "cypress", "palm", "olive",
    "pebble", "boulder", "cobble", "crystal", "geode", "fossil", "amber",
    "quartz", "agate", "jasper", "opal", "onyx", "topaz", "garnet",
    "jade", "pearl", "seashell", "scallop", "conch", "sandcastle", "driftwood",
]

# Spec examples & ocean/technical/nautical/geological nouns (guaranteed in Noun[4700..8499])
OCEAN_TECH_PRIORITY = [
    "sextant", "moraine", "binnacle", "feldspar", "astrolabe", "batholith",
    "capstan", "bollard", "cleat", "halyard", "shackle", "thimble",
    "windlass", "davit", "hawser", "spinnaker", "jibboom", "bowsprit",
    "gunwale", "transom", "keelson", "scupper", "tiller", "skeg",
    "chock", "fairlead", "grommet", "turnbuckle", "cathead", "bitt",
    "belaypin", "marlinspike", "fid", "oakum", "tarpaulin", "oilskin",
    "chronometer", "clinometer", "anemometer", "hygrometer", "planimeter", "theodolite",
    "alidade", "gnomon", "orrery", "armillary", "quadrant", "octant",
    "plumbline", "bathyscaphe", "hydrophone", "sonobuoy", "pelorus", "taffrail",
    "ratline", "shroud", "stay", "yardarm", "gaff", "boom",
    "mizzen", "foremast", "topmast", "crowfoot", "deadeye", "lanyard",
    "esker", "drumlin", "kame", "cirque", "arete", "tarn",
    "nunatak", "serac", "crevasse", "firn", "scree", "talus",
    "regolith", "breccia", "gabbro", "basalt", "rhyolite", "andesite",
    "diorite", "syenite", "pegmatite", "porphyry", "hornfels", "phyllite",
    "schist", "gneiss", "migmatite", "quartzite", "dolomite", "travertine",
    "tufa", "oolite", "marl", "loess", "alluvium", "colluvium",
    "laterite", "bauxite", "kaolin", "bentonite", "zeolite", "calcite",
    "fluorite", "barite", "gypsum", "halite", "pyrite", "galena",
    "malachite", "azurite", "hematite", "magnetite", "ilmenite", "rutile",
    "zircon", "beryl", "spinel", "corundum", "olivine", "pyroxene",
    "amphibole", "muscovite", "biotite", "chlorite", "talc", "graphite",
    "sphene", "apatite", "monazite", "cassiterite", "wolframite", "scheelite",
    "cinnabar", "stibnite", "realgar", "orpiment", "chrysocolla", "rhodonite",
    "rhodochrosite", "smithsonite", "cerussite", "anglesite", "wulfenite", "vanadinite",
    "atoll", "seamount", "guyot", "abyssal", "shoal", "sandbar",
    "spit", "tombolo", "estuary", "ria", "fjord", "sound",
    "strait", "channel", "inlet", "cove", "bight", "bayou",
    "slough", "oxbow", "meander", "levee", "delta", "alluvial",
]

# Abstract / mass / medical / human / noisy suffixes or substrings to exclude
ABSTRACT_SUFFIXES = (
    "tion", "sion", "ment", "ness", "ity", "ism", "ist", "ance", "ence",
    "ship", "hood", "logy", "graphy", "metry", "cracy", "phobia", "mania",
    "ectomy", "itis", "osis", "pathy", "icide", "ology", "nomy",
    "man", "woman", "person", "folk", "boy", "girl", "lord", "lady",
    "opsy", "rrhea", "rhea", "algia", "emia", "oma", "uria", "itis",
)

BANNED_SUBSTRINGS = (
    "shit", "fuck", "cunt", "cock", "dick", "piss", "slut", "whore",
    "bitch", "turd", "crap", "fart", "porn", "rape", "nude", "penis",
    "vagina", "anus", "rectal", "genital", "sperm", "semen", "scrot",
    "testic", "nipple", "breast", "boob", "butt", "crotch", "pubic",
    "blood", "corpse", "murder", "kill", "death", "dead", "grave",
    "coffin", "weapon", "pistol", "rifle", "gun", "bomb", "knife",
    "sword", "dagger", "poison", "venom", "toxic", "vomit", "poop",
    "urine", "feces", "mucus", "phlegm", "diarr", "gonorr", "syphil",
    "herpes", "chlamyd", "cancer", "tumor", "ulcer", "lepro", "malar",
    "choler", "typhoid", "rabies", "sepsis", "anthrax", "ebola",
    "measle", "mumps", "smallpox", "hernia", "biopsy", "autopsy",
    "nazi", "fascis", "terror", "jihad", "slave", "prison", "jail",
    "brothel", "stripper", "hooker", "prostit", "pimp", "drug", "heroin",
    "cocain", "opium", "cannab", "mariju", "nicotin", "tobac", "cigar",
    "vodka", "whisk", "bourbon", "scotch", "brandy", "cognac", "tequil",
    "martini", "sangria", "amaretto", "liqueur", "schnapps", "absinth",
    "beer", "booze", "liquor", "wine", "champagn", "prosecco", "merlot",
    "sherry", "vermouth", "mezcal", "moonshine", "contraband", "paparazzi",
    "investigat", "striker", "assassin", "terrorist", "criminal",
)

EXTRA_NOUN_BLOCKLIST = {
    # Mass/abstract nouns called out in Section 3.1 + common non-concrete nouns
    "water", "justice", "music", "air", "time", "life", "love", "hate",
    "fear", "hope", "luck", "fate", "soul", "mind", "idea", "fact",
    "news", "info", "data", "code", "math", "help", "work", "play",
    "rest", "sleep", "dream", "night", "day", "week", "month", "year",
    "hour", "minute", "second", "moment", "today", "tomorrow", "future",
    "past", "truth", "lie", "word", "name", "voice", "sound", "noise",
    "light", "dark", "heat", "cold", "fire", "smoke", "steam", "dust",
    "dirt", "mud", "sand", "snow", "rain", "hail", "wind", "storm",
    "fog", "mist", "cloud", "sky", "space", "earth", "world", "land",
    "sea", "ocean", "oil", "gas", "fuel", "coal", "salt", "sugar",
    "flour", "rice", "corn", "wheat", "milk", "cream", "butter", "cheese",
    "bread", "meat", "beef", "pork", "veal", "lamb", "ham", "bacon",
    "soup", "stew", "sauce", "gravy", "jam", "jelly", "honey", "syrup",
    "tea", "coffee", "juice", "soda", "cola", "money", "cash", "gold",
    "silver", "iron", "steel", "lead", "tin", "zinc", "wood", "paper",
    "cloth", "wool", "silk", "cotton", "linen", "leather", "rubber", "plastic",
    "cement", "chalk", "clay", "paint", "ink", "glue", "wax", "soap",
    "ice", "frost", "dew", "ash", "soot", "rust", "mold", "moss",
    "grass", "hay", "straw", "fur", "hair", "wool", "skin", "bone",
    "blood", "sweat", "tear", "spit", "snot", "pus", "bile", "urine",
    "feces", "dung", "manure", "trash", "junk", "rubbish", "garbage", "waste",
    "litter", "debris", "rubble", "gravel", "shale", "slate", "marble", "granite",
    # Brands, proper-ish, countries, religions, months, days
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
    "ipad", "iphone", "cadillac", "toyota", "honda", "ford", "chevy",
    "google", "apple", "amazon", "pepsi", "coke", "nike", "adidas",
    "jesus", "christ", "allah", "buddha", "bible", "koran", "torah",
    "church", "mosque", "temple", "shrine", "altar", "cross", "crucifix",
    "hell", "heaven", "satan", "devil", "angel", "god", "lord",
    "nazi", "fascist", "commie", "rebel", "terror", "jihad", "crusade",
    "prison", "jail", "cell", "gallows", "morgue", "hearse", "cemetery",
    "asylum", "clinic", "hospital", "hospice", "er", "icu", "morgue",
    "bar", "pub", "tavern", "saloon", "casino", "brothel", "stripclub",
    "bra", "panty", "thong", "garter", "corset", "lingerie", "boxer",
    "brief", "diaper", "tampon", "pad", "condom", "dildo", "vibrator",
    "bong", "joint", "blunt", "spliff", "roach", "pipe", "needle",
    "syringe", "pill", "tablet", "capsule", "powder", "crack", "smack",
    "meth", "weed", "pot", "hash", "hashish", "opium", "heroin", "cocaine",
    "barbedwire", "bedsheet", "cellphone", "firehydrant", "firetruck",
    "nailbrush", "pitbull", "alarmclock", "beachball", "breadstick",
    "dancefloor", "beefburger", "coathanger", "fencepost", "fishingpole",
    "phonebook", "pooltable", "racecar", "sandworm", "wineshop",
    "mapleleaf", "cattail", "chickpea", "clownfish",
    # Extra non-object / human / medical / awkward nouns caught in inspection
    "mum", "mom", "dad", "papa", "mama", "caterer", "retina", "dogfight",
    "laxative", "salve", "piece", "blowhole", "stuff", "thing", "object",
    "item", "part", "bit", "lot", "kind", "sort", "type", "form",
    "shape", "size", "side", "edge", "end", "top", "bottom", "front",
    "back", "middle", "center", "half", "quarter", "pair", "couple",
    "dozen", "bunch", "group", "set", "list", "line", "row", "spot",
    "mark", "dot", "hole", "gap", "crack", "dent", "scratch", "stain",
    "smear", "blob", "lump", "chunk", "slice", "crumb", "drop", "splash",
    # Abstract / mass / non-visual / leftover-role nouns caught during A/B testing
    "yoga", "audio", "company", "personnel", "melody", "siesta", "sideline",
    "memorabilia", "helium", "borough", "poultry", "signage", "flop",
    "sparkle", "antarctic", "bedchamber", "paycheck", "tango", "rainfall",
    "suitor", "ref", "coordinator", "wordsmith", "commentator", "remover",
    "currency", "serenade", "hem", "petrol", "tsunami",
}
# Keep "apple" (iconic concrete fruit, not just a brand)
EXTRA_NOUN_BLOCKLIST.discard("apple")


def is_clean_noun_candidate(w: str, forbidden: set[str]) -> bool:
    if w in forbidden or w in EXTRA_NOUN_BLOCKLIST:
        return False
    if not is_valid_noun(w):
        return False
    if w not in OBJECT_PRIORITY and w not in OCEAN_TECH_PRIORITY:
        if w.endswith(ABSTRACT_SUFFIXES):
            return False
        if any(sub in w for sub in BANNED_SUBSTRINGS):
            return False
    return True


def main() -> None:
    """Option 2 Symmetric Concrete Pure Merit Builder:
      - Top 4,700 highest-scoring short, familiar, animate & concrete physical nouns -> Land [0..4699]
      - Next 3,800 highest-scoring real Brysbaert English nouns -> Ocean [4700..8499]
      - Zero archaic /usr/share/dict/web2 gibberish!
    """
    cmu = load_cmudict(CMU)
    brys = load_brysbaert(BRYSBAERT)
    adj_set = set(ADJ_FILE.read_text(encoding="utf-8").splitlines())
    verb_set = set(VERB_FILE.read_text(encoding="utf-8").splitlines())
    animals = set(ANIMALS_FILE.read_text(encoding="utf-8").splitlines())
    obj_pri = set(OBJECT_PRIORITY)
    ocean_tech = set(OCEAN_TECH_PRIORITY)

    forbidden = adj_set | verb_set
    banned = EXTRA_NOUN_BLOCKLIST | VAGUE_OR_NONTHING_NOUNS

    def score_noun(w: str, d: dict) -> float:
        fp = freq_points(d["freq"]) * 0.95
        kp = known_points(d["pk"]) * 0.95
        bp = brevity_points(w, cmu)
        conc_pts = max(0.0, (d["conc"] - 2.0) / 3.0) * 24.0
        pos_pts = 8.0 if d["pos"] == "Noun" else -8.0

        bonus = 0.0
        # Short, well-known animate creatures score highest (dog, cat, fox, owl, otter, parrot...)
        if w in animals:
            if len(w) <= 7 and d["pk"] >= 0.92 and d["freq"] >= 10:
                bonus += 18.0
            elif len(w) <= 8 and d["pk"] >= 0.88:
                bonus += 10.0

        # Simple everyday physical objects score strongly (cup, hat, boat, lamp, teapot...)
        if w in obj_pri:
            if len(w) <= 7 and d["pk"] >= 0.92 and d["freq"] >= 10:
                bonus += 12.0
            elif len(w) <= 8 and d["pk"] >= 0.88:
                bonus += 6.0

        # Formal / technical / architectural / abstract words score low -> Ocean
        if w in ocean_tech:
            bonus -= 14.0
        if w.endswith((
            "tion", "sion", "ment", "ness", "ity", "ance", "ence", "ism",
            "ship", "hood", "logy", "cracy", "ware", "yard", "house", "room",
            "work", "land", "scape", "graph", "meter", "scope", "phone", "front",
        )) and len(w) >= 8:
            bonus -= 22.0
        if d["conc"] < 3.4:
            bonus -= 14.0

        return fp + kp + bp + conc_pts + pos_pts + bonus

    scored: list[tuple[float, str]] = []
    for w, d in brys.items():
        if w in forbidden or w in banned or is_role_noun(w) or not is_valid_noun(w):
            continue
        is_curated = (w in animals or w in obj_pri) and d["pk"] >= 0.85
        if is_curated:
            d_eff = {**d, "pos": "Noun"}
            scored.append((score_noun(w, d_eff), w))
        elif d["pos"] == "Noun" and d["pk"] >= 0.72:
            scored.append((score_noun(w, d), w))
        elif d["pos"] == "#N/A" and d["conc"] >= 3.85 and d["pk"] >= 0.88:
            scored.append((score_noun(w, d) - 10.0, w))

    scored.sort(key=lambda x: (-x[0], x[1]))
    all_kept, all_dropped = deduplicate_phonetic([w for _, w in scored], cmu)
    assert len(all_kept) >= 8500, f"Only {len(all_kept)} clean Brysbaert nouns; need 8500"

    # Partition into exact Light Option A semantic blocks (preserving merit order inside each block!):
    # [0..349] Animate creatures (350), [350..689] Food/Plants (340), [690..4249] Objects (3560), [4250..8499] T2 (4250)
    anim_set = animals | EXTRA_ANIMATE_NOUNS
    top_8500 = all_kept[:8500]
    n_anim_all = [w for w in top_8500 if w in anim_set]
    n_anim = n_anim_all[:N_ANIM_COUNT]
    anim_used = set(n_anim)

    n_food_all = [w for w in top_8500 if w not in anim_used and w in FOOD_PLANT_NOUNS]
    n_food = n_food_all[:N_FOOD_COUNT]
    food_used = set(n_food)

    rem_pool = [w for w in top_8500 if w not in anim_used and w not in food_used]
    n_other = rem_pool[:N_OTHER_COUNT]
    n_t2 = rem_pool[N_OTHER_COUNT:]

    assert len(n_anim) == N_ANIM_COUNT, f"Expected {N_ANIM_COUNT} anim nouns, got {len(n_anim)}"
    assert len(n_food) == N_FOOD_COUNT, f"Expected {N_FOOD_COUNT} food nouns, got {len(n_food)}"
    assert len(n_other) == N_OTHER_COUNT, f"Expected {N_OTHER_COUNT} other hab nouns, got {len(n_other)}"
    assert len(n_t2) == 8500 - N_HAB_COUNT, f"Expected {8500 - N_HAB_COUNT} T2 nouns, got {len(n_t2)}"

    final_8500 = n_anim + n_food + n_other + n_t2
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(final_8500) + "\n", encoding="utf-8")

    print(f"Wrote {len(final_8500)} typed merit-scored nouns to {OUT} (Anim={len(n_anim)}, Food={len(n_food)}, Other={len(n_other)}, T2={len(n_t2)}, homophones dropped={len(all_dropped)})")
    print(f"Top 15 Anim : {n_anim[:15]}")
    print(f"Top 15 Food : {n_food[:15]}")
    print(f"Top 15 Other: {n_other[:15]}")
    print(f"Bot 10 Hab  : {n_other[-10:]}")
    print(f"Bot 10 T2   : {n_t2[-10:]}")


if __name__ == "__main__":
    main()
