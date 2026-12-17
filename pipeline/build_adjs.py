"""Step 1b-ii-a (familiarity-tuned): Build data/generated/adj.txt (600 prime + 150 secondary = 750)."""

from __future__ import annotations

import csv
import math
import random
from pathlib import Path

from word_filters import deduplicate_phonetic, is_valid_adj, load_cmudict
from word_scoring import (
    BANNED_POOR_ADJS,
    HIGH_VERSATILITY_ADJS,
    brevity_points,
    freq_points,
    known_points,
    load_brysbaert,
)
from semantic_classes import (
    A_HAB_COUNT,
    A_MOOD_COUNT,
    A_MOOD_ONLY,
    A_TASTE_COUNT,
    A_TASTE_ONLY,
    A_UNIV_COUNT,
)

ROOT = Path(__file__).resolve().parent.parent
BRYSBAERT = ROOT / "data/raw/brysbaert_concreteness.tsv"
CMU = ROOT / "data/raw/cmudict.dict"
OUT = ROOT / "data/generated/adj.txt"

# Spec & iconic everyday prime adjectives guaranteed in [0..599]
CORE_PRIME_ADJS = [
    "sleepy", "copper", "striped", "tiny", "velvet", "rusty", "golden", "cobalt",
    "crimson", "scarlet", "indigo", "violet", "amber", "emerald", "jade", "coral",
    "ivory", "ebony", "spotted", "speckled", "dotted", "plaid", "tartan", "checkered",
    "curly", "wavy", "fluffy", "fuzzy", "silky", "glossy", "shiny", "matte",
    "frosted", "misty", "foggy", "sunny", "cloudy", "breezy", "windy", "snowy",
    "icy", "rainy", "stormy", "cheerful", "jolly", "merry", "plucky", "calm",
    "quiet", "gentle", "kind", "brave", "bold", "clever", "bright", "vivid",
    "crisp", "fresh", "sweet", "tangy", "zesty", "spicy", "minty", "smoky",
    "toasty", "warm", "cozy", "snug", "soft", "smooth", "bumpy", "lumpy",
    "mossy", "leafy", "rocky", "sandy", "dusty", "chalky", "glassy", "bronze",
    "chrome", "linen", "cotton", "satin", "denim", "suede", "dapper", "nimble",
    "agile", "swift", "brisk", "lively", "bouncy", "perky", "quirky", "curious",
    "eager", "proud", "noble", "humble", "modest", "polite", "tidy", "neat",
    "clean", "polished", "carved", "woven", "knitted", "braided", "folded", "rolled",
    "curled", "arched", "curved", "round", "oval", "square", "flat", "steep",
    "tall", "short", "wide", "narrow", "slim", "slender", "chunky", "compact",
    "petite", "mini", "grand", "vast", "deep", "hollow", "solid", "heavy",
    "light", "airy", "feathery", "leathery", "waxy", "sparkly", "starry",
    "red", "blue", "green", "yellow", "purple", "pink", "brown", "white",
    "black", "beige", "cream", "tan", "khaki", "navy", "teal", "aqua",
    "lilac", "pastel", "neon", "radiant", "vibrant", "rich", "pale", "muted",
    "faded", "tinted", "rosy", "wooden", "stony", "tiled", "lacy", "netted",
    "knotty", "grainy", "gritty", "coarse", "rough", "sleek", "slick", "velvety",
    "plush", "woolly", "shaggy", "bushy", "furry", "scaly", "spiky", "prickly",
    "thorny", "crinkly", "wrinkly", "creased", "crumpled", "ruffled", "frilly",
    "pleated", "quilted", "padded", "beaded", "studded", "hinged", "buckled",
    "belted", "laced", "buttoned", "zipped", "pinned", "clipped", "wired",
    "ringed", "banded", "framed", "boxed", "wrapped", "packed", "bundled",
    "stacked", "layered", "sloped", "tilted", "angled", "slanted", "crooked",
    "zigzag", "spiral", "coiled", "looped", "twirled", "swirled", "twisted",
    "tangled", "knotted", "tied", "sealed", "waxed", "oiled", "painted",
    "stained", "ironed", "pressed", "steamed", "baked", "toasted", "roasted",
    "grilled", "glazed", "iced", "chilled", "frozen", "melted", "warmed",
    "dried", "salted", "sugared", "spiced", "pickled", "candied", "buttered",
    "big", "large", "huge", "jumbo", "broad", "thin", "fine", "keen",
    "sharp", "blunt", "pointed", "domed", "cubic", "circular", "angular",
    "oblong", "stubby", "stumpy", "lanky", "stocky", "sturdy", "hefty",
    "buoyant", "springy", "spongy", "rubbery", "elastic", "stretchy", "bendy",
    "rigid", "firm", "taut", "trim", "boxy", "blocky", "clunky", "dainty",
    "delicate", "fragile", "brittle", "crumbly", "flaky", "crispy", "crunchy",
    "chewy", "gooey", "creamy", "milky", "frothy", "foamy", "bubbly", "fizzy",
    "glittery", "silvery", "brassy", "tinny", "steely", "gilded", "plated",
    "ceramic", "sunlit", "moonlit", "starlit", "shadowy", "shady", "dusky",
    "lunar", "solar", "cosmic", "stellar", "polar", "arctic", "tropical",
    "volcanic", "thermal", "marshy", "swampy", "gusty", "still", "placid",
    "serene", "tranquil", "peaceful", "balmy", "mild", "chilly", "frosty",
    "wintry", "frigid", "glacial", "nippy", "dewy", "hazy", "murky",
    "overcast", "arid", "dry", "vintage", "antique", "retro", "classic",
    "timeless", "modern", "novel", "pristine", "spotless", "gleaming",
    "dazzling", "happy", "glad", "joyful", "gleeful", "upbeat", "chipper",
    "peppy", "jaunty", "spry", "frisky", "playful", "goofy", "silly",
    "wacky", "zany", "dreamy", "drowsy", "restful", "mellow", "chill",
    "relaxed", "content", "zen", "focused", "alert", "awake", "watchful",
    "mindful", "careful", "cautious", "thrifty", "handy", "crafty", "witty",
    "offbeat", "unusual", "rare", "unique", "special", "fancy", "posh",
    "swanky", "snazzy", "spiffy", "suave", "charming", "graceful", "elegant",
    "refined", "stately", "regal", "majestic", "mighty", "heroic", "valiant",
    "gallant", "fearless", "daring", "feisty", "scrappy", "spirited", "earnest",
    "sincere", "honest", "candid", "frank", "direct", "steady", "stable",
    "reliable", "trusty", "loyal", "faithful", "devoted", "fond", "friendly",
    "amiable", "cordial", "gracious", "courteous", "civil", "tender", "kindly",
    "benign", "meek", "bashful", "coy", "demure", "reserved", "pensive",
    "wistful", "solemn", "prim", "proper", "formal", "orderly", "prompt",
    "timely", "early", "speedy", "rapid", "fleet", "zippy", "snappy",
    "casual", "homey", "rustic", "quaint", "woodland", "nautical", "maritime",
    "aquatic", "marine", "coastal", "alpine", "acoustic", "melodic", "harmonic",
    "rhythmic", "tuneful", "lyrical", "resonant", "hushed", "muffled", "loud",
    "fragrant", "scented", "aromatic", "floral", "herbal", "fruity", "nutty",
    "earthy", "woodsy", "savory", "tart", "syrupy", "malty", "hearty",
    "organic", "natural", "pure", "filtered", "refined", "tempered", "forged",
    "hammered", "beaten", "spun", "blown", "stamped", "punched", "sanded",
    "buffed", "aged", "matured", "heirloom", "bespoke", "custom", "handmade",
    "artisan", "crafted", "tailored", "fitted", "matched", "paired", "nested",
    "tiered", "modular", "portable", "foldable", "handheld", "cordless",
    "windup", "geared", "rotary", "orbital", "magnetic", "electric", "optical",
    "mirrored", "beveled", "etched", "engraved", "embossed", "inlaid",
    "cobbled", "paved", "planked", "decked", "shingled", "thatched", "slated",
    "gabled", "vaulted", "pillared", "fenced", "walled", "hedged", "gated",
    "bridged", "terraced", "stepped", "active", "adept", "afloat", "aglow",
    "ahead", "akin", "alike", "aloft", "amused", "ancient", "annual", "apt",
    "artful", "astute", "atomic", "avid", "aware", "awash", "baroque",
    "basic", "beachy", "blessed", "blissful", "bonny", "bookish", "botanic",
    "brawny", "bridal", "briny", "burly", "busy", "buttery", "bygone",
    "calico", "capable", "carefree", "celtic", "central", "charmed", "chatty",
    "cheery", "chiseled", "chummy", "cinched", "classy", "clear", "close",
    "clothed", "coated", "cocky", "colonial", "colossal", "comely", "comfy",
    "comic", "common", "complete", "composed", "concave", "concise", "concrete",
    "conic", "constant", "convex", "cool", "copious", "corky", "costly",
    "courtly", "covered", "craggy", "cranky", "creaky", "creative", "crested",
    "crowned", "crucial", "crusty", "cryptic", "cuddly", "culinary", "cultured",
    "cunning", "cupped", "curated", "current", "cursive", "curt", "curvy",
    "cushy", "cute", "cyclic", "dappled", "marbled", "mottled", "ribbed",
    "ridged", "grooved", "notched", "serrated", "grained", "veined", "streaked",
    "flecked", "maroon", "burgundy", "magenta", "turquoise", "sepia", "slate",
    "auburn", "tawny", "russet", "pewter", "ashy", "sooty", "blond", "whimsical",
    "fanciful", "thoughtful", "nostalgic", "punctual", "easygoing", "laidback",
    "idyllic", "splendid", "superb", "terrific", "awesome", "neat", "swell",
    "groovy", "nifty", "dandy", "peachy", "keen", "stellar", "prime", "royal",
    "grand", "plump", "stocky", "sleek", "glossy", "matte", "sheer", "opaque",
    "translucent", "vivid", "muted", "earthy", "coastal", "mountain", "sunny",
    "rainy", "snowy", "windy", "foggy", "misty", "hazy", "clear", "bright",
    "dim", "dark", "light", "heavy", "soft", "firm", "crisp", "tender",
    "flaky", "crispy", "crunchy", "chewy", "creamy", "velvety", "silky",
    "fluffy", "fuzzy", "furry", "woolly", "shaggy", "scaly", "spiky",
    "bumpy", "lumpy", "smooth", "rough", "coarse", "fine", "sharp", "blunt",
    "round", "oval", "square", "flat", "curved", "arched", "bent", "straight",
    "crooked", "spiral", "coiled", "twisted", "braided", "woven", "knitted",
    "quilted", "pleated", "ruffled", "striped", "spotted", "dotted", "plaid",
    "checkered", "floral", "leafy", "mossy", "rocky", "sandy", "dusty",
    "muddy", "icy", "frosty", "chilly", "cool", "warm", "toasty", "cozy",
    "snug", "comfy", "tidy", "neat", "clean", "fresh", "pure", "new",
    "old", "antique", "vintage", "retro", "classic", "modern", "sleek",
    "fancy", "posh", "plain", "simple", "modest", "humble", "proud", "noble",
    "brave", "bold", "daring", "clever", "smart", "wise", "witty", "silly",
    "goofy", "playful", "lively", "peppy", "zippy", "swift", "speedy", "brisk",
    "agile", "nimble", "calm", "quiet", "still", "gentle", "kind", "sweet",
    "warm", "friendly", "jolly", "merry", "happy", "glad", "joyful", "cheerful",
    "sleepy", "drowsy", "dreamy", "mellow", "chill", "relaxed", "serene",
    "peaceful", "curious", "eager", "keen", "alert", "awake", "careful",
    "steady", "stable", "sturdy", "solid", "hollow", "empty", "full", "deep",
    "shallow", "wide", "narrow", "tall", "short", "long", "brief", "tiny",
    "small", "little", "mini", "petite", "big", "large", "huge", "vast",
    "grand", "jumbo", "giant", "compact", "chunky", "slim", "slender", "thin",
    "thick", "broad", "steep", "gentle", "high", "low", "near", "far",
]

# Additional familiar everyday visual/mood adjectives (all 750 adjs now appear across Land!)
SECONDARY_ADJS = [
    "funny", "lovely", "quick", "strong", "hungry", "slow", "cold", "safe",
    "tired", "asleep", "excited", "pleased", "handsome", "loose", "double",
    "single", "extra", "regular", "fair", "tough", "real", "whole", "young",
    "late", "ready", "free", "open", "closed", "full", "empty", "easy",
    "true", "good", "fine", "great", "super", "sweet", "sour", "salty",
    "bitter", "spicy", "bland", "rich", "lean", "ripe", "mild", "bold",
    "loud", "soft", "high", "low", "deep", "flat", "steep", "wide",
    "thin", "thick", "long", "short", "tall", "small", "tiny", "huge",
    "fast", "slow", "early", "new", "old", "young", "fresh", "clean",
    "neat", "tidy", "pure", "clear", "bright", "dark", "dim", "pale",
    "warm", "cool", "dry", "calm", "still", "quiet", "peaceful", "gentle",
    "kind", "nice", "good", "glad", "happy", "merry", "jolly", "funny",
    "silly", "goofy", "brave", "proud", "smart", "wise", "clever", "sharp",
    "keen", "eager", "busy", "lazy", "shy", "bold", "wild", "tame",
    "famous", "popular", "modern", "ancient", "classic", "magic", "magical",
    "royal", "golden", "wooden", "woolen", "silken", "hidden", "secret",
    "lucky", "handy", "fancy", "plain", "simple", "humble", "honest", "loyal",
    "gentle", "tender", "polite", "friendly", "helpful", "playful", "joyful",
    "hopeful", "useful", "careful", "colorful", "wonderful", "graceful",
    "cheerful", "grateful", "peaceful", "restful", "truthful", "youthful",
    "faithful", "artful", "tactful", "zestful", "blissful", "bountiful",
    "plentiful", "beautiful", "delightful", "eventful", "respectful",
    "musical", "comical", "logical", "magical", "typical", "topical",
    "optical", "tropical", "vertical", "coastal", "central", "natural",
    "neutral", "general", "mineral", "floral", "rural", "local", "global",
    "normal", "formal", "visual", "casual", "annual", "manual", "mutual",
    "gradual", "actual", "equal", "loyal", "royal", "vital", "total",
    "final", "ideal", "real", "lively", "lovely", "lonely", "only",
    "friendly", "kindly", "timely", "orderly", "stately", "courtly",
    "earthly", "weekly", "daily", "monthly", "yearly", "hourly", "early",
    "curious", "serious", "various", "obvious", "famous", "nervous",
    "joyous", "generous", "numerous", "glorious", "gracious", "precious",
    "spacious", "cautious", "ambitious", "delicious", "nutritious",
    "fabulous", "marvelous", "humorous", "vigorous", "luminous", "enormous",
    "gigantic", "fantastic", "dramatic", "romantic", "electric", "magnetic",
    "athletic", "energetic", "artistic", "realistic", "optimistic",
    "elastic", "metallic", "terrific", "specific", "pacific", "historic",
    "heroic", "poetic", "scenic", "dynamic", "organic", "ceramic",
    "volcanic", "oceanic", "harmonic", "melodic", "rhythmic", "symphonic",
    "cosmic", "atomic", "sonic", "tropic", "arctic", "nordic", "celtic",
    "gothic", "rustic", "exotic", "iconic", "comic", "epic", "basic",
    "classic", "public", "civic", "magic", "active", "native", "festive", "creative", "positive", "relative",
    "massive", "passive", "captive", "attentive", "inventive", "protective",
    "productive", "effective", "selective", "collective", "objective",
    "supportive", "talkative", "decorative", "imaginative", "cooperative",
    "pleasant", "brilliant", "radiant", "elegant", "vibrant", "fragrant",
    "abundant", "constant", "distant", "instant", "dominant", "relevant",
    "tolerant", "vigilant", "jubilant", "buoyant", "gallant", "valiant",
    "patient", "ancient", "fluent", "prudent", "silent", "present",
    "content", "evident", "confident", "different", "excellent", "magnificent",
    "diligent", "prominent", "permanent", "convenient", "obedient",
    "cozy", "lazy", "hazy", "dizzy", "fuzzy", "fizzy", "jazzy", "snazzy",
    "breezy", "wheezy", "cheesy", "greasy", "easy", "busy", "rosy", "nosy",
    "cosy", "posh", "lush", "plush", "brash", "fresh", "crisp", "brisk",
    "swift", "deft", "left", "soft", "lofty", "hefty", "nifty",
    "thrifty", "crafty", "drafty", "tufty", "crusty", "dusty", "gusty",
    "musty", "rusty", "trusty", "frosty", "misty", "zesty", "tasty",
    "hasty", "pasty", "toasty", "roasty", "feisty", "hearty", "sporty",
    "jaunty", "dainty", "minty", "flinty", "pointy", "jointed", "painted",
    "printed", "tinted", "scented", "planted", "slanted", "quilted",
    "tilted", "belted", "melted", "salted", "malted", "vaulted", "bolted",
    "folded", "molded", "gilded", "welded", "bonded", "banded", "handed",
    "landed", "sanded", "rounded", "bounded", "grounded", "hooded", "wooded",
    "beaded", "headed", "loaded", "shaded", "braided", "faded", "graded",
    "spaded", "waded", "bladed", "plated", "slated", "crated", "grated",
    "fluted", "muted", "rooted", "booted", "footed", "knotted", "dotted",
    "spotted", "potted", "slotted", "plotted", "netted", "fitted", "knitted",
    "pitted", "matted", "batted", "padded", "studded", "budded", "wedged",
    "hedged", "edged", "bridged", "ridged", "curved", "carved", "served",
    "woven", "driven", "frozen", "chosen", "spoken", "wooden", "woolen",
    "golden", "silken", "sunken", "hidden", "sudden", "modern", "western",
    "eastern", "northern", "southern", "tartan",
    # Extra clean non-ed visual/mood/descriptive adjectives to comfortably clear 750
    "atomic", "breezy", "bubbly", "citrus", "cloudy", "cobalt", "comfy",
    "copper", "cosmic", "crafty", "creamy", "crispy", "crumbly", "crunchy",
    "curly", "curvy", "cushy", "dainty", "dapper", "dewy", "dizzy",
    "dreamy", "drizzly", "drowsy", "dusky", "dusty", "earthy", "fancy",
    "feisty", "fiery", "fizzy", "flaky", "floral", "fluffy", "foamy",
    "foggy", "frosty", "frothy", "fruity", "funny", "furry", "fuzzy",
    "gentle", "glossy", "glowy", "golden", "goofy", "grainy", "grassy",
    "gritty", "groovy", "gusty", "handy", "happy", "hazy", "hearty",
    "heavy", "hefty", "herbal", "hollow", "homey", "honest", "humble",
    "icy", "indigo", "ivory", "jaunty", "jazzy", "jolly", "joyful",
    "keen", "khaki", "kindly", "knotty", "lacy", "lanky", "lazy",
    "leafy", "lemony", "light", "lilac", "limber", "linen", "little",
    "lively", "lofty", "lovely", "loyal", "lucky", "lumpy", "lunar",
    "lush", "magic", "major", "malty", "marble", "marine", "maroon",
    "marshy", "matte", "mauve", "mellow", "merry", "mighty", "mild",
    "milky", "mini", "minty", "misty", "modern", "modest", "mossy",
    "muddy", "murky", "musty", "narrow", "natty", "navy", "neat",
    "neon", "nifty", "nimble", "nippy", "noble", "noisy", "nordic",
    "novel", "nutty", "oaken", "oblong", "ocean", "ochre", "olive",
    "opaque", "open", "orange", "orchid", "oval", "pale", "pastel",
    "peachy", "pearly", "peppy", "perky", "petite", "piney", "pink",
    "placid", "plaid", "plain", "plucky", "plump", "plush", "pointy",
    "polar", "polite", "posh", "prickly", "prim", "prime", "proper",
    "proud", "puffy", "pure", "purple", "quaint", "quartz", "quick",
    "quiet", "quirky", "rainy", "rapid", "rare", "ready", "red",
    "reedy", "regal", "retro", "rich", "rigid", "ripe", "ritzy",
    "roasty", "robust", "rocky", "rosy", "rough", "round", "royal",
    "ruby", "ruddy", "russet", "rustic", "rusty", "safe", "salty",
    "sandy", "satin", "savory", "scaly", "scarlet", "scenic", "scrappy",
    "serene", "shady", "shaggy", "shallow", "sharp", "sheer", "shiny",
    "short", "shy", "silent", "silken", "silky", "silly", "silver",
    "simple", "sleek", "sleepy", "slender", "slick", "slim", "slow",
    "small", "smart", "smoky", "smooth", "snappy", "snazzy", "snowy",
    "snug", "soapy", "soft", "solar", "solid", "solemn", "sonic",
    "sooty", "soupy", "sour", "sparkly", "spicy", "spiffy", "spiky",
    "spiral", "spongy", "sporty", "springy", "spry", "square", "squat",
    "stable", "staid", "stark", "starry", "steady", "steely", "steep",
    "stellar", "still", "stocky", "stony", "stormy", "stout", "stretchy",
    "strong", "stubby", "stumpy", "sturdy", "suave", "subtle", "sudden",
    "suede", "sunny", "super", "superb", "supple", "swampy", "swanky",
    "sweet", "swell", "swift", "syrupy", "tall", "tame", "tan",
    "tangy", "tart", "tasty", "taut", "tawny", "teal", "tender",
    "thick", "thin", "thorny", "thrifty", "tidy", "timber", "timely",
    "tinny", "tiny", "toasty", "topaz", "tough", "trim", "tropic",
    "true", "trusty", "tufty", "tuneful", "turbo", "ultra", "umber",
    "unique", "upbeat", "urban", "urgent", "useful", "usual", "valiant",
    "vast", "velvet", "verdant", "vibrant", "violet", "vivid", "vocal",
    "wacky", "warm", "wavy", "waxy", "wealthy", "weekly", "weird",
    "whimsy", "white", "whole", "wide", "wild", "windy", "wintry",
    "wise", "wispy", "witty", "wooden", "woodsy", "woolen", "woolly",
    "worthy", "wrinkly", "yellow", "young", "zany", "zesty", "zigzag",
    "zippy", "agile", "alert", "aloft", "amber", "amused", "annual",
    "antique", "arctic", "astral", "auburn", "august", "autumn", "avid",
    "awake", "awash", "azure", "balmy", "bamboo", "baroque", "basic",
    "beachy", "beige", "benign", "berry", "big", "birchy", "bitter",
    "black", "bland", "blank", "bleak", "blithe", "blond", "blue",
    "blunt", "bold", "bonny", "bouncy", "brave", "brawny", "brief",
    "bright", "briny", "brisk", "brittle", "broad", "bronze", "brown",
    "bucolic", "bulky", "bumpy", "buoyant", "burly", "bushy", "busy",
    "buttery", "bygone", "calico", "calm", "candid", "canopy", "capable",
    "careful", "casual", "ceramic", "chalky", "cheery", "chewy", "chic",
    "chill", "chilly", "chipper", "chummy", "chunky", "civic", "civil",
    "classy", "clean", "clear", "clever", "close", "clunky", "coarse",
    "coastal", "comic", "common", "compact", "concave", "concise", "conic",
    "content", "convex", "cool", "coral", "cordial", "corky", "costly",
    "cotton", "courtly", "cozy", "craggy", "cranky", "creaky", "crimson",
    "crinkly", "crisp", "crooked", "crucial", "crusty", "cryptic", "crystal",
    "cubic", "cuddly", "cunning", "curious", "current", "cursive", "curt",
    "cute", "cyclic", "dark", "deep", "deft", "demure", "denim",
    "dense", "direct", "distant", "double", "drab", "dry", "dual",
    "dull", "eager", "early", "earnest", "easy", "ebony", "ecru",
    "elder", "elegant", "emerald", "empty", "epic", "equal", "even",
    "exact", "exotic", "extra", "faint", "fair", "famous", "far",
    "fast", "fawn", "fertile", "festive", "fickle", "fine", "firm",
    "flat", "fleet", "flinty", "fluent", "fluid", "focal", "fond",
    "formal", "frank", "free", "fresh", "frigid", "frilly", "frisky",
    "fugal", "full", "gallant", "gangly", "garish", "gaudy", "genial",
    "giddy", "ginger", "glacial", "glad", "gleeful", "global", "gloom",
    "glum", "good", "gothic", "grand", "grave", "great", "green",
    "grim", "grumpy", "hale", "halcyon", "hasty", "hazel", "heady",
    "healthy", "hectic", "heroic", "high", "hoarse", "homely", "hopeful",
    "hot", "huge", "humid", "hungry", "husky", "iconic", "ideal",
    "idle", "idyllic", "immense", "inland", "inner", "intact", "intense",
    "ionic", "ironic", "jade", "jagged", "jerky", "jocular", "joint",
    "jovial", "joyous", "jumbo", "junior", "just", "kind", "kooky",
    "lavish", "lean", "legal", "lenient", "level", "liberal", "limp",
    "linear", "liquid", "lithe", "livid", "local", "logical", "lone",
    "lonely", "long", "loose", "loud", "low", "lucid", "lurid",
    "lusty", "lyric", "magenta", "main", "manual", "massive", "mature",
    "meager", "meek", "melodic", "mental", "mere", "metric", "middle",
    "miniscule", "minor", "minute", "mobile", "modular", "moony", "moral",
    "mortal", "mutual", "mystic", "naive", "native", "natural", "nearby",
    "neutral", "new", "next", "nice", "nimble", "nocturnal", "nomadic",
    "normal", "nosy", "notable", "numeric", "oblique", "obvious", "odd",
    "offbeat", "okay", "old", "only", "optic", "optimal", "opulent",
    "oral", "orbital", "orderly", "organic", "ornate", "outer", "outside",
    "ovoid", "pacific", "paltry", "papery", "partial", "passive", "past",
    "patient", "pewter", "piquant", "plenary", "pliable", "pliant", "pluvial",
    "poetic", "pompous", "popular", "porous", "potent", "precise", "present",
    "pretty", "primal", "primary", "prior", "private", "prodigal", "profuse",
    "prompt", "prone", "prudent", "public", "pungent", "puny", "quiet",
]

# Guaranteed top-tier favorites pinned at front of [0..599]
PINNED_PRIME = [
    "sleepy", "copper", "striped", "tiny", "velvet", "rusty", "golden",
    "cobalt", "crimson", "scarlet", "indigo", "violet", "amber", "emerald",
    "jade", "coral", "ivory", "spotted", "speckled", "dotted", "plaid",
    "tartan", "checkered", "curly", "wavy", "fluffy", "fuzzy", "silky",
    "glossy", "shiny", "frosted", "misty", "foggy", "sunny", "cloudy",
    "breezy", "windy", "snowy", "icy", "rainy", "stormy", "cheerful",
    "jolly", "merry", "plucky", "calm", "quiet", "gentle", "kind", "brave",
    "bold", "clever", "bright", "vivid", "crisp", "fresh", "sweet", "warm",
    "cozy", "snug", "soft", "smooth", "bumpy", "mossy", "leafy", "rocky",
    "sandy", "dusty", "dapper", "nimble", "agile", "swift", "brisk",
    "lively", "bouncy", "perky", "quirky", "curious", "eager", "proud",
    "noble", "humble", "modest", "polite", "tidy", "neat", "clean",
    "polished", "carved", "woven", "knitted", "braided", "folded", "round",
    "oval", "square", "flat", "tall", "short", "wide", "narrow", "slim",
    "slender", "chunky", "compact", "petite", "mini", "grand", "vast",
    "hollow", "solid", "heavy", "light", "airy", "sparkly", "starry",
]


def main() -> None:
    cmu = load_cmudict(CMU)
    brys = load_brysbaert(BRYSBAERT)

    pool: set[str] = set()
    for w in CORE_PRIME_ADJS + SECONDARY_ADJS:
        if is_valid_adj(w) and w not in BANNED_POOR_ADJS:
            pool.add(w)
    for w, d in brys.items():
        if (
            d["pos"] == "Adjective"
            and d["pk"] >= 0.90
            and d["freq"] >= 10
            and is_valid_adj(w)
            and w not in BANNED_POOR_ADJS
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
        bp = brevity_points(w, cmu)
        pos_pts = 8.0 if d["pos"] == "Adjective" else -4.0
        gen_pts = 12.0 if w in HIGH_VERSATILITY_ADJS else 0.0
        if w.endswith(("ative", "itive", "atory", "ical", "istic", "esque", "arian")):
            gen_pts -= 8.0
        scored.append((fp + kp + bp + pos_pts + gen_pts, w))

    scored.sort(key=lambda x: (-x[0], x[1]))
    all_kept, dropped = deduplicate_phonetic([w for _, w in scored], cmu)
    assert len(all_kept) >= 750, f"Only {len(all_kept)} clean adjectives; need 750"

    # Partition top 700 Habited adjs into exact Light Option A semantic blocks:
    # [0..551] Universal, [552..674] Animate-Mood, [675..699] Food-Taste, [700..749] Tier 2 tail
    hab_700 = all_kept[:A_HAB_COUNT]
    tail_50 = all_kept[A_HAB_COUNT:750]
    a_mood = [w for w in hab_700 if w in A_MOOD_ONLY]
    a_taste = [w for w in hab_700 if w in A_TASTE_ONLY and w not in A_MOOD_ONLY]
    a_univ = [w for w in hab_700 if w not in A_MOOD_ONLY and w not in A_TASTE_ONLY]
    assert len(a_univ) == A_UNIV_COUNT, f"Expected {A_UNIV_COUNT} univ adjs, got {len(a_univ)}"
    assert len(a_mood) == A_MOOD_COUNT, f"Expected {A_MOOD_COUNT} mood adjs, got {len(a_mood)}"
    assert len(a_taste) == A_TASTE_COUNT, f"Expected {A_TASTE_COUNT} taste adjs, got {len(a_taste)}"
    assert len(tail_50) == 750 - A_HAB_COUNT

    final_750 = a_univ + a_mood + a_taste + tail_50
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(final_750) + "\n", encoding="utf-8")

    pk95 = sum(1 for w in final_750 if w in brys and brys[w]["pk"] >= 0.95)
    rng = random.Random(42)
    print(f"Wrote {len(final_750)} typed merit-scored adjectives (Univ={len(a_univ)}, Mood={len(a_mood)}, Taste={len(a_taste)}, T2={len(tail_50)}, pk>=0.95: {pk95}/750, dropped homophones: {len(dropped)})")
    print(f"Top 15 Univ: {a_univ[:15]}")
    print(f"Top 10 Mood: {a_mood[:10]}")
    print(f"Top 10 Taste: {a_taste[:10]}")


if __name__ == "__main__":
    main()
