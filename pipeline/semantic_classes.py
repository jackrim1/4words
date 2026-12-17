"""Light Option A (Zero-KB Typed Grammar) semantic class definitions & exact block boundaries.

Must match the exact block boundary constants in src/core/packer.js:
  Adjectives (750 total, 700 Habited):
    [0..551]     A_UNIV  = 552  Universal visual/size/color/material/quality adjectives
    [552..674]   A_MOOD  = 123  Animate-only mood/personality/mental-state adjectives
    [675..699]   A_TASTE = 25   Food/plant-only taste/culinary-texture adjectives
    [700..749]   T2A     = 50   Non-inhabited tail adjectives

  Verbs (600 total, 520 Habited):
    [0..365]     V_GEN   = 366  General physical/spatial/visual/dynamic verbs
    [366..519]   V_SENT  = 154  Animate-only mental/speech/eating/buying/wearing/craft verbs
    [520..599]   T2V     = 80   Non-inhabited tail verbs

  Nouns (8,500 total, 4,250 Habited):
    [0..349]     N_ANIM  = 350  Animate creatures (animals, birds, fish, insects, mythical)
    [350..689]   N_FOOD  = 340  Foods, fruits, vegetables, baked goods, flowers & plants
    [690..4249]  N_OTHER = 3560 Everyday concrete objects, vehicles, places & nature
    [4250..8499] T2N     = 4250 Non-inhabited tail nouns

Exact Habited Capacity: 3,857,703,084,200 (3.8577T, +173.3B surplus over <=75km mask).
Exact Non-inhabited Capacity: 28,650,971,915,800 (28.6510T, +402.7B surplus).
Total Universe: 32,508,675,000,000 (exact 100% disjoint bijection).
"""
from __future__ import annotations

# Exact block boundary constants (mirrored in src/core/packer.js)
A_UNIV_COUNT = 552
A_MOOD_COUNT = 123
A_TASTE_COUNT = 25
A_HAB_COUNT = A_UNIV_COUNT + A_MOOD_COUNT + A_TASTE_COUNT  # 700

V_GEN_COUNT = 366
V_SENT_COUNT = 154
V_HAB_COUNT = V_GEN_COUNT + V_SENT_COUNT  # 520

N_ANIM_COUNT = 350
N_FOOD_COUNT = 340
N_OTHER_COUNT = 3560
N_HAB_COUNT = N_ANIM_COUNT + N_FOOD_COUNT + N_OTHER_COUNT  # 4250

# Purely human/animal mood, personality & mental-state adjectives -> ANIMATE ONLY
A_MOOD_ONLY = frozenset({
    "happy", "glad", "shy", "brave", "proud", "wise", "silly", "funny", "kind",
    "fond", "merry", "jolly", "awake", "asleep", "hungry", "thirsty",
    "sleepy", "drowsy", "alert", "lazy", "busy", "honest", "loyal", "faithful",
    "clever", "smart", "eager", "careful", "polite", "gentle", "goofy", "witty",
    "humble", "modest", "perky", "aware", "helpful", "joyful", "tame",
    "feisty", "agile", "social", "cheery", "crafty", "grateful", "friendly",
    "peppy", "hopeful", "nosy", "meek", "kindly", "sassy", "nimble", "naive",
    "bashful", "playful", "spry", "giddy", "healthy", "sneaky", "cheerful",
    "wary", "lucid", "tardy", "pesky", "heroic", "thankful", "avid",
    "mindful", "solemn", "gutsy", "candid", "shrewd", "thrifty", "hoarse",
    "content", "cuddly", "scrappy", "stoic", "sedate", "handsome", "fluent",
    "sincere", "chummy", "astute", "chatty", "brainy", "adept", "gleeful",
    "cheeky", "spunky", "artsy", "placid", "wry", "capable", "athletic",
    "blissful", "limber", "valiant", "stubborn", "thoughtful", "ardent",
    "prudent", "earnest", "innocent", "cordial", "rational", "creative",
    "gruff", "brash", "trusty", "wealthy", "grizzly", "horsey", "foxy",
    "beady", "lanky", "gangly", "stocky", "tubby", "puny", "itchy", "dreamy",
    "gallant", "tactful", "wishful", "frugal", "jovial", "curious", "patient",
})

# Purely food/taste/culinary-texture adjectives -> FOOD/PLANT ONLY
A_TASTE_ONLY = frozenset({
    "tasty", "yummy", "spicy", "salty", "tangy", "zesty", "minty", "fruity",
    "nutty", "cheesy", "crispy", "crunchy", "flaky", "crumbly", "chewy",
    "ripe", "toasty", "peachy", "crusty", "soupy", "fizzy", "bland",
    "edible", "hearty", "herbal", "savory", "creamy", "juicy",
})

# Purely mental / emotional / speech / eating / buying / wearing / craft verbs -> ANIMATE ONLY
V_MENTAL_SENTIENT_ONLY = frozenset({
    # Mental / emotional / cognitive
    "knew", "loved", "wanted", "needed", "wished", "trusted", "guessed",
    "enjoyed", "admired", "imagined", "learned", "studied", "taught",
    "forgot", "remembered", "forgave", "chose", "vowed", "obeyed",
    "pretended", "relished", "cherished", "fathomed", "reckoned",
    "consulted", "analyzed", "practiced", "devised", "invented",
    "assumed", "preferred", "expected", "decided", "realized",
    # Speech / social
    "told", "thanked", "cheered", "praised", "welcomed", "invited",
    "greeted", "whispered", "recited", "crooned", "sang", "announced",
    "declared", "refuted", "dictated", "coaxed", "amused", "pampered",
    "nurtured", "celebrated", "visited", "hired", "enlisted", "convened",
    "deferred", "postponed", "submitted", "revoked", "repealed", "voided",
    "vouched", "blessed",
    # Economic / ownership / writing
    "bought", "sold", "paid", "spent", "lent", "borrowed", "earned",
    "donated", "rented", "traded", "swapped", "priced", "taxed", "waged",
    "gifted", "wrote", "signed", "jotted", "scribbled", "edited", "mailed",
    "published", "decoded",
    # Eating / drinking / cooking
    "ate", "drank", "tasted", "munched", "nibbled", "cooked", "baked",
    "fried", "grilled", "stewed", "poached", "peeled", "kneaded",
    "buttered", "salted", "spiced", "sweetened",
    # Wearing / grooming / human-limb craft
    "wore", "dressed", "combed", "sewed", "knitted", "stitched", "wove",
    "braided", "painted", "carved", "sculpted", "whittled", "juggled",
    "strummed", "paddled", "rowed", "sailed", "rode", "drove", "climbed",
    "herded", "tamed", "fished", "hunted", "rescued", "adopted", "tended",
    "minded", "browsed", "rummaged", "scooted", "skipped", "wagged",
    "waggled", "twiddled", "eyed", "snatched", "stole", "dug", "raked",
    "mowed", "sheared", "plucked", "reaped", "gathered", "collected",
    "forged", "crafted", "designed", "composed", "built", "rebuilt",
    "remade", "repaired", "fixed", "mended", "patched", "washed",
    "scrubbed", "sponged", "mopped", "wiped", "rinsed", "cleaned",
    "polished", "buffed", "sanded", "varnished", "waxed", "oiled",
    "starched", "spruced", "tidied", "packed", "unpacked", "repacked",
    "stowed", "wrapped", "unwrapped", "folded", "unfolded", "unrolled",
    "unzipped", "unsealed", "unhooked", "untied", "tucked", "fetched",
})

# Additional familiar animate creatures beyond animals.txt (baby animals, breeds, mythical, etc.)
EXTRA_ANIMATE_NOUNS = frozenset({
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
    "duckling", "gosling", "piglet", "lamb", "cub", "pup", "joey",
    "owlet", "eaglet", "corgi", "poodle", "beagle", "terrier", "collie",
    "bulldog", "retriever", "spaniel", "pug", "dachshund", "greyhound",
    "mastiff", "tabby", "calico", "chimp", "jaybird", "glowworm", "cockatoo",
    "reptile", "mammal", "insect", "rodent", "primate", "critter",
    "animal", "beast", "creature", "amoeba", "urchin", "lamprey",
})

# Foods, fruits, vegetables, baked goods, dishes, drinks, trees, flowers & plants
FOOD_PLANT_NOUNS = frozenset({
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
    "pastrami", "prosciutto", "steak", "roast", "chop", "rib", "brisket",
    "jerky", "patty", "nugget", "wing", "drumstick", "fillet", "kipper",
    "anchovy", "sardine", "caviar", "cheddar", "brie", "gouda", "swiss",
    "feta", "ricotta", "parmesan", "mozzarella", "provolone", "gorgonzola",
    "camembert", "fondue", "yogurt", "kefir", "sorbet", "gelato", "sherbet",
    "sundae", "parfait", "milkshake", "smoothie", "latte", "mocha", "espresso",
    "cappuccino", "cocoa", "cider", "lemonade", "limeade", "punch", "nectar",
    "chai", "matcha", "oatmeal", "porridge", "granola", "muesli", "cereal",
    "grits", "polenta", "couscous", "popcorn", "chip", "crisp", "pastry",
    "cobbler", "crumble", "compote", "chutney", "relish", "pesto", "aioli",
    "mayo", "mustard", "ketchup", "vinegar", "margarine", "frosting", "icing",
    "glaze", "ganache", "butterscotch", "marzipan", "fondant", "gumball",
    "bonbon", "calamari", "crumpet", "meal", "feast", "banquet", "picnic",
    "lunch", "dinner", "supper", "breakfast", "brunch", "snack", "treat",
    "morsel", "tidbit", "bite", "buffet", "platter", "entree", "dessert",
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
    "herb", "grapevine", "sagebrush", "greenery", "fungi",
})
