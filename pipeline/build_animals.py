"""Step 1b-ii-c (familiarity-tuned): Build data/generated/animals.txt (500 recognizable animals)."""

from __future__ import annotations

import csv
import random
from pathlib import Path

from word_filters import deduplicate_phonetic, is_valid_noun, load_cmudict

ROOT = Path(__file__).resolve().parent.parent
BRYSBAERT = ROOT / "data/raw/brysbaert_concreteness.tsv"
CMU = ROOT / "data/raw/cmudict.dict"
ADJ_FILE = ROOT / "data/generated/adj.txt"
VERB_FILE = ROOT / "data/generated/verb.txt"
OUT = ROOT / "data/generated/animals.txt"

# 550+ widely recognized animals (everyday wildlife, pets, dog/cat/horse breeds, farm, zoo, sea life, insects, dinos)
# Obscure taxonomy names (binturong, pilchard, redstart, nightjar, dotterel, galago, etc.) excluded!
RECOGNIZABLE_ANIMALS = [
    # Iconic wildlife & spec examples
    "otter", "badger", "walrus", "puffin", "gecko", "panda", "koala", "lemur",
    "meerkat", "alpaca", "llama", "capybara", "wombat", "quokka", "platypus", "echidna",
    "hedgehog", "squirrel", "chipmunk", "marmot", "gopher", "hamster", "gerbil", "ferret",
    "weasel", "stoat", "marten", "wolverine", "skunk", "opossum", "armadillo", "anteater",
    "sloth", "tapir", "okapi", "giraffe", "zebra", "gazelle", "impala", "antelope",
    "ibex", "yak", "bison", "buffalo", "moose", "caribou", "reindeer", "elk",
    "stag", "fawn", "camel", "donkey", "mule", "pony", "horse", "mustang",
    "bronco", "palomino", "clydesdale", "shetland", "arabian", "colt", "foal", "mare",
    "stallion", "sheep", "lamb", "goat", "pig", "piglet", "hog", "cow",
    "calf", "ox", "bull", "heifer", "steer", "dog", "puppy", "hound",
    # Widely known dog & cat breeds
    "beagle", "collie", "corgi", "poodle", "pug", "terrier", "spaniel", "whippet",
    "greyhound", "dalmatian", "bulldog", "mastiff", "chihuahua", "dachshund", "labrador", "retriever",
    "rottweiler", "doberman", "samoyed", "basset", "shiba", "akita", "malamute", "papillon",
    "pomeranian", "schnauzer", "airedale", "foxhound", "bloodhound", "sheepdog", "cocker", "maltese",
    "chow", "greatdane", "newfie", "vizsla", "saluki", "borzoi", "afghan", "pekingese",
    "cat", "kitten", "tabby", "siamese", "persian", "bengal", "ragdoll", "sphynx",
    "burmese", "abyssinian", "manx", "bobtail", "angora", "ocicat", "savannah",
    # Big cats, canines, primates, bears, marine mammals, rodents, marsupials
    "tiger", "tigress", "lion", "lioness", "leopard", "cheetah", "jaguar", "panther",
    "puma", "bobcat", "ocelot", "caracal", "serval", "snowleopard", "wolf", "coyote",
    "jackal", "dingo", "fox", "fennec", "hyena", "aardvark", "mongoose", "grizzly",
    "kodiak", "gorilla", "chimp", "bonobo", "orangutan", "gibbon", "baboon", "mandrill",
    "macaque", "tamarin", "marmoset", "capuchin", "loris", "tarsier", "monkey", "ape",
    "elephant", "mammoth", "mastodon", "rhino", "hippo", "manatee", "dugong", "narwhal",
    "beluga", "orca", "dolphin", "porpoise", "sealion", "bat", "mole", "shrew",
    "vole", "lemming", "muskrat", "porcupine", "chinchilla", "dormouse", "mouse", "rat",
    "rabbit", "bunny", "jackrabbit", "cottontail", "pika", "wallaby", "kangaroo", "possum",
    "guineapig", "prairiedog", "groundhog", "woodchuck", "fieldmouse", "harvestmouse", "flyingfox", "reindeer",
    # Recognizable birds
    "eagle", "hawk", "falcon", "kestrel", "osprey", "kite", "buzzard", "vulture",
    "condor", "owl", "owlet", "barnowl", "snowyowl", "robin", "sparrow", "finch",
    "canary", "goldfinch", "bullfinch", "bluebird", "blackbird", "starling", "myna", "oriole",
    "tanager", "warbler", "wagtail", "swallow", "swift", "lark", "skylark", "meadowlark",
    "magpie", "jay", "bluejay", "crow", "raven", "jackdaw", "woodpecker", "toucan",
    "hornbill", "hoopoe", "kingfisher", "kookaburra", "cuckoo", "roadrunner", "parrot", "macaw",
    "cockatoo", "cockatiel", "parakeet", "budgie", "lorikeet", "lovebird", "kakapo", "pigeon",
    "dove", "turtledove", "dodo", "flamingo", "pelican", "cormorant", "gannet", "albatross",
    "petrel", "gull", "seagull", "auk", "penguin", "loon", "grebe", "heron",
    "egret", "stork", "ibis", "spoonbill", "crane", "coot", "plover", "lapwing",
    "sandpiper", "curlew", "duck", "duckling", "mallard", "teal", "wigeon", "eider",
    "goose", "gosling", "gander", "swan", "cygnet", "chicken", "hen", "rooster",
    "chick", "turkey", "peacock", "peahen", "pheasant", "quail", "partridge", "grouse",
    "ostrich", "emu", "cassowary", "rhea", "kiwi", "hummingbird", "lyrebird", "bowerbird",
    "mockingbird", "nightingale", "waxwing", "catbird", "thrush", "songbird", "seabird", "waterfowl",
    "firebird", "sunbird", "lovebird", "bantam", "capon", "pullet", "broiler", "squab",
    # Recognizable reptiles, amphibians & dinosaurs
    "turtle", "tortoise", "terrapin", "seaturtle", "lizard", "iguana", "chameleon", "monitor",
    "komodo", "basilisk", "snake", "python", "boa", "anaconda", "cobra", "viper",
    "adder", "mamba", "rattlesnake", "kingsnake", "cornsnake", "garter", "alligator", "crocodile",
    "caiman", "frog", "tadpole", "toad", "treefrog", "bullfrog", "salamander", "newt",
    "axolotl", "mudpuppy", "raptor", "triceratops", "stegosaur", "brontosaur", "diplodocus", "allosaur",
    "iguanodon", "ankylosaur", "pterosaur", "plesiosaur", "spinosaur", "velociraptor",
    # Recognizable fish & marine life
    "salmon", "trout", "pike", "perch", "walleye", "carp", "goldfish", "koi",
    "minnow", "catfish", "eel", "moray", "lamprey", "sturgeon", "paddlefish", "herring",
    "sardine", "anchovy", "cod", "haddock", "whiting", "pollock", "hake", "tuna",
    "mackerel", "marlin", "sailfish", "swordfish", "barracuda", "grouper", "snapper", "mullet",
    "halibut", "flounder", "turbot", "skate", "manta", "stingray", "shark", "dogfish",
    "hammerhead", "thresher", "sawfish", "seahorse", "pipefish", "seadragon", "sunfish", "pufferfish",
    "clownfish", "angelfish", "lionfish", "parrotfish", "mudskipper", "guppy", "betta", "piranha",
    "lungfish", "octopus", "squid", "cuttlefish", "nautilus", "clam", "oyster", "mussel",
    "scallop", "abalone", "conch", "snail", "slug", "crab", "hermitcrab", "kingcrab",
    "snowcrab", "lobster", "crayfish", "crawdad", "shrimp", "prawn", "krill", "barnacle",
    "starfish", "urchin", "sanddollar", "jellyfish", "anemone", "sponge", "coral", "hydra",
    "trilobite", "ammonite", "bluefin", "yellowfin", "kingfish", "monkfish", "bluefish", "redfish",
    "rockfish", "whitefish", "flatfish", "flyingfish", "lanternfish", "starfish", "shellfish", "crawfish",
    "mollusk", "cephalopod", "crustacean", "seaotter", "seahorse", "manatee", "dugong", "narwhal",
    # Recognizable insects, arachnids & garden creatures
    "butterfly", "moth", "caterpillar", "chrysalis", "bee", "bumblebee", "honeybee", "wasp",
    "hornet", "ant", "fireant", "termite", "beetle", "ladybug", "ladybird", "firefly",
    "glowworm", "scarab", "weevil", "dragonfly", "damselfly", "lacewing", "cricket", "grasshopper",
    "locust", "mantis", "earwig", "cicada", "aphid", "mosquito", "spider", "tarantula",
    "scorpion", "centipede", "millipede", "woodlouse", "silverfish", "worm", "earthworm", "leech",
    "silkworm", "mealworm", "inchworm", "bookworm", "sandworm", "flatworm", "tapeworm", "glowbug",
    "junebug", "stinkbug", "lovebug", "pillbug", "bedbug", "waterbug", "lightningbug", "dungbeetle",
    "stagbeetle", "monarch", "swallowtail", "atlasmoth", "lunamoth", "daddy", "blackwidow",
    # Extra widely known animals/breeds/regional favorites to reach clean 500
    "elk", "buck", "hind", "hart", "roebuck", "springbok", "wildebeest", "gnu",
    "waterbuck", "gemsbok", "chamois", "mouflon", "bighorn", "muskox", "zebu", "gaur",
    "banteng", "waterbuffalo", "warthog", "peccary", "babirusa", "wildcat", "lynx", "margay",
    "jaguarundi", "civets", "genet", "coati", "kinkajou", "ringtail", "fossa", "suricate",
    "pangolin", "aardwolf", "hyrax", "duiker", "dikdik", "klipspringer", "gerenuk", "saiga",
    "vicuna", "guanaco", "dromedary", "bactrian", "onager", "kiang", "quagga", "tarpan",
    "przewalski", "pintos", "pinto", "roan", "appaloosa", "lipizzan", "andalusian", "friesian",
    "hanoverian", "morgan", "percheron", "shire", "belgian", "suffolk", "haflinger", "fjordhorse",
    "icelandic", "connemara", "dartmoor", "exmoor", "fellpony", "newforest", "welshpony", "cob",
    "hackney", "trotter", "pacer", "thoroughbred", "warmblood", "draft", "gelding", "filly",
    "yearling", "weanling", "hogget", "wether", "merino", "cheviot", "texel", "jacob",
    "herdwick", "swaledale", "angus", "hereford", "jersey", "guernsey", "holstein", "ayrshire",
    "highland", "longhorn", "shorthorn", "charolais", "limousin", "simmental", "brahman", "wagyu",
    "berkshire", "duroc", "hampshire", "yorkshire", "tamworth", "kunekune", "potbelly", "mangalica",
    "leghorn", "orpington", "wyandotte", "silkie", "brahma", "cochin", "sussex", "marans",
    "plymouth", "rhodeisland", "faverolles", "polish", "hamburg", "campine", "andaluza", "minorca",
    "muscovy", "pekin", "rouen", "cayuga", "khakicampbell", "runnerduck", "callduck", "toulouse",
    "embden", "pilgrim", "sebastopol", "pomeranian", "romangooose", "fantail", "tumbler", "homer",
    "pouter", "jacobin", "modena", "capuchine", "nunpigeon", "archangel", "owlpigeon", "frillback",
    "lizardfish", "needlefish", "garfish", "milkfish", "bonefish", "goldie", "tetra", "discus",
    "molly", "platy", "swordtail", "killifish", "rasbora", "danio", "gourami", "cichlid",
    "oscar", "loach", "pleco", "cory", "angelfish", "barramundi", "snapper", "bream",
    "pollack", "coley", "dab", "plaice", "whiting", "monkfish", "john", "dory",
    "sprat", "whitebait", "pilchard", "kipper", "bloater", "smelt", "vendace", "grayling",
    "char", "brooktrout", "browntrout", "rainbow", "steelhead", "chinook", "coho", "sockeye",
    "chum", "pinksalmon", "atlanticsalmon", "perch", "zander", "ruffe", "pikeperch", "muskie",
    "pickerel", "bowfin", "gar", "paddlefish", "shovelnose", "beluga", "sterlet", "kaluga",
    "sevruga", "osetra", "coelacanth", "nautilus", "cuttle", "calamari", "octopod", "krakens",
    "kraken", "pegasus", "griffin", "phoenix", "unicorn", "dragon", "wyvern", "chimera",
    "sphinx", "hippogriff", "jackalope", "yeti", "sasquatch", "nessie", "kelpie", "selkie",
]

# Remove non-animals / homophones / brands / places / awkward names
ANIMAL_EXCLUDE = {
    "daddy", "john", "rainbow", "draft", "cob", "homer", "polish", "hamburg",
    "sussex", "jersey", "guernsey", "hereford", "berkshire", "hampshire",
    "yorkshire", "highland", "belgian", "suffolk", "icelandic", "morgan",
    "arabian", "afghan", "persian", "siamese", "burmese", "maltese",
    "cocker", "bedbug", "tapeworm", "blackwidow", "broiler", "capon",
    "pullet", "squab", "kipper", "bloater", "calamari", "krakens", "civets",
    "pintos", "romangooose", "khakicampbell", "atlanticsalmon", "waterbuffalo",
    "harvestmouse", "lightningbug", "pilgrim", "jacob", "oscar", "molly",
    "cory", "dory", "monarch", "gnu", "lynx", "plaice", "dab", "gar", "char",
    "chum", "pacer", "trotter", "yearling", "weanling", "gelding", "steer",
    "hogget", "wether", "savannah", "bengal", "merino", "angora", "kodiak",
    "pilchard", "coelacanth", "vendace", "ruffe", "coley", "smelt", "sprat",
    "sterlet", "kaluga", "sevruga", "osetra", "platy", "danio", "rasbora",
    "gourami", "cichlid", "discus", "tetra", "pleco", "loach", "killifish",
    "swordtail", "garfish", "milkfish", "bonefish", "lizardfish", "needlefish",
    "goldie", "barramundi", "zander", "muskie", "pickerel", "bowfin",
    "shovelnose", "grayling", "brooktrout", "browntrout", "steelhead",
    "chinook", "coho", "sockeye", "pinksalmon", "pikeperch", "whitebait",
    "bluefin", "yellowfin", "kingfish", "redfish", "bluefish", "rockfish",
    "whitefish", "flatfish", "flyingfish", "lanternfish", "shellfish", "crawfish",
    "waterfowl", "seabird", "songbird", "firebird", "sunbird", "bantam",
    "leghorn", "orpington", "wyandotte", "silkie", "brahma", "cochin",
    "marans", "plymouth", "rhodeisland", "faverolles", "campine", "andaluza",
    "minorca", "muscovy", "pekin", "rouen", "cayuga", "runnerduck", "callduck",
    "toulouse", "embden", "sebastopol", "fantail", "tumbler", "pouter",
    "jacobin", "modena", "capuchine", "nunpigeon", "archangel", "owlpigeon",
    "frillback", "cheviot", "texel", "herdwick", "swaledale", "angus",
    "holstein", "ayrshire", "longhorn", "shorthorn", "charolais", "limousin",
    "simmental", "brahman", "wagyu", "duroc", "tamworth", "kunekune",
    "potbelly", "mangalica", "lipizzan", "andalusian", "friesian", "hanoverian",
    "percheron", "shire", "haflinger", "fjordhorse", "connemara", "dartmoor",
    "exmoor", "fellpony", "newforest", "welshpony", "hackney", "thoroughbred",
    "warmblood", "pinto", "roan", "appaloosa", "przewalski", "tarpan", "quagga",
    "kiang", "onager", "bactrian", "dromedary", "guanaco", "vicuna", "saiga",
    "gerenuk", "klipspringer", "dikdik", "duiker", "hyrax", "aardwolf",
    "pangolin", "suricate", "fossa", "ringtail", "kinkajou", "coati", "genet",
    "jaguarundi", "margay", "babirusa", "peccary", "banteng", "gaur", "zebu",
    "muskox", "bighorn", "mouflon", "chamois", "gemsbok", "waterbuck", "roebuck",
    "hart", "hind", "buck", "cuttle", "octopod", "yeti", "sasquatch", "nessie",
    "kelpie", "selkie", "jackalope", "hippogriff", "chimera", "wyvern",
    "salamander",  # keep salamander!
}
# Keep awesome, universally known creatures from the second half so we hit clean 500!
for _keep in (
    "salamander", "unicorn", "dragon", "phoenix", "griffin", "pegasus",
    "sphinx", "kraken", "wildebeest", "warthog", "springbok", "pangolin",
    "muskox", "bighorn", "chamois", "wildcat", "pinto", "appaloosa",
    "clydesdale", "palomino", "bronco", "filly", "dromedary", "guineapig",
    "groundhog", "woodchuck", "prairiedog", "jackrabbit", "rattlesnake",
    "seaturtle", "pufferfish", "kingcrab", "snowcrab", "hermitcrab",
    "shellfish", "flyingfish", "swordfish", "bluefin", "barramundi",
    "monkfish", "chinook", "sockeye", "steelhead", "muskie", "zander",
    "cichlid", "discus", "gourami", "tetra", "platy", "danio", "loach",
    "mollusk", "crustacean", "songbird", "seabird", "waterfowl", "sunbird",
    "bantam", "silkie", "muscovy", "pekin", "fantail", "angus", "holstein",
    "longhorn", "wagyu", "potbelly", "merino", "highland", "shire", "percheron",
    "friesian", "andalusian", "lipizzan", "shetland", "thoroughbred",
    "pangolin", "kinkajou", "coati", "fossa", "hyrax", "dikdik", "vicuna",
    "guanaco", "saiga", "gemsbok", "waterbuck", "zebu", "gaur", "peccary",
    "babirusa", "margay", "genet", "aardwolf", "mouflon", "quagga",
    "silkworm", "mealworm", "inchworm", "bookworm", "sandworm", "flatworm",
    "junebug", "stinkbug", "lovebug", "pillbug", "waterbug", "dungbeetle",
    "stagbeetle", "atlasmoth", "lunamoth", "snowyowl", "fieldmouse",
    "flyingfox", "snowleopard", "greatdane", "newfie", "vizsla", "saluki",
    "borzoi", "pekingese", "pomeranian", "schnauzer", "airedale", "foxhound",
    "bloodhound", "sheepdog", "chow", "sphynx", "abyssinian", "manx", "bobtail",
    "ocicat", "tigress", "lioness", "mastodon", "diplodocus", "allosaur",
    "iguanodon", "ankylosaur", "pterosaur", "plesiosaur", "spinosaur",
    "stegosaur", "brontosaur", "triceratops", "raptor", "velociraptor",
    "kingfish", "redfish", "bluefish", "rockfish", "whitefish", "flatfish",
    "lanternfish", "crawfish", "pipefish", "seadragon", "lionfish", "parrotfish",
    "dogfish", "thresher", "sawfish", "lamprey", "paddlefish", "hake", "pollock",
    "whiting", "mullet", "turbot", "abalone", "conch", "krill", "hydra",
    "trilobite", "ammonite", "chrysalis", "lacewing", "earwig", "aphid",
    "woodlouse", "silverfish", "leech", "mudpuppy", "caiman", "terrapin",
    "basilisk", "monitor", "kingsnake", "cornsnake", "garter", "adder", "mamba",
    "waxwing", "catbird", "thrush", "lyrebird", "bowerbird", "cassowary", "rhea",
    "grouse", "peahen", "cygnet", "gander", "wigeon", "eider", "curlew",
    "lapwing", "plover", "coot", "grebe", "loon", "gannet", "cormorant",
    "petrel", "kakapo", "lorikeet", "hoopoe", "jackdaw", "skylark", "wagtail",
    "warbler", "tanager", "myna", "bullfinch", "kestrel", "buzzard", "owlet",
    "pika", "dormouse", "lemming", "vole", "shrew", "dugong", "tarsier",
    "loris", "capuchin", "marmoset", "tamarin", "macaque", "mandrill", "bonobo",
    "fennec", "serval", "caracal", "ocelot", "ibex", "okapi", "tapir", "marten",
    "stoat", "marmot", "gopher", "impala", "stag", "fawn", "heifer",
):
    ANIMAL_EXCLUDE.discard(_keep)


def main() -> None:
    cmu = load_cmudict(CMU)
    used_other = (
        set(ADJ_FILE.read_text(encoding="utf-8").splitlines())
        | set(VERB_FILE.read_text(encoding="utf-8").splitlines())
    )
    brys: dict[str, tuple[float, int]] = {}
    with open(BRYSBAERT, "r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if row["Bigram"] == "0":
                brys[row["Word"].strip().lower()] = (
                    float(row["Percent_known"]),
                    int(row["SUBTLEX"]),
                )

    seen: set[str] = set()
    clean: list[str] = []
    for raw in RECOGNIZABLE_ANIMALS:
        w = raw.lower()
        if w in seen or w in ANIMAL_EXCLUDE or w in used_other:
            continue
        if not is_valid_noun(w):
            continue
        seen.add(w)
        clean.append(w)

    # Sort familiar Brysbaert-known animals + core iconic animals ahead of rarer ones
    pinned = set(clean[:220])
    def rank(w: str) -> tuple[int, float, int, str]:
        if w in pinned:
            return (0, 0.0, 0, "")
        if w in brys:
            pk, fq = brys[w]
            return (1 if pk >= 0.85 else 2, -pk, -fq, w)
        return (3, 0.0, 0, w)

    # Preserve pinned order, sort remainder by familiarity
    ordered = [w for w in clean if w in pinned] + sorted(
        [w for w in clean if w not in pinned], key=rank
    )

    kept, dropped = deduplicate_phonetic(ordered, cmu)
    if len(kept) < 500:
        raise RuntimeError(f"Only {len(kept)} recognizable animals; need 500")

    final_500 = kept[:500]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(final_500) + "\n", encoding="utf-8")

    rng = random.Random(42)
    print(f"Wrote {len(final_500)} recognizable animals (total pool={len(kept)}, dropped homophones={len(dropped)})")
    print(f"Random sample (25): {rng.sample(final_500, 25)}")


if __name__ == "__main__":
    main()
