"""Build a Comprehensive, Psycholinguistically Grounded List of 10-Year-Old-Recognizable
Single-Word English Animal Nouns.

Methodology (4-source intersection + 4words safety/phonetics filters):
  1. Princeton WordNet (`animal.n.01` hyponym DAG) — exhaustive single-word English animal
     candidates, plus exact SemCor `tagsense_cnt` disambiguation (separates true non-animal
     homographs like `snowflake`, `drill`, `cardigan`, `comma`, `windowpane`, `nutcracker`,
     `charger`, `monitor`, `kite`, `skate` from animals whose sense #1 is merely their meat,
     fur, wool, or constellation like `alpaca`, `tuna`, `shrimp`, `skunk`, `chameleon`).
  2. SUBTLEX-UK (van Heuven et al., 2014) — real UK children's media exposure via
     CBBC (ages 6-12) and CBeebies (<6) subtitle frequency, episode dispersion (CD), and Zipf scores.
  3. Kuperman et al. (2012) Age of Acquisition (AoA_51715) — direct crowdsourced AoA in years.
  4. Brysbaert et al. (2019) English Word Prevalence (62k lemmas) — native-speaker Pknown
     & US Zipf to catch rare-in-subtitles but universally known animals (`marlin`, `minnow`,
     `kingfisher`, `tarantula`, `bulldog`, `platypus`, `narwhal`, `meerkat`, `armadillo`).
  5. Brysbaert (2014) Concreteness + CMUdict + 4words `word_filters.py` safety/UK-US checks.

Outputs:
  - data/cache/norms/subtlex_uk_slim.tsv       (cached TSV extracted from SUBTLEX-UK.xlsx)
  - data/generated/animals_scored.tsv          (full auditable table of all passing animals + norms)

Usage:
  /Users/j/code/paint-outline/.venv/bin/python pipeline/build_animals_lexicon.py
"""
from __future__ import annotations

import csv
import math
import re
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))

from word_filters import (
    ALLOWED_SINGULAR_S_NOUNS,
    is_safe,
    is_uk_us_divergent,
    is_valid_orthography,
    load_cmudict,
)
from word_scoring import load_brysbaert

NORMS_DIR = ROOT / "data/cache/norms"
RAW_DIR = ROOT / "data/raw"
GEN_DIR = ROOT / "data/generated"

WN_ZIP = NORMS_DIR / "wordnet.zip"
SUBTLEX_XLSX = NORMS_DIR / "SUBTLEX-UK.xlsx"
SUBTLEX_SLIM = NORMS_DIR / "subtlex_uk_slim.tsv"
KUPERMAN_CSV = NORMS_DIR / "kuperman_aoa_51715.csv"
PREVALENCE_TXT = NORMS_DIR / "brysbaert_prevalence_2019.txt"

ASCII_WORD_RE = re.compile(r"^[a-z]{3,12}$")

# Singular animal nouns ending in -s (never plurals!)
ALLOWED_ANIMAL_S_NOUNS = ALLOWED_SINGULAR_S_NOUNS | {
    "rhinoceros", "hippopotamus", "pegasus", "loris", "stegosaurus",
    "triceratops", "brontosaurus", "tyrannosaurus", "velociraptor",
    "ibis", "mantis", "albatross", "octopus", "platypus", "walrus",
    "nautilus", "mongoose", "chamois", "porpoise", "tortoise",
}

# Clean, surgical exclusion set: ONLY truly non-animal-primary homographs,
# creepy/gross pests, human-role traps, abstract taxa, or obscure breed jargon!
SURGICAL_EXCLUDES = frozenset({
    # Strongly non-animal-primary words / human-role / object / tool / garment homographs
    "kit", "kid", "tom", "jack", "jenny", "billy", "nanny", "steer", "dam", "sire",
    "stud", "pet", "bug", "fly", "skate", "kite", "monitor", "drum", "ray", "bass",
    "pike", "char", "smelt", "dab", "ling", "tang", "boxer", "pointer", "setter",
    "chow", "lab", "rail", "knot", "ruff", "swift", "chat", "rook", "hobby", "merlin",
    "monarch", "admiral", "emperor", "secretary", "weaver", "tailor", "butcher",
    "carpenter", "mason", "miner", "potter", "miller", "shepherd", "harrier", "martin",
    "sponge", "coral", "anemone", "hydra", "conch", "shell", "pen", "cob", "hack",
    "nag", "jade", "plug", "mount", "hunter", "jumper", "racer", "trotter", "pacer",
    "carrier", "homer", "tumbler", "driver", "diver", "skipper", "skimmer", "darter",
    "glider", "crawler", "flier", "swimmer", "runner", "climber", "whistler", "screamer",
    "howler", "barker", "sole", "bay", "roan", "dun", "sorrel", "chestnut", "buckskin",
    "dapple", "pinto", "fry", "spat", "head", "stock", "game", "queen", "king", "drone",
    "worker", "soldier", "pilot", "coach", "snowflake", "drill", "nutcracker", "cardigan",
    "comma", "windowpane", "charger", "butterball", "flathead", "firebird", "springer",
    "gobbler", "firebug", "snowbird", "watchdog", "lapdog", "constrictor", "copperhead",
    "leatherback", "loggerhead", "whitetail", "nighthawk", "flycatcher", "rattle",
    "rattler", "gator", "racehorse", "workhorse", "packhorse", "tomcat", "shecat",
    "hellcat", "polecat", "musk", "civet", "coat", "pelt", "hide", "horn", "tusk",
    "claw", "paw", "hoof", "fin", "wing", "beak", "bill", "tail", "mane", "scale",
    "feather", "quill", "plume", "antler", "fang", "snout", "trunk", "pouch",
    "grunter", "drummer", "croaker", "puffer", "snapper_tool", "peeper", "creeper",
    "dipper", "pipit", "turnstone", "stint", "crake", "scoter", "scaups", "pochard",
    "wigeon", "smew", "shoveler", "pintail", "gadwall", "teal", "shelduck", "eider",
    "merganser", "goosander", "fulmar", "petrel", "shearwater", "booby", "gannet",
    "shag", "bittern", "spoonbill", "avocet", "stilt", "plover", "lapwing", "dotterel",
    "curlew", "whimbrel", "godwit", "redshank", "greenshank", "ruff", "snipe",
    "woodcock", "phalarope", "skua", "jaeger", "tern", "noddy", "skimmer", "guillemot",
    "razorbill", "murre", "auk", "auklet", "dovekie", "sandgrouse", "bustard",
    "jacana", "courser", "pratincole", "buttonquail", "tinamou", "hoatzin", "turaco",
    "trogon", "quetzal", "motmot", "jacamar", "puffbird", "barbet", "honeyguide",
    "wryneck", "broadbill", "pitta", "ovenbird", "woodcreeper", "antbird", "manakin",
    "cotinga", "lyrebird", "bowerbird", "bellbird", "drongo", "fantail", "shrike",
    "vireo", "waxwing", "dipper", "accentor", "dunnock", "wheatear", "whinchat",
    "stonechat", "redstart", "fieldfare", "redwing", "mistle", "whitethroat",
    "blackcap", "chiffchaff", "goldcrest", "firecrest", "nuthatch", "treecreeper",
    "chaffinch", "brambling", "greenfinch", "siskin", "linnet", "twite", "redpoll",
    "crossbill", "bullfinch", "hawfinch", "bunting", "yellowhammer", "reed",
    "grackle", "cowbird", "bobolink", "meadowlark", "tanager", "grosbeak", "junco",
    "towhee", "dickcissel", "waxbill", "munia", "weaverbird", "whydah", "myna",
    "mynah", "oxpecker", "chough", "jackdaw", "nutcracker", "rook", "treepie",
    # Creepy / gross pests / parasites / un-visual critters
    "worm", "earthworm", "flatworm", "tapeworm", "roundworm", "hookworm", "pinworm",
    "glowworm", "sandworm", "silkworm", "inchworm", "mealworm", "ringworm",
    "maggot", "grub", "larva", "pupa", "nymph", "leech", "slug", "tick", "flea",
    "louse", "mite", "chigger", "cockroach", "roach", "termite", "earwig", "aphid",
    "weevil", "bedbug", "mosquito", "gnat", "midge", "horsefly", "housefly",
    "blowfly", "gadfly", "botfly", "tsetse", "silverfish", "lamprey", "hagfish",
    "amoeba", "protozoan", "rotifer", "urchin", "polyp", "medusa",
    # Baby-talk / profanity / slurs / offensive / body-part double-entendres
    "ass", "jackass", "bitch", "cock", "pussy", "pussycat", "tit", "titmouse",
    "beaver", "piggy", "doggie", "doggy", "kitty", "horsie", "horsey", "birdie",
    "fishy", "mutt", "cur", "pooch", "coot", "cuckoo", "loon", "cougar", "vixen",
    "swine",
    # Place/nationality-sounding breed jargon
    "jersey", "guernsey", "hereford", "angus", "holstein", "friesian", "ayrshire",
    "devon", "galloway", "highland", "sussex", "cornish", "norfolk", "norwich",
    "yorkshire", "manchester", "lakeland", "bedlington", "chesapeake", "newfoundland",
    "bernese", "pyrenees", "arabian", "belgian", "persian", "siamese", "burmese",
    "maltese", "afghan", "tibetan", "scottish", "irish", "welsh", "english", "french",
    "german", "dutch", "swiss", "russian", "italian", "spanish", "australian",
    "rhodesian", "anatolian", "shetland", "clydesdale", "suffolk", "shire", "morgan",
    "gordon", "clumber", "brittany", "bordeaux", "neapolitan", "staffordshire",
    "kerry", "skye", "cairn", "airedale", "dandie", "sealyham", "havanese",
    "pekingese", "pomeranian", "abyssinian", "angora", "bengal", "manx", "lipizzan",
    "andalusian", "palomino", "appaloosa", "brahman", "brahma", "leghorn", "orpington",
    "wyandotte", "cochin", "minorca", "silkie", "bantam", "longhorn", "shorthorn",
    "potbelly", "charolais", "simmental", "limousin", "percheron", "hanoverian",
    "trakehner", "connemara", "cayuse", "brumby", "jennet", "hinny", "molly",
    # Abstract taxa / collective / generic categories (not specific individual animals)
    "animal", "creature", "critter", "beast", "brute", "fauna", "wildlife",
    "mammal", "reptile", "amphibian", "insect", "arachnid", "crustacean", "mollusk",
    "mollusc", "arthropod", "chordate", "vertebrate", "invertebrate", "rodent",
    "primate", "marsupial", "carnivore", "herbivore", "omnivore", "predator",
    "prey", "scavenger", "parasite", "pest", "vermin", "varmint", "livestock",
    "cattle", "poultry", "fowl", "waterfowl", "seabird", "songbird", "shorebird",
    "gamebird", "shellfish", "flatfish", "whitefish", "bluefish", "redfish",
    "rockfish", "groundfish", "panfish", "dogfish", "monkfish", "lungfish",
    "kingfish", "hogfish", "tilefish", "goatfish", "bonefish", "milkfish",
    "weakfish", "canine", "feline", "bovine", "equine", "ovine", "porcine",
    "cetacean", "pinniped", "ungulate", "ruminant", "biped", "quadruped",
    "hybrid", "mongrel", "stray", "albino", "mutant", "runt", "adult", "juvenile",
    "female", "male", "young", "offspring", "yearling", "weanling", "suckling",
    "fledgling", "nestling", "hatchling", "broiler", "fryer", "roaster", "layer",
    "milker", "feeder", "stocker", "capon", "barrow", "wether", "gilt", "shoat",
    "hogget", "tup", "bullock", "stirk", "pullet", "cockerel", "squab", "drake",
    "gander", "tiercel", "eyas", "haggard", "hart", "hind", "roe", "sorel",
    "smolt", "parr", "grilse", "kelt", "elver", "fingerling", "polliwog", "pollywog",
    "raptor", "waterbird", "beef", "bot", "chick", "brill", "cocker", "porker",
    "entire", "grubby", "grizzly", "mademoiselle", "orang", "gar", "reptilian",
    "woodlouse", "potto", "mina", "argentine", "goshawk", "brent", "kudu",
    "natterjack", "octopod", "sidewinder", "basset", "bream", "jaybird",
    "codfish", "silverback", "bottlenose", "lovebird",
    # Food/object-primary terms where people picture a dish/tool/colour before an animal,
    # plus `cod` which collides with everyday `card` in UK-RP non-rhotic speech!
    "perch", "sole", "flounder", "scampi", "calamari", "caviar", "kipper", "cod",
    "cardinal", "turkey",  # wait: keep turkey, cardinal!
}) - frozenset({"turkey", "cardinal"})

# Words whose animal sense is universally primary for 10-year-olds even though
# WordNet lists a non-animal sense (e.g. meat/machine/stamp/fruit) with SemCor tags
ICONIC_ANIMAL_ALLOW = frozenset({
    "bat", "duck", "chicken", "turkey", "seal", "crane", "mole", "ram", "buck",
    "cricket", "kiwi", "tuna", "shrimp", "prawn", "salmon", "trout", "crab",
    "lobster", "clam", "oyster", "mussel", "scallop", "squid", "cod", "carp",
    "sardine", "anchovy", "mackerel", "herring", "halibut", "haddock", "mullet",
    "snapper", "alpaca", "chameleon", "skunk", "canary", "gopher", "hog",
    "wildcat", "jay", "cardinal", "swallow", "robin", "sparrow", "pigeon",
    "seagull", "starling", "magpie", "wren", "finch", "lark", "skylark",
    "goldfinch", "bluebird", "blackbird", "bluejay", "kingfisher", "woodpecker",
    "hummingbird", "mockingbird", "roadrunner", "nightingale", "heron", "egret",
    "stork", "pelican", "flamingo", "albatross", "puffin", "penguin", "ostrich",
    "emu", "cassowary", "peacock", "pheasant", "quail", "partridge", "grouse",
    "mallard", "eagle", "hawk", "falcon", "osprey", "kestrel", "owl", "vulture",
    "condor", "buzzard", "raven", "crow", "parrot", "macaw", "cockatoo",
    "parakeet", "budgie", "cockatiel", "toucan", "kookaburra", "gull", "dove",
    "goose", "hen", "rooster", "swan", "bird", "fish", "marlin", "minnow",
    "tarantula", "bulldog", "chihuahua", "dachshund", "dalmatian", "labrador",
    "retriever", "greyhound", "sheepdog", "bloodhound", "foxhound", "beagle",
    "poodle", "collie", "terrier", "spaniel", "husky", "corgi", "pug", "mastiff",
    "rottweiler", "doberman", "hound", "puppy", "kitten", "tabby", "calico",
    "pony", "colt", "foal", "filly", "mare", "stallion", "mustang", "bronco",
    "donkey", "mule", "burro", "calf", "lamb", "piglet", "duckling", "gosling",
    "cub", "pup", "joey", "fawn", "tadpole", "caterpillar", "bunny",
    "goldfish", "starfish", "jellyfish", "seahorse", "swordfish", "catfish",
    "clownfish", "angelfish", "blowfish", "sailfish", "sunfish", "stingray",
    "piranha", "barracuda", "sturgeon", "guppy", "koi", "eel",
    "butterfly", "dragonfly", "firefly", "ladybug", "ladybird", "bumblebee",
    "honeybee", "grasshopper", "mantis", "cicada", "beetle", "bee", "ant",
    "moth", "wasp", "hornet", "locust", "spider", "scorpion", "centipede",
    "millipede", "snail", "octopus", "barnacle", "krill", "crawfish", "crayfish",
    "dog", "cat", "pig", "cow", "ox", "bull", "boar", "stag", "deer", "elk",
    "moose", "goat", "sheep", "horse", "fox", "wolf", "bear", "lion", "tiger",
    "monkey", "ape", "rat", "mouse", "rabbit", "hare", "jackrabbit", "frog",
    "toad", "bullfrog", "turtle", "tortoise", "lizard", "gecko", "iguana",
    "cobra", "viper", "python", "boa", "anaconda", "rattlesnake", "snake",
    "alligator", "crocodile", "caiman", "newt", "salamander", "axolotl",
    "shark", "whale", "dolphin", "orca", "beluga", "narwhal", "porpoise",
    "walrus", "manatee", "sealion", "otter", "badger", "ferret", "weasel",
    "mink", "stoat", "wolverine", "hedgehog", "porcupine", "squirrel",
    "chipmunk", "groundhog", "woodchuck", "hamster", "gerbil", "raccoon",
    "opossum", "possum", "armadillo", "anteater", "aardvark", "sloth",
    "platypus", "echidna", "kangaroo", "wallaby", "koala", "wombat", "quokka",
    "meerkat", "mongoose", "hyena", "coyote", "jackal", "dingo", "panther",
    "leopard", "cheetah", "jaguar", "puma", "bobcat", "lynx", "ocelot",
    "elephant", "rhino", "rhinoceros", "hippo", "hippopotamus", "giraffe",
    "zebra", "gazelle", "antelope", "impala", "wildebeest", "bison", "buffalo",
    "yak", "camel", "llama", "caribou", "reindeer", "tapir", "okapi", "ibex",
    "warthog", "capybara", "chinchilla", "gorilla", "chimpanzee", "chimp",
    "orangutan", "gibbon", "baboon", "lemur", "mandrill", "marmoset",
    "capuchin", "panda", "mammoth", "dinosaur", "komodo", "serpent",
})

# Gloss keywords indicating a non-animal sense is just the animal's meat, fur, wool, or constellation
DERIVED_ANIMAL_SENSE_RE = re.compile(
    r"\b(flesh|meat|fur|pelt|wool|fabric|cloth|constellation|hide|skin|eaten|food|delicacy|dish|used as food)\b",
    re.I,
)

CLADE_ANCHORS = {
    "mammal": "mammal",
    "bird": "bird",
    "fish": "fish",
    "reptile": "reptile",
    "amphibian": "amphibian",
    "insect": "insect",
    "arachnid": "arachnid",
    "crustacean": "crustacean",
    "mollusk": "mollusk",
    "domestic_dog": "dog_breed",
    "dog": "dog_breed",
    "equine": "horse_equine",
}


def build_or_load_subtlex_uk() -> dict[str, dict]:
    if not SUBTLEX_SLIM.exists():
        print(f"Extracting compact TSV from {SUBTLEX_XLSX.name} (one-time ~7s)...")
        t0 = time.time()
        NS_V = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}v"
        with zipfile.ZipFile(SUBTLEX_XLSX) as zf:
            ss: list[str] = []
            with zf.open("xl/sharedStrings.xml") as f:
                for _, elem in ET.iterparse(f, events=("end",)):
                    if elem.tag.endswith("}si"):
                        ss.append("".join(elem.itertext()))
                        elem.clear()
            want_cols = {"A", "B", "C", "D", "F", "G", "H", "K", "L", "P", "Q"}
            col_order = ["A", "B", "C", "D", "F", "G", "H", "K", "L", "P", "Q"]
            out_lines = [
                "spelling\tfreq\tcbeebies_freq\tcbbc_freq\tzipf\tcbeebies_zipf\tcbbc_zipf\tcbeebies_cd\tcbbc_cd\tdom_pos\tdom_lemma"
            ]
            row_idx = 0
            with zf.open("xl/worksheets/sheet1.xml") as f:
                for _, elem in ET.iterparse(f, events=("end",)):
                    if elem.tag.endswith("}row"):
                        row_idx += 1
                        if row_idx == 1:
                            elem.clear()
                            continue
                        vals = {}
                        for c in elem:
                            ref = c.attrib.get("r", "")
                            col = "".join(ch for ch in ref if ch.isalpha())
                            if col not in want_cols:
                                continue
                            v_el = c.find(NS_V)
                            val = v_el.text if v_el is not None and v_el.text is not None else ""
                            if c.attrib.get("t") == "s" and val:
                                val = ss[int(val)]
                            vals[col] = val
                        sp = vals.get("A", "").strip().lower()
                        if sp and sp.isalpha() and 3 <= len(sp) <= 14:
                            out_lines.append("\t".join(vals.get(k, "") for k in col_order))
                        elem.clear()
        SUBTLEX_SLIM.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        print(f"  Wrote {len(out_lines) - 1:,} rows to {SUBTLEX_SLIM.name} in {time.time() - t0:.1f}s")

    out: dict[str, dict] = {}
    with SUBTLEX_SLIM.open(encoding="utf-8") as f:
        f.readline()
        for line in f:
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 11:
                continue
            sp = cols[0]
            def fl(x: str) -> float:
                try:
                    return float(x)
                except ValueError:
                    return 0.0
            def it(x: str) -> int:
                try:
                    return int(float(x))
                except ValueError:
                    return 0
            rec = {
                "uk_freq": it(cols[1]),
                "cbeebies_freq": it(cols[2]),
                "cbbc_freq": it(cols[3]),
                "uk_zipf": fl(cols[4]),
                "cbeebies_zipf": fl(cols[5]),
                "cbbc_zipf": fl(cols[6]),
                "cbeebies_cd": it(cols[7]),
                "cbbc_cd": it(cols[8]),
                "uk_dom_pos": cols[9].lower(),
                "uk_dom_lemma": cols[10].lower(),
            }
            if sp not in out or rec["uk_freq"] > out[sp]["uk_freq"]:
                out[sp] = rec
    return out


def load_kuperman_aoa() -> dict[str, dict]:
    out: dict[str, dict] = {}
    with KUPERMAN_CSV.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            w = (row.get("Word") or "").strip().lower()
            if not w:
                continue
            def fl(key: str) -> float | None:
                v = (row.get(key) or "").strip()
                if not v or v.upper() == "NA":
                    return None
                try:
                    return float(v)
                except ValueError:
                    return None
            aoa = fl("AoA_Kup")
            aoa_lem = fl("AoA_Kup_lem")
            aoa_val = aoa if aoa is not None else aoa_lem
            pk = fl("Perc_known")
            if pk is None:
                pk = fl("Perc_known_lem")
            out[w] = {
                "aoa": aoa_val,
                "aoa_pk": pk,
                "kup_pos": (row.get("Dom_PoS_SUBTLEX") or "").strip(),
            }
    return out


def load_brysbaert_prevalence_2019() -> dict[str, dict]:
    out: dict[str, dict] = {}
    with PREVALENCE_TXT.open(encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 5:
                continue
            w = parts[0].strip().lower()
            try:
                out[w] = {
                    "prev_pk": float(parts[1]),
                    "prev_nobs": int(parts[2]),
                    "prev_z": float(parts[3]),
                    "us_zipf": float(parts[4]),
                }
            except ValueError:
                continue
    return out


def extract_wordnet_animals() -> dict[str, dict]:
    """Parse Princeton WordNet `data.noun` + `index.noun` directly from wordnet.zip.
    Traverses `animal.n.01` cleanly and checks SemCor `tagsense_cnt` to detect
    true non-animal homographs vs derived meat/fur/wool senses."""
    with zipfile.ZipFile(WN_ZIP) as zf:
        data_lines = zf.read("wordnet/data.noun").decode("utf-8").splitlines()
        index_lines = zf.read("wordnet/index.noun").decode("utf-8").splitlines()

    lemma_info: dict[str, tuple[int, list[str]]] = {}
    for line in index_lines:
        if not line or line.startswith(" "):
            continue
        parts = line.split()
        lemma = parts[0].lower()
        synset_cnt = int(parts[2])
        p_cnt = int(parts[3])
        tagsense_cnt = int(parts[4 + p_cnt + 1])
        off_start = 4 + p_cnt + 2
        lemma_info[lemma] = (tagsense_cnt, parts[off_start : off_start + synset_cnt])

    synsets: dict[str, dict] = {}
    for line in data_lines:
        if not line or line.startswith(" "):
            continue
        meta, _, gloss = line.partition("|")
        parts = meta.split()
        offset = parts[0]
        w_cnt = int(parts[3], 16)
        words = []
        idx = 4
        for _ in range(w_cnt):
            words.append(parts[idx].lower())
            idx += 2
        p_cnt = int(parts[idx])
        idx += 1
        hyponyms = []
        for _ in range(p_cnt):
            sym = parts[idx]
            tgt = parts[idx + 1]
            pos = parts[idx + 2]
            idx += 4
            if pos == "n" and sym in ("~", "~i"):
                hyponyms.append(tgt)
        synsets[offset] = {"words": words, "hyponyms": hyponyms, "gloss": gloss.strip()}

    root_off = lemma_info["animal"][1][0]
    assert "voluntary movement" in synsets[root_off]["gloss"]

    HARD_PRUNE_NODES = {
        "hominid", "homo", "human", "australopithecine", "pithecanthropus",
        "protozoan", "microorganism", "rotifer", "cnidarian", "coelenterate", "sponge",
        "bryozoan", "nematode", "platyhelminth", "flatworm", "tapeworm", "fluke",
        "annelid", "worm", "echinoderm", "tunicate",
        "louse", "flea", "tick", "mite", "cockroach", "termite", "mosquito", "aphid",
        "weevil", "earwig", "bedbug", "slug", "leech", "lamprey", "hagfish",
        "fictional_animal", "mythical_monster", "imaginary_being",
    }
    ROLE_BRANCH_SKIP = {
        "domestic_animal", "work_animal", "draft_animal", "pack_animal",
        "livestock", "game", "prey", "predator", "scavenger", "pest", "vermin",
        "parasite", "pet", "stray", "mutant", "hybrid", "young", "adult",
        "female", "male", "captive", "mate", "migrator", "homeotherm", "poikilotherm",
        "food_fish", "game_fish", "rough_fish", "panfish", "bottom_fish", "groundfish",
    }

    hard_pruned_offs: set[str] = set()
    for off, s in synsets.items():
        if any(w in HARD_PRUNE_NODES for w in s["words"]):
            dq = deque([off])
            while dq:
                u = dq.popleft()
                if u in hard_pruned_offs:
                    continue
                hard_pruned_offs.add(u)
                for v in synsets[u]["hyponyms"]:
                    dq.append(v)

    for iconic_off in lemma_info.get("starfish", (0, []))[1]:
        hard_pruned_offs.discard(iconic_off)

    visited: dict[str, str] = {}
    bq = deque([(root_off, "other")])
    while bq:
        u, clade = bq.popleft()
        if u in hard_pruned_offs:
            continue
        s = synsets[u]
        if u != root_off and any(w in ROLE_BRANCH_SKIP for w in s["words"]):
            continue
        cur_clade = clade
        for w in s["words"]:
            if w in CLADE_ANCHORS:
                cur_clade = CLADE_ANCHORS[w]
                break
        if u in visited:
            continue
        visited[u] = cur_clade
        for v in s["hyponyms"]:
            bq.append((v, cur_clade))

    candidates: dict[str, dict] = {}
    for off, clade in visited.items():
        s = synsets[off]
        for w in s["words"]:
            if not ASCII_WORD_RE.match(w):
                continue
            tagsense_cnt, senses = lemma_info.get(w, (0, []))
            try:
                rank = senses.index(off) + 1
            except ValueError:
                rank = 99

            # Check whether ANY higher-ranked sense is a genuinely SemCor-attested NON-ANIMAL sense
            # (ignoring senses that are themselves animals OR meat/fur/wool/constellation derivatives)
            strong_non_animal_prior = False
            for prev_idx in range(min(rank - 1, len(senses))):
                prev_off = senses[prev_idx]
                if prev_off in visited:
                    continue
                prev_gloss = synsets.get(prev_off, {}).get("gloss", "")
                if DERIVED_ANIMAL_SENSE_RE.search(prev_gloss):
                    continue
                # If sense #1 is genuinely SemCor-attested OR there is a strong non-animal sense #1
                if (prev_idx + 1) <= max(1, tagsense_cnt):
                    strong_non_animal_prior = True
                    break

            prev = candidates.get(w)
            if prev is None or rank < prev["wn_sense_rank"]:
                candidates[w] = {
                    "word": w,
                    "wn_sense_rank": rank,
                    "wn_tagsense": tagsense_cnt,
                    "wn_total_senses": len(senses),
                    "strong_non_animal_prior": strong_non_animal_prior,
                    "wn_clade": clade,
                    "wn_gloss": s["gloss"][:120],
                }
    return candidates


def build_animal_dataset() -> tuple[list[dict], dict[str, int]]:
    wn_animals = extract_wordnet_animals()
    subtlex_uk = build_or_load_subtlex_uk()
    kuperman = load_kuperman_aoa()
    prevalence = load_brysbaert_prevalence_2019()
    brys = load_brysbaert(RAW_DIR / "brysbaert_concreteness.tsv")
    cmu = load_cmudict(RAW_DIR / "cmudict.dict")

    # Modern / baby / everyday single-word animals absent from 2012 WordNet 3.1 `animal.n.01`
    SUPPLEMENT_ANIMALS = {
        "rhino": "mammal", "hippo": "mammal", "chimp": "mammal", "orca": "mammal",
        "beluga": "mammal", "narwhal": "mammal", "meerkat": "mammal", "quokka": "mammal",
        "capybara": "mammal", "axolotl": "amphibian", "corgi": "dog_breed", "husky": "dog_breed",
        "pug": "dog_breed", "budgie": "bird", "clownfish": "fish", "angelfish": "fish",
        "sealion": "mammal", "duckling": "bird", "gosling": "bird", "piglet": "mammal",
        "owlet": "bird", "eaglet": "bird", "joey": "mammal", "puppy": "dog_breed",
        "kitten": "mammal", "lamb": "mammal", "calf": "mammal", "foal": "horse_equine",
        "colt": "horse_equine", "filly": "horse_equine", "mare": "horse_equine",
        "stallion": "horse_equine", "pony": "horse_equine", "bunny": "mammal",
        "fawn": "mammal", "cub": "mammal", "pup": "mammal", "tadpole": "amphibian",
        "caterpillar": "insect", "mammoth": "mammal", "dinosaur": "reptile",
        "tabby": "mammal", "calico": "mammal", "hound": "dog_breed",
        "retriever": "dog_breed", "labrador": "dog_breed", "dalmatian": "dog_breed",
        "bulldog": "dog_breed", "greyhound": "dog_breed", "sheepdog": "dog_breed",
        "terrier": "dog_breed", "spaniel": "dog_breed", "poodle": "dog_breed",
        "beagle": "dog_breed", "collie": "dog_breed", "dachshund": "dog_breed",
        "chihuahua": "dog_breed", "mastiff": "dog_breed", "rottweiler": "dog_breed",
        "doberman": "dog_breed", "jackrabbit": "mammal", "woodchuck": "mammal",
        "groundhog": "mammal", "cockatiel": "bird", "goldfish": "fish",
        "starfish": "mollusk", "jellyfish": "mollusk", "seahorse": "fish",
        "swordfish": "fish", "catfish": "fish", "sailfish": "fish", "stingray": "fish",
        "piranha": "fish", "barracuda": "fish", "marlin": "fish", "minnow": "fish",
        "guppy": "fish", "koi": "fish", "kingfisher": "bird", "woodpecker": "bird",
        "hummingbird": "bird", "mockingbird": "bird", "roadrunner": "bird",
        "bluejay": "bird", "bluebird": "bird", "blackbird": "bird", "goldfinch": "bird",
        "skylark": "bird", "seagull": "bird", "butterfly": "insect", "dragonfly": "insect",
        "firefly": "insect", "ladybug": "insect", "ladybird": "insect",
        "bumblebee": "insect", "honeybee": "insect", "grasshopper": "insect",
        "tarantula": "arachnid", "rattlesnake": "reptile", "bullfrog": "amphibian",
        "crawfish": "crustacean", "crayfish": "crustacean", "centipede": "insect",
        "millipede": "insect", "komodo": "reptile", "stegosaurus": "reptile",
        "triceratops": "reptile", "brontosaurus": "reptile", "pterodactyl": "reptile",
    }
    for w, cl in SUPPLEMENT_ANIMALS.items():
        if w not in wn_animals:
            wn_animals[w] = {
                "word": w,
                "wn_sense_rank": 1,
                "wn_tagsense": 0,
                "wn_total_senses": 1,
                "strong_non_animal_prior": False,
                "wn_clade": cl,
                "wn_gloss": "(common English animal supplement)",
            }

    other_slots: dict[str, str] = {}
    for sname, fname in [("prep", "prep.txt"), ("adj", "adj.txt"), ("verb", "verb.txt"), ("verb_intr", "verb_intr.txt")]:
        p = GEN_DIR / fname
        if p.exists():
            for w in p.read_text(encoding="utf-8").splitlines():
                other_slots[w] = sname

    v03_nouns = (GEN_DIR / "noun.txt").read_text(encoding="utf-8").splitlines()
    v03_anim_set = set(v03_nouns[:275])
    v03_all_noun_idx = {w: i for i, w in enumerate(v03_nouns)}

    rows: list[dict] = []
    rejected: dict[str, int] = {}

    def rej(r: str) -> None:
        rejected[r] = rejected.get(r, 0) + 1

    for w, wn in wn_animals.items():
        if w in SURGICAL_EXCLUDES:
            rej("surgical_exclude")
            continue
        if w.endswith(("ed", "ing")):
            rej("ed_ing_suffix")
            continue
        if not is_valid_orthography(w) or is_uk_us_divergent(w) or not is_safe(w):
            rej("safety_or_uk_us_banned")
            continue
        if w.endswith("s") and w not in ALLOWED_ANIMAL_S_NOUNS:
            rej("ends_with_s")
            continue
        if w in other_slots:
            rej(f"in_{other_slots[w]}_slot")
            continue

        # Homograph gate: reject words whose primary WordNet sense is a non-animal (unless explicitly iconic animal)
        if wn["strong_non_animal_prior"] and w not in ICONIC_ANIMAL_ALLOW:
            rej("non_animal_primary_homograph")
            continue

        uk = subtlex_uk.get(w, {})
        kup = kuperman.get(w, {})
        prev = prevalence.get(w, {})
        br = brys.get(w)

        aoa = kup.get("aoa")
        aoa_pk = kup.get("aoa_pk")
        cbbc_freq = uk.get("cbbc_freq", 0)
        cbeebies_freq = uk.get("cbeebies_freq", 0)
        cbbc_zipf = uk.get("cbbc_zipf", 0.0)
        cbeebies_zipf = uk.get("cbeebies_zipf", 0.0)
        cbbc_cd = uk.get("cbbc_cd", 0)
        cbeebies_cd = uk.get("cbeebies_cd", 0)
        kids_freq = cbbc_freq + cbeebies_freq
        kids_cd = cbbc_cd + cbeebies_cd
        kids_zipf = max(cbbc_zipf, cbeebies_zipf)
        uk_zipf = uk.get("uk_zipf", 0.0)
        uk_dom_pos = uk.get("uk_dom_pos", "")

        prev_pk = prev.get("prev_pk")
        us_zipf = prev.get("us_zipf", 0.0)
        conc_m = br["conc"] if br else None
        conc_sd = br["conc_sd"] if br else None
        brys_pk = br["pk"] if br else None
        brys_pos = br["pos"] if br else ""

        # Reject words that are primarily non-nouns (verbs/adjs) unless explicitly iconic
        if w not in ICONIC_ANIMAL_ALLOW:
            if uk_dom_pos not in ("", "noun", "name") and brys_pos not in ("Noun",):
                rej("non_noun_pos")
                continue
        if conc_m is not None and conc_m < 3.55:
            rej("low_concreteness")
            continue

        strict_pk = prev_pk if prev_pk is not None else (brys_pk if brys_pk is not None else (aoa_pk or 0.0))

        # ------------------------------------------------------------------
        # 10-YEAR-OLD RECOGNIZABILITY MULTI-SIGNAL RULE (UK + US balanced!)
        #   Path A (Direct Kuperman AoA — US acquisition):
        #     - AoA <= 10.5 AND known >= 85%
        #     - OR AoA <= 10.0 AND kids_cd >= 5 AND known >= 60% (e.g. kookaburra, dormouse, sailfish)
        #   Path B (SUBTLEX-UK CBBC & CBeebies — UK kids' TV verified!):
        #     - >= 6 distinct CBBC/CBeebies episodes AND (prev_pk >= 0.65 OR (prev_pk is None AND kids_cd >= 8))
        #     - OR >= 12 distinct CBBC/CBeebies episodes AND prev_pk >= 0.40 (e.g. capybara, caiman)
        #     - OR >= 3 distinct CBBC/CBeebies episodes AND strict_pk >= 0.84 AND (AoA is None OR AoA <= 12.0)
        #     - OR >= 4 distinct CBBC/CBeebies episodes AND kids_freq >= 25 AND strict_pk >= 0.88 (e.g. osprey)
        #   Path C (Brysbaert 2019 Prevalence — Rare-in-TV but Universally Known Concrete Animal):
        #     - Prevalence Pknown >= 0.90 AND Concrete >= 4.20 AND (AoA is None or AoA <= 12.0)
        #       AND (kids_freq >= 1 OR us_zipf >= 2.2 OR uk_zipf >= 2.2)
        # ------------------------------------------------------------------
        path_a = (
            (aoa is not None and aoa <= 10.5 and strict_pk >= 0.85)
            or (aoa is not None and aoa <= 10.0 and kids_cd >= 5 and strict_pk >= 0.60)
            or (aoa is not None and aoa <= 10.5 and kids_cd >= 3 and strict_pk >= 0.80)
        )
        path_b = (
            (kids_cd >= 6 and prev_pk is not None and prev_pk >= 0.65)
            or (kids_cd >= 8 and prev_pk is None and (uk_dom_pos == "noun" or w in ICONIC_ANIMAL_ALLOW) and w not in {"pipistrelle"})
            or (kids_cd >= 12 and prev_pk is not None and prev_pk >= 0.40)
            or (kids_cd >= 3 and strict_pk >= 0.84 and (aoa is None or aoa <= 12.0))
            or (kids_cd >= 4 and kids_freq >= 25 and strict_pk >= 0.88)
        )
        path_c = (
            prev_pk is not None and prev_pk >= 0.90
            and (conc_m is None or conc_m >= 4.20)
            and (aoa is None or aoa <= 12.0)
            and (kids_freq >= 1 or us_zipf >= 2.2 or uk_zipf >= 2.2)
        )

        if not (path_a or path_b or path_c):
            rej("below_10yo_threshold")
            continue

        # Composite 10-Year-Old Animal Recognizability + Visual Vividness Score
        eff_aoa = aoa if aoa is not None else (8.5 if kids_cd >= 15 else 10.0)
        aoa_pts = max(0.0, 12.5 - eff_aoa) * 2.8
        kids_pts = min(16.0, kids_zipf * 3.2) + min(9.0, math.log1p(kids_cd) * 2.3)
        prev_pts = (strict_pk - 0.70) * 30.0
        conc_pts = ((conc_m or 4.6) - 4.0) * 6.0 - ((conc_sd or 0.6) * 2.5)
        len_pen = max(0, len(w) - 7) * 0.9
        score = aoa_pts + kids_pts + prev_pts + conc_pts - len_pen

        paths = "".join(["A" if path_a else "", "B" if path_b else "", "C" if path_c else ""])
        rows.append({
            "word": w,
            "score": round(score, 2),
            "paths": paths,
            "clade": wn["wn_clade"],
            "wn_rank": wn["wn_sense_rank"],
            "aoa": round(aoa, 2) if aoa is not None else None,
            "kids_freq": kids_freq,
            "kids_cd": kids_cd,
            "cbbc_zipf": round(cbbc_zipf, 2),
            "cbeebies_zipf": round(cbeebies_zipf, 2),
            "prev_pk": round(prev_pk, 3) if prev_pk is not None else None,
            "us_zipf": round(us_zipf, 2),
            "uk_zipf": round(uk_zipf, 2),
            "conc_m": round(conc_m, 2) if conc_m is not None else None,
            "conc_sd": round(conc_sd, 2) if conc_sd is not None else None,
            "in_cmu": w in cmu,
            "in_brys": br is not None,
            "v03_status": (
                "in_v03_anim" if w in v03_anim_set
                else f"leaked_noun_#{v03_all_noun_idx[w]}" if w in v03_all_noun_idx
                else "new_discovery"
            ),
            "gloss": wn["wn_gloss"],
        })

    rows.sort(key=lambda r: (-r["score"], r["word"]))
    return rows, rejected


def main() -> None:
    t0 = time.time()
    rows, rejected = build_animal_dataset()

    out_tsv = GEN_DIR / "animals_scored.tsv"
    cols = [
        "rank", "word", "score", "paths", "clade", "wn_rank", "aoa",
        "kids_freq", "kids_cd", "cbbc_zipf", "cbeebies_zipf",
        "prev_pk", "us_zipf", "uk_zipf", "conc_m", "conc_sd", "in_cmu", "in_brys", "v03_status", "gloss",
    ]
    lines = ["\t".join(cols)]
    for i, r in enumerate(rows, 1):
        vals = [str(i)] + ["" if r[c] is None else str(r[c]) for c in cols[1:]]
        lines.append("\t".join(vals))
    out_tsv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    v03_nouns = (GEN_DIR / "noun.txt").read_text(encoding="utf-8").splitlines()
    v03_anim_set = set(v03_nouns[:275])
    new_set = {r["word"] for r in rows}

    print(f"=== 10-YEAR-OLD ANIMAL LEXICON AUDIT ({len(rows)} REAL ANIMALS in {time.time() - t0:.1f}s) ===")
    print("Rejection breakdown:", dict(sorted(rejected.items(), key=lambda x: -x[1])))
    by_clade: dict[str, int] = {}
    for r in rows:
        by_clade[r["clade"]] = by_clade.get(r["clade"], 0) + 1
    print("Clade breakdown:", dict(sorted(by_clade.items(), key=lambda x: -x[1])))
    print(f"In Brysbaert concreteness: {sum(r['in_brys'] for r in rows)}/{len(rows)} | In CMUdict: {sum(r['in_cmu'] for r in rows)}/{len(rows)}")

    print("\nSpot-check user examples:")
    by_w = {r["word"]: (i + 1, r) for i, r in enumerate(rows)}
    for ex in ["marlin", "robin", "minnow", "kingfisher", "tarantula", "bulldog", "narwhal", "meerkat", "dragonfly", "seahorse", "capybara", "platypus", "chameleon", "alpaca", "toucan", "warthog"]:
        if ex in by_w:
            rk, r = by_w[ex]
            print(f"  ✓ #{rk:3d} {ex:12s} | paths={r['paths']:3s} | AoA={str(r['aoa']):>5s} | kidsCD={r['kids_cd']:4d} | prevPK={str(r['prev_pk']):>5s} | conc={str(r['conc_m']):>4s} | {r['v03_status']}")
        else:
            print(f"  ✗ {ex:12s} NOT IN LIST!")

    leaked = [r for r in rows if r["v03_status"].startswith("leaked_noun_")]
    brand_new = [r for r in rows if r["v03_status"] == "new_discovery"]
    dropped = sorted(v03_anim_set - new_set)

    print(f"\nComparison vs current v0.3 N_ANIM ({len(v03_anim_set)}):")
    print(f"  Kept in BOTH                     : {len(v03_anim_set & new_set)}")
    print(f"  Animals rescued from N_OBJ/tail  : {len(leaked)}")
    print(f"  Brand-new animals discovered     : {len(brand_new)}")
    print(f"  In v0.3 N_ANIM but dropped here  : {len(dropped)} -> {', '.join(dropped)}")

    print(f"\nALL {len(leaked)} animals rescued from N_OBJ/tail:")
    print("  ", ", ".join(r["word"] for r in leaked))

    print(f"\nALL {len(brand_new)} brand-new animals discovered:")
    print("  ", ", ".join(r["word"] for r in brand_new))

    print("\nBottom 45 of qualified list (boundary precision check):")
    for i, r in enumerate(rows[-45:], len(rows) - 44):
        print(f"  #{i:3d} {r['word']:14s} | sc={r['score']:5.1f} | {r['paths']:3s} | AoA={str(r['aoa']):>5s} | kidsCD={r['kids_cd']:3d} | prev={str(r['prev_pk']):>5s} | conc={str(r['conc_m']):>4s} | {r['clade']}")


if __name__ == "__main__":
    main()
