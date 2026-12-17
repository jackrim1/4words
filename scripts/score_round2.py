"""Round 2 Word Scoring Engine: Pure Merit-Ranked Top Scorers for Land, Remainder for Ocean.

Fixes all 3 issues discovered in Round 1:
  1. Positive / neutral / vivid adjectives only (strips dark/gloomy/negative/nationality/un-* adjs)
     while keeping A_stats's strong brevity + spoken-frequency dominance.
  2. Strictly TRANSITIVE verbs only (strips intransitive verbs like swayed/roamed/faded/wobbled
     and narrow/denominal/modal-inflated verbs like sided/roofed/canned/willed).
  3. Pure top-scoring 4,700 nouns overall -> Land; next 3,800 -> Ocean (zero artificial
     carve-outs, zero /usr/share/dict/web2 gibberish, strong concreteness + brevity + frequency
     so Land is overwhelmingly short, familiar, vivid physical things).

Produces two candidates in data/eval/experiments/:
  - R2_ed_only    : 750 Adj x 600 regular -ed transitive verbs x 4700 Land / 3800 Ocean Nouns
  - R2_with_irreg : 750 Adj x 600 transitive verbs (~545 -ed + ~55 short unambiguous irregulars)
                    x 4700 Land / 3800 Ocean Nouns
"""

from __future__ import annotations

import csv
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_adjs import CORE_PRIME_ADJS, SECONDARY_ADJS
from build_nouns import OBJECT_PRIORITY
from build_verbs import EXTRA_VERB_BLOCKLIST, TRANSITIVE_ED_VERBS
from score_experiments import (
    EXTRA_HUMAN_OR_ABSTRACT_NOUNS,
    HIGH_VERSATILITY_ADJS,
    HIGH_VERSATILITY_VERBS,
    VOWEL_PHONES,
    brevity_points,
    freq_points,
    is_valid_irreg_verb,
    known_points,
    load_brysbaert,
    verb_brys_lookup,
)
from word_filters import (
    deduplicate_phonetic,
    is_safe,
    is_uk_us_divergent,
    is_valid_adj,
    is_valid_noun,
    is_valid_verb,
    load_cmudict,
)

CMU = ROOT / "data/raw/cmudict.dict"
ANIMALS_FILE = ROOT / "data/generated/animals.txt"
EXP_ROOT = ROOT / "data/eval/experiments"

# Strictly negative, dark, gloomy, unpleasant, clinical, nationality, or religion adjectives
BANNED_BAD_TONE_ADJS = {
    # Dark / negative / gloomy / insulting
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
    "unborn", "uncut", "unclean", "unhappy", "unlucky", "unfair", "unsafe", "unsure",
    "unwise", "untrue", "unreal", "unwell", "unfit", "unkind", "unjust", "unruly",
    "untidy", "unseen", "unheard", "unknown", "unused", "unpaid", "unworthy",
    "nasty", "evil", "angry", "sad", "grim", "glum", "bleak", "dreary", "gloomy",
    "gross", "slimy", "scary", "creepy", "spooky", "eerie", "weird", "greedy",
    "stingy", "selfish", "petty", "bossy", "crabby", "cranky", "grumpy", "moody",
    "pushy", "snobby", "bratty", "whiny", "needy", "clingy", "shady", "fishy",
    "dodgy", "phony", "fake", "bogus", "lousy", "crappy", "trashy", "tacky",
    "soggy", "boggy", "moldy", "musty", "junky", "mangy", "sketchy", "touchy",
    "prissy", "icky", "yucky", "bad", "worse", "worst", "wrong", "sorry", "guilty",
    "ashamed", "afraid", "scared", "lonely", "lonesome", "poor", "broke", "cheap",
    "harsh", "fierce", "savage", "violent", "bitter", "stale", "rancid", "putrid",
    "sour", "bleak", "gaunt", "scrawny", "ugly", "dumb", "stupid", "foolish",
    "fickle", "trivial", "moot", "ajar", "euro", "feline", "canine", "bovine", "equine",
    "conic", "baroque", "cyclic", "orbital", "rotary", "modular", "botanic", "awash",
    "aloft", "akin", "bygone", "comely", "demure", "bespoke", "curt", "corky",
    "windup", "inlaid", "laidback", "culinary", "optical", "thermal", "colonial",
    "atomic", "cubic", "concave", "convex", "piquant", "plenary", "pluvial", "ovoid",
    "fugal", "ionic", "metric", "numeric", "linear", "optic", "focal", "primal",
    "prodigal", "profuse", "paltry", "garish", "gaudy", "lurid", "meager", "oblique",
    "pompous", "pungent", "staid", "reedy", "natty", "bonny", "briny", "tufty",
    "roasty", "flinty", "glowy", "beachy", "blocky", "bookish", "cryptic", "livid",
    "marital", "sexual", "racial", "ethnic", "tribal", "mental", "verbal", "oral",
    "nasal", "penal", "venal", "fatal", "fetal", "natal", "total", "vital",
    "male", "female", "human", "mortal", "racial", "civil", "legal", "penal",
    # Nationalities / religions / demographics (stay globally neutral)
    "roman", "greek", "latin", "celtic", "nordic", "french", "german", "spanish",
    "british", "english", "american", "irish", "scottish", "welsh", "dutch", "swiss",
    "italian", "russian", "chinese", "japanese", "korean", "indian", "asian", "african",
    "european", "arabic", "persian", "turkish", "polish", "swedish", "danish", "norwegian",
    "finnish", "mexican", "canadian", "brazilian", "cuban", "egyptian", "mayan", "aztec",
    "jewish", "muslim", "islamic", "christian", "catholic", "hindu", "buddhist", "biblical",
    "hebrew", "soviet", "nazi", "fascist", "liberal", "federal", "national", "political",
    "military", "nuclear", "medical", "surgical", "dental", "chronic", "acute",
    "pregnant", "sterile", "virgin", "single", "married", "divorced", "widowed",
    "naked", "nude", "bare", "raw", "wet", "moist", "hot", "sexy", "horny",
}

# Strictly banned intransitive, narrow denominal, modal-stem, or awkward verbs
BANNED_BAD_VERBS = EXTRA_VERB_BLOCKLIST | {
    # Modal-stem / narrow denominal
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
    "abandoned", "confused", "forced", "trapped", "busted", "screwed",
    # Intransitive / non-object verbs (fail "The otter [verb] the teapot")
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
    "dwelt", "leaned", "mattered", "occurred", "referred", "seemed", "tended",
    "wished", "hoped", "dreamed", "dared", "needed", "wanted",  # keep needed/wanted? actually needed/wanted ARE transitive!
} - {"needed", "wanted", "wished", "tended"}

# Short, unambiguous, transitive irregular past-tense verbs (zero present/noun/adj homographs)
CLEAN_IRREGULAR_TRANSITIVE = [
    "found", "built", "caught", "bought", "brought", "held", "kept", "made",
    "sold", "took", "gave", "sent", "wore", "drew", "threw", "hid", "dug",
    "fed", "wrote", "chose", "broke", "shook", "drove", "flew", "paid",
    "taught", "won", "knew", "grew", "heard", "lent", "spent", "swept",
    "stole", "froze", "wove", "flung", "swung", "rode", "tore", "struck",
    "drank", "sank", "rang", "sang", "forgot", "forgave", "began", "met",
    "ate", "blew", "told", "rebuilt", "remade", "undid", "outgrew", "overtook",
]

# Extra human-role, slang, dark, or abstract nouns caught in Round 1 samples
EXTRA_BAD_NOUNS_R2 = EXTRA_HUMAN_OR_ABSTRACT_NOUNS | {
    "rapper", "slob", "hijacker", "florist", "bookworm", "housemaster",
    "testosterone", "firepower", "hazmat", "sangria", "mayhem", "nonhuman",
    "squeezer", "skid", "vibe", "poll", "regime", "trouble", "value",
    "pursuit", "skill", "trip", "ban", "interim", "brilliance", "subzero",
    "amateur", "exterminator", "townsman", "cynic", "stowaway", "moneyman",
    "archdeacon", "deterrent", "botulism", "suppressor", "theorist", "restorer",
    "descendent", "blindside", "intelligence", "subsidy", "sulfite", "homage",
    "rematch", "perfection", "hydration", "pressure", "murder", "crime",
    "guilt", "shame", "grief", "pain", "fear", "hate", "rage", "fury",
    "wrath", "envy", "greed", "sloth", "pride", "sin", "vice", "doom",
    "gloom", "dread", "panic", "chaos", "crisis", "fraud", "scam", "hoax",
    "lie", "myth", "rumor", "gossip", "scandal", "shame", "blame", "curse",
    "jinx", "plague", "blight", "rot", "decay", "filth", "muck", "scum",
    "trash", "junk", "scrap", "debris", "rubble", "ruin", "wreck", "crash",
    "smash", "blast", "shock", "jolt", "blow", "punch", "kick", "slap",
    "bite", "sting", "burn", "scar", "bruise", "cut", "gash", "sore",
    "ache", "cramp", "spasm", "cough", "sneeze", "snore", "burp", "fart",
    "puke", "vomit", "drool", "spit", "sweat", "tear", "blood", "gore",
    "pus", "scab", "wart", "mole", "zit", "rash", "hive", "boil", "cyst",
    "lump", "bump", "swelling", "bruise", "sprain", "strain", "fracture",
    "drug", "pill", "dose", "shot", "jab", "needle", "syringe", "poison",
    "toxin", "venom", "acid", "alkali", "bleach", "ammonia", "chlorine",
    "cyanide", "arsenic", "mercury", "asbestos", "radon", "uranium", "plutonium",
    "prison", "jail", "cell", "cage", "dungeon", "gallows", "noose", "guillotine",
    "grave", "tomb", "crypt", "vault", "coffin", "casket", "urn", "hearse",
    "morgue", "autopsy", "corpse", "cadaver", "skeleton", "skull", "zombie",
    "vampire", "demon", "devil", "satan", "hell", "hades", "abyss", "void",
    "war", "battle", "fight", "brawl", "duel", "feud", "riot", "revolt",
    "coup", "raid", "siege", "ambush", "strike", "attack", "assault", "abuse",
    "theft", "robbery", "burglary", "arson", "treason", "perjury", "bribery",
    "bribe", "ransom", "blackmail", "extortion", "smuggling", "piracy", "mutiny",
    "slavery", "bondage", "torture", "torment", "agony", "misery", "sorrow",
    "despair", "anguish", "trauma", "phobia", "mania", "psychosis", "neurosis",
    "dementia", "amnesia", "coma", "seizure", "stroke", "aneurysm", "embolism",
    "tumor", "cancer", "leukemia", "lymphoma", "melanoma", "sarcoma", "carcinoma",
    "asthma", "allergy", "eczema", "psoriasis", "arthritis", "gout", "ulcer",
    "hernia", "anemia", "jaundice", "malaria", "cholera", "typhoid", "tetanus",
    "rabies", "measles", "mumps", "rubella", "polio", "smallpox", "anthrax",
    "ebola", "aids", "hiv", "herpes", "syphilis", "gonorrhea", "chlamydia",
    "abortion", "miscarriage", "stillbirth", "autism", "down", "retardation",
    "alcohol", "beer", "wine", "vodka", "whiskey", "rum", "gin", "tequila",
    "brandy", "bourbon", "scotch", "cognac", "absinthe", "champagne", "prosecco",
    "cider", "ale", "lager", "stout", "mead", "sake", "martini", "margarita",
    "mojito", "daiquiri", "mimosa", "cocktail", "liquor", "booze", "hangover",
    "tobacco", "cigar", "cigarette", "nicotine", "vape", "ashtray", "snuff",
    "marijuana", "cannabis", "weed", "hash", "cocaine", "heroin", "opium",
    "morphine", "codeine", "fentanyl", "meth", "ecstasy", "lsd", "ketamine",
    "steroid", "valium", "xanax", "prozac", "viagra", "cialis", "laxative",
    "enema", "suppository", "catheter", "speculum", "tampon", "condom", "dildo",
    "porn", "smut", "erotica", "fetish", "kink", "orgy", "incest", "sodomy",
    "adultery", "affair", "divorce", "alimony", "custody", "lawsuit", "verdict",
    "sentence", "parole", "probation", "felony", "misdemeanor", "infraction",
    "tax", "tariff", "debt", "loan", "mortgage", "bankruptcy", "foreclosure",
    "deficit", "recession", "inflation", "unemployment", "poverty", "famine",
    "drought", "flood", "tsunami", "earthquake", "hurricane", "tornado", "blizzard",
    "avalanche", "landslide", "mudslide", "wildfire", "inferno", "explosion",
    "disaster", "catastrophe", "calamity", "tragedy", "accident", "collision",
    "wreckage", "casualty", "fatality", "victim", "survivor", "refugee", "orphan",
    "widow", "widower", "beggar", "pauper", "vagrant", "hobo", "tramp", "bum",
    # Everyday verbs/interjections/abstracts that read awkwardly as nouns
    "deal", "fact", "idea", "kind", "part", "side", "sort", "type", "way",
    "thing", "stuff", "item", "unit", "form", "mode", "role", "rule", "term",
    "case", "base", "rate", "rank", "mark", "sign", "note", "name", "word",
    "line", "list", "plan", "goal", "aim", "end", "start", "stop", "rest",
    "wait", "stay", "move", "turn", "step", "jump", "fall", "drop", "rise",
    "lift", "push", "pull", "hold", "grip", "grab", "slip", "trip", "skip",
    "hop", "leap", "run", "jog", "walk", "hike", "ride", "drive", "fly",
    "swim", "dive", "sail", "row", "surf", "ski", "skate", "climb", "crawl",
    "roll", "spin", "twist", "bend", "fold", "wrap", "pack", "load", "dump",
    "pour", "drip", "leak", "flow", "rush", "gush", "splash", "spray", "mist",
    "help", "care", "love", "like", "want", "need", "wish", "hope", "luck",
    "fate", "doom", "chance", "risk", "bet", "deal", "swap", "trade", "sale",
    "buy", "cost", "fee", "fine", "bill", "pay", "wage", "rent", "tip",
    "gift", "prize", "award", "bonus", "perk", "gain", "loss", "win", "draw",
    "tie", "match", "game", "play", "fun", "joy", "glee", "bliss", "peace",
    "calm", "ease", "grace", "charm", "wit", "zest", "pep", "vim", "vigor",
    "force", "power", "might", "strength", "energy", "speed", "pace", "tempo",
    "time", "age", "era", "epoch", "year", "month", "week", "day", "hour",
    "minute", "second", "moment", "instant", "past", "future", "now", "today",
    "tonight", "morning", "noon", "evening", "night", "midnight", "dawn", "dusk",
    "truth", "sense", "mind", "soul", "spirit", "mood", "tone", "style",
    "taste", "smell", "scent", "odor", "sound", "noise", "voice", "speech",
    "talk", "chat", "call", "shout", "yell", "cry", "laugh", "smile", "grin",
    "frown", "gaze", "stare", "glance", "look", "view", "sight", "scene",
    "show", "act", "play", "drama", "comedy", "opera", "ballet", "dance",
    "song", "tune", "hymn", "chant", "choir", "band", "jam", "gig", "tour",
}


def build_adjs_r2(brys: dict, cmu: dict, target: int = 750) -> list[str]:
    pool: set[str] = set()
    for w in CORE_PRIME_ADJS + SECONDARY_ADJS:
        if is_valid_adj(w) and w not in BANNED_BAD_TONE_ADJS:
            pool.add(w)
    for w, d in brys.items():
        if (
            d["pos"] == "Adjective"
            and d["pk"] >= 0.90
            and d["freq"] >= 10
            and is_valid_adj(w)
            and w not in BANNED_BAD_TONE_ADJS
        ):
            # Exclude un-* negative prefixes unless explicitly friendly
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
        bp = brevity_points(w, cmu) * 1.15  # Strong brevity weight (A_stats lesson!)
        pos_pts = 8.0 if d["pos"] == "Adjective" else -4.0
        gen_pts = 10.0 if w in HIGH_VERSATILITY_ADJS else 0.0
        if w.endswith(("ative", "itive", "atory", "ical", "istic", "esque", "arian")):
            gen_pts -= 6.0
        scored.append((fp + kp + bp + pos_pts + gen_pts, w))

    scored.sort(key=lambda x: (-x[0], x[1]))
    kept, _ = deduplicate_phonetic([w for _, w in scored], cmu)
    assert len(kept) >= target, f"Only {len(kept)} R2 adjs; need {target}"
    return kept[:target]


def build_verbs_r2(
    brys: dict, cmu: dict, adj_set: set[str], target: int = 600, allow_irregulars: bool = False
) -> list[str]:
    cands: set[str] = set()
    for w in list(TRANSITIVE_ED_VERBS) + list(HIGH_VERSATILITY_VERBS):
        if w not in BANNED_BAD_VERBS and w not in adj_set and is_valid_verb(w):
            cands.add(w)
    irreg_set = set(CLEAN_IRREGULAR_TRANSITIVE)
    if allow_irregulars:
        for w in CLEAN_IRREGULAR_TRANSITIVE:
            if w not in adj_set and w not in BANNED_BAD_VERBS and is_valid_irreg_verb(w):
                cands.add(w)

    scored: list[tuple[float, str]] = []
    for w in cands:
        is_irreg = w in irreg_set
        eff_freq, pk, is_true_v = verb_brys_lookup(w, brys)
        if not is_irreg and pk < 0.88:
            continue
        fp = freq_points(eff_freq)
        kp = known_points(pk if pk > 0 else 0.99)
        bp = brevity_points(w, cmu) * 1.15
        pos_pts = 10.0 if (is_true_v or is_irreg) else -10.0
        gen_pts = 8.0 if (w in HIGH_VERSATILITY_VERBS or is_irreg) else 0.0
        if w.startswith("un") and len(w) >= 8:
            gen_pts -= 4.0
        scored.append((fp + kp + bp + pos_pts + gen_pts, w))

    scored.sort(key=lambda x: (-x[0], x[1]))
    kept, _ = deduplicate_phonetic([w for _, w in scored], cmu)
    assert len(kept) >= target, f"Only {len(kept)} R2 verbs; need {target}"
    return kept[:target]


def build_nouns_r2(
    brys: dict, cmu: dict, forbidden: set[str], n_land: int = 4700, n_total: int = 8500
) -> list[str]:
    """Pure meritocracy: score ALL clean real English nouns; top 4,700 -> Land, next 3,800 -> Ocean."""
    animals = set(ANIMALS_FILE.read_text(encoding="utf-8").splitlines())
    obj_pri = set(OBJECT_PRIORITY)

    pool: dict[str, float] = {}

    def score_noun(w: str, d: dict) -> float:
        fp = freq_points(d["freq"])
        kp = known_points(d["pk"])
        bp = brevity_points(w, cmu) * 1.15
        # Strong concreteness reward (Conc.M 1..5 -> 0..24 pts) so vivid visual physical things win Land!
        conc_pts = max(0.0, (d["conc"] - 1.8) / 3.2) * 24.0
        pos_pts = 8.0 if d["pos"] == "Noun" else -8.0
        bonus = 0.0
        if w in animals and d["pk"] >= 0.92 and d["freq"] >= 10:
            bonus += 6.0
        if w in obj_pri and d["pk"] >= 0.92:
            bonus += 5.0
        # Penalize abstract suffixes & ultra-low concreteness so they naturally sort to Ocean remainder
        if w.endswith(("tion", "sion", "ment", "ness", "ity", "ance", "ence", "ism", "ship", "hood", "logy")):
            bonus -= 12.0
        if d["conc"] < 3.5:
            bonus -= 10.0
        return fp + kp + bp + conc_pts + pos_pts + bonus

    for w, d in brys.items():
        if w in forbidden or w in EXTRA_BAD_NOUNS_R2 or not is_valid_noun(w):
            continue
        if d["pos"] == "Noun" and d["pk"] >= 0.72:
            pool[w] = score_noun(w, d)
        elif d["pos"] == "#N/A" and d["conc"] >= 3.8 and d["pk"] >= 0.85:
            pool[w] = score_noun(w, d) - 8.0

    # Pure merit sort across the ENTIRE noun universe — top 4,700 -> Land, next 3,800 -> Ocean!
    ranked = sorted(pool.items(), key=lambda x: (-x[1], x[0]))
    kept, _ = deduplicate_phonetic([w for w, _ in ranked], cmu)
    assert len(kept) >= n_total, f"Only {len(kept)} R2 nouns; need {n_total}"
    return kept[:n_total]


def main() -> None:
    brys = load_brysbaert()
    cmu = load_cmudict(CMU)

    for name, allow_irreg in [("R2_ed_only", False), ("R2_with_irreg", True)]:
        out_dir = EXP_ROOT / name
        out_dir.mkdir(parents=True, exist_ok=True)

        adjs = build_adjs_r2(brys, cmu, 750)
        adj_set = set(adjs)
        verbs = build_verbs_r2(brys, cmu, adj_set, 600, allow_irregulars=allow_irreg)
        verb_set = set(verbs)
        nouns = build_nouns_r2(brys, cmu, adj_set | verb_set, 4700, 8500)

        assert len(set(adjs)) == 750 and len(set(verbs)) == 600 and len(set(nouns)) == 8500
        assert not (adj_set & verb_set) and not (adj_set & set(nouns)) and not (verb_set & set(nouns))

        (out_dir / "adj.txt").write_text("\n".join(adjs) + "\n", encoding="utf-8")
        (out_dir / "verb.txt").write_text("\n".join(verbs) + "\n", encoding="utf-8")
        (out_dir / "noun.txt").write_text("\n".join(nouns) + "\n", encoding="utf-8")
        (out_dir / "meta.json").write_text(
            json.dumps(
                {
                    "name": name,
                    "n_adj": 750,
                    "n_verb": 600,
                    "n_land": 4700,
                    "n_total": 8500,
                    "allow_irregulars": allow_irreg,
                    "top15_adj": adjs[:15],
                    "bot15_adj": adjs[-15:],
                    "top15_verb": verbs[:15],
                    "bot15_verb": verbs[-15:],
                    "top15_land_noun": nouns[:15],
                    "bot15_land_noun": nouns[4685:4700],
                    "top15_ocean_noun": nouns[4700:4715],
                    "bot15_ocean_noun": nouns[-15:],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"[{name}] OK — Pure merit top-4700 Land / next-3800 Ocean")
        print(f"   Adj  top/bot : {adjs[:10]} ... {adjs[-10:]}")
        print(f"   Verb top/bot : {verbs[:10]} ... {verbs[-10:]}")
        print(f"   Land top/bot : {nouns[:10]} ... {nouns[4690:4700]}")
        print(f"   Ocean top/bot: {nouns[4700:4708]} ... {nouns[-8:]}")


if __name__ == "__main__":
    main()
