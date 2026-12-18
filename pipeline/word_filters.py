"""Hygiene, phonetic, UK/US spelling parity, and safety filters for 4-word geo-addressing."""

from __future__ import annotations

import re
from pathlib import Path

ASCII_WORD_RE = re.compile(r"^[a-z]{3,12}$")

# Unambiguous singular nouns ending in 's' explicitly reviewed per Section 3.1
ALLOWED_SINGULAR_S_NOUNS = {
    "abacus", "albatross", "atlas", "brass", "brontosaurus", "cactus", "canvas",
    "chassis", "citrus", "compass", "crocus", "cutlass", "cypress", "fortress",
    "glass", "grass", "harness", "hibiscus", "hippopotamus", "ibis", "iris",
    "loris", "lotus", "mantis", "mattress", "moss", "nautilus", "octopus",
    "papyrus", "platypus", "rhinoceros", "stegosaurus", "thermos", "trellis",
    "triceratops", "walrus",
}

# Short, unambiguous, high-frequency transitive irregular past-tense verbs
# Strictly excludes present/past homographs (read, cut, put, set, hit, let, bet, cast, cost, hurt, shut, split, spread)
# and noun/adj homographs (saw, ground, wound, bent, lit, spun, bound, bore, left, felt, beat).
CLEAN_IRREGULAR_PAST_VERBS = frozenset({
    "found", "built", "caught", "bought", "brought", "held", "kept", "made",
    "sold", "took", "gave", "sent", "wore", "drew", "threw", "hid", "dug",
    "fed", "wrote", "chose", "broke", "shook", "drove", "flew", "paid",
    "taught", "won", "knew", "grew", "heard", "lent", "spent", "swept",
    "stole", "froze", "wove", "flung", "swung", "rode", "tore", "struck",
    "drank", "sank", "rang", "sang", "forgot", "forgave", "began", "met",
    "ate", "blew", "told", "rebuilt", "remade", "outgrew", "overtook",
    "lit", "hung", "spun", "lost", "led",
})

# Positive-degree adjectives ending in -er/-est that are NOT comparatives/superlatives
POSITIVE_ER_EST_ADJS = {
    "amber", "august", "bitter", "clever", "copper", "dapper", "eager",
    "earnest", "elder", "ginger", "honest", "inner", "juniper", "lavender",
    "limber", "modest", "ocher", "outer", "pepper", "proper", "robust",
    "silver", "slender", "sober", "somber", "supper", "tender", "timber",
    "umber", "upper", "utter", "winter",
}

# UK/US divergent spellings (exclude both variants per Section 3.3)
UK_US_DIVERGENT = {
    "aeroplane", "airplane", "aluminium", "aluminum", "amok", "amuck",
    "annexe", "annex", "armour", "armor", "artefact", "artifact", "axe", "ax",
    "baulk", "balk", "brier", "briar", "calibre", "caliber", "camomile",
    "chamomile", "cancelling", "canceling", "carcase", "carcass", "catalogue",
    "catalog", "cataloging", "cataloguing", "centre", "center", "channelling",
    "channeling", "cheque", "check", "chili", "chilli", "cill", "sill",
    "colour", "color", "colouring", "coloring", "cosy", "cozy", "curb", "kerb",
    "cypher", "cipher", "dialogue", "dialog", "disc", "disk", "doughnut",
    "donut", "draught", "draft", "enamel", "fibre", "fiber", "flavour",
    "flavor", "flavouring", "flavoring", "furore", "furor", "gaol", "jail",
    "glycerine", "glycerin", "grey", "gray", "grill", "grille", "haematite",
    "hematite", "harbour", "harbor", "humour", "humor", "jewellery", "jewelry",
    "kilometre", "kilometer", "labelling", "labeling", "labour", "labor",
    "labouring", "laboring", "levelling", "leveling", "licence", "license",
    "liquorice", "licorice", "litre", "liter", "lustre", "luster", "macintosh",
    "mackintosh", "manoeuvre", "maneuver", "marvelling", "marveling",
    "marvellous", "marvelous", "metre", "meter", "mitre", "miter", "modelling",
    "modeling", "mollusc", "mollusk", "mould", "mold", "moulding", "molding",
    "moustache", "mustache", "neighbour", "neighbor", "ochre", "ocher",
    "odour", "odor", "omelette", "omelet", "pajama", "pyjama", "panelling",
    "paneling", "parcelling", "parceling", "parlour", "parlor", "pedalling",
    "pedaling", "pencilling", "penciling", "phial", "vial", "pixie", "pixy",
    "plough", "plow", "ploughing", "plowing", "programme", "program",
    "racoon", "raccoon", "rumour", "rumor", "sabre", "saber", "savour",
    "savor", "savouring", "savoring", "sceptre", "scepter", "sepulchre",
    "sepulcher", "shovelling", "shoveling", "signalling", "signaling",
    "siphon", "syphon", "skeptic", "sceptic", "skilful", "skillful",
    "smoulder", "smolder", "snorkelling", "snorkeling", "sombre", "somber",
    "spectre", "specter", "spiralling", "spiraling", "splendour", "splendor",
    "stencilling", "stenciling", "storey", "story", "sulphur", "sulfur",
    "theatre", "theater", "travelling", "traveling", "tumour", "tumor",
    "tunnelling", "tunneling", "tunnelled", "tunneled", "tyre", "tire",
    "unravelling", "unraveling", "unravelled", "unraveled", "valour", "valor",
    "vapour", "vapor", "veranda", "verandah", "vigour", "vigor", "waggon",
    "wagon", "whisky", "whiskey", "wistaria", "wisteria", "woollen", "woolen",
    "worshipping", "worshiping", "worshipped", "worshiped", "yoghurt", "yogurt",
    # Additional UK/US -lled / -led past-tense divergences
    "travelled", "traveled", "cancelled", "canceled", "labelled", "labeled",
    "levelled", "leveled", "modelled", "modeled", "marvelled", "marveled",
    "panelled", "paneled", "parcelled", "parceled", "pedalled", "pedaled",
    "pencilled", "penciled", "quarrelled", "quarreled", "revelled", "reveled",
    "rivalled", "rivaled", "shovelled", "shoveled", "signalled", "signaled",
    "snorkelled", "snorkeled", "spiralled", "spiraled", "stencilled", "stenciled",
    "totalled", "totaled", "counselled", "counseled", "dialled", "dialed",
    "duelled", "dueled", "equalled", "equaled", "fuelled", "fueled",
    "funnelled", "funneled", "gravelled", "graveled", "jewelled", "jeweled",
    "kennelled", "kenneled", "libelled", "libeled", "marshalled", "marshaled",
    "medalled", "medaled", "pummelled", "pummeled", "rebelled", "rebeled",
    "refuelled", "refueled", "swivelled", "swiveled", "tasselled", "tasseled",
    "trowelled", "troweled", "kidnapped", "kidnaped", "programmed", "programed",
    "focussed", "focused", "biassed", "biased", "combatted", "combated",
    "favoured", "favored", "coloured", "colored", "flavoured", "flavored",
    "harboured", "harbored", "honoured", "honored", "humoured", "humored",
    "laboured", "labored", "odoured", "odored", "rumoured", "rumored",
    "savoured", "savored", "smouldered", "smoldered", "armoured", "armored",
    "enamelled", "enameled", "bevelled", "beveled", "channelled", "channeled",
    "chiselled", "chiseled", "corralled", "corraled", "cudgelled", "cudgeled",
    "gambolled", "gamboled", "grovelled", "groveled", "initialled", "initialed",
    "patrolled", "patroled", "petalled", "petaled", "remodelled", "remodeled",
    "shrivelled", "shriveled", "snivelled", "sniveled", "squirrelled", "squirreled",
}

# Section 3.2 Mandatory Safety & Moderation Bans
BANNED_HUMANS_AND_ROLES = {
    "acrobat", "actor", "actress", "admiral", "adult", "agent", "alchemist",
    "ambassador", "angel", "archer", "artist", "assassin", "athlete", "aunt",
    "author", "baby", "babysitter", "babe", "baker", "bandit", "banker", "barber", "bard", "barista",
    "baron", "baroness", "bartender", "beggar", "bishop", "boy", "bride", "bridesmaid",
    "brigand", "broker", "brother", "brunette", "buccaneer", "burglar", "butcher",
    "butler", "cadet", "captain", "cardinal", "carpenter", "cashier", "caucasian",
    "chancellor", "cheerleader", "chef", "chief", "child", "chiropractor", "citizen", "cleric", "clerk",
    "clown", "coach", "colonel", "comrade", "consul", "convict", "cook",
    "coordinator", "corporal", "corsair", "count", "countess", "couple", "cousin", "cowboy",
    "cowgirl", "crew", "criminal", "crook", "crowd", "cultist", "cyclist", "daddy",
    "dancer", "daughter", "deacon", "deliverer", "demon", "dentist", "deputy", "detective",
    "devil", "diver", "doctor", "driver", "druid", "duchess", "duke", "dwarf",
    "earl", "elder", "electrician", "elf", "emperor", "empress", "enemy", "engineer", "envoy",
    "examiner", "executioner", "executive", "executor", "fairy", "family", "farmer", "father", "fencer", "fiend",
    "fighter", "fireman", "fisher", "fisherman", "fool", "forger", "freelancer", "friar",
    "friend", "gang", "gardener", "geisha", "general", "gentleman", "ghost", "giant",
    "girl", "gladiator", "gnome", "goblin", "god", "goddess", "golfer",
    "governor", "granddaddy", "grandma", "grandpa", "granny", "groom", "groupie", "guard", "guardian", "guest",
    "guide", "guru", "hacker", "heretic", "hermit", "hero", "heroine", "host",
    "hostage", "housewife", "human", "hunk", "hunter", "husband", "hustler", "illustrator", "imam", "immigrant", "infant",
    "inmate", "inspector", "inventor", "jailer", "janitor", "jester", "jew",
    "jockey", "jogger", "judge", "juggler", "juror", "keeper", "kid", "killer", "king",
    "knight", "lad", "lady", "lass", "lawyer", "leader", "liar", "librarian",
    "licensee", "licenser", "lord", "loser", "lover", "madam", "magician", "maid", "maiden", "major", "man",
    "manager", "marine", "marshal", "martyr", "mason", "master", "mayor",
    "mechanic", "medic", "member", "merchant", "messenger", "midget", "midwife",
    "militia", "milkman", "miller", "mime", "miner", "minister", "minstrel",
    "mob", "model", "mommy", "monarch", "monk", "monster", "mother", "mugger", "mummy",
    "musician", "nanny", "native", "neighbor", "nephew", "niece", "ninja",
    "noble", "nomad", "novice", "nun", "nurse", "officer", "ogre", "operator",
    "oracle", "orc", "orphan", "outlaw", "owner", "page", "painter", "paladin",
    "parent", "parson", "partner", "passenger", "pastor", "patient", "patrol",
    "patron", "peasant", "peddler", "person", "pharaoh", "pianist", "pilgrim",
    "pilot", "pioneer", "pirate", "player", "playmate", "plumber", "poet", "police",
    "policeman", "pope", "porter", "postman", "potter", "preacher", "premier",
    "president", "priest", "prince", "princess", "prisoner", "professor",
    "prophet", "prowler", "pupil", "queen", "rabbi", "raider", "ranger",
    "rebel", "redhead", "ref", "referee", "refugee", "regent", "reporter", "rider", "rival",
    "robber", "rogue", "rookie", "ruler", "runner", "sage", "sailor", "saint",
    "samurai", "savage", "scholar", "scientist", "scout", "scribe", "sculptor",
    "seaman", "secretary", "senator", "senior", "sentry", "serf", "sergeant", "servant",
    "shaman", "shepherd", "sheriff", "shopper", "sibling", "singer", "sister",
    "skater", "skier", "skipper", "slave", "smith", "smuggler", "sniper",
    "soldier", "son", "sorcerer", "spy", "squad", "squire", "stalker",
    "stepbrother", "stepchild", "stepdaughter", "stepfather", "stepmother", "stepsister", "stepson",
    "steward", "stranger", "streaker", "student", "sultan", "surgeon", "survivor",
    "swimmer", "tailor", "teacher", "team", "teen", "teenager", "tenant",
    "thief", "toddler", "tourist", "trader", "trainer", "tramp", "traveler",
    "tribe", "troll", "trooper", "troupe", "tsar", "tutor", "twin", "tycoon",
    "tyrant", "umpire", "uncle", "usher", "vampire", "vandal", "vendor",
    "veteran", "vicar", "victim", "viking", "villager", "villain", "visitor",
    "voter", "waiter", "waitress", "walker", "wanderer", "warden", "warlock",
    "warrior", "watchman", "weaver", "widow", "widower", "wife", "winner",
    "witch", "witness", "wizard", "woman", "wordsmith", "worker", "wrestler", "writer",
    "yeoman", "yogi", "youth", "zombie",
}

BANNED_BODY_AND_BODILY = {
    "abdomen", "adenoid", "ankle", "aorta", "appendix", "areola", "arm", "armpit",
    "artery", "atrium", "back", "backbone", "backside", "beard", "belching",
    "belly", "bellyache", "bicep", "bile", "biting", "bladder", "bleeding",
    "blinking", "blood", "body", "bone", "bosom", "bottom", "bowel", "brain",
    "breast", "breastbone", "breath", "bronchus", "brow", "burping", "butt",
    "buttock", "cadaver", "calf", "capillary", "caressing", "cartilage",
    "cervix", "cheek", "cheekbone", "chest", "chewing", "chin", "clavicle",
    "cleavage", "clitoris", "cochlea", "collarbone", "colon", "cornea",
    "corpse", "coughing", "cranium", "crotch", "crying", "cuddling", "cuticle",
    "deltoid", "dermis", "diaphragm", "dorsal", "drooling", "dung", "ear", "eardrum",
    "earlobe", "elbow", "embryo", "entrail", "epidermis", "epididymis",
    "esophagus", "eye", "eyeball", "eyebrow", "eyelash", "eyelid", "face",
    "fallopian", "feces", "femur", "fetus", "fibula", "finger", "fingernail",
    "fist", "flesh", "foetus", "follicle", "fondling", "foot", "forearm",
    "forefinger", "forehead", "foreskin", "gallbladder", "gamete", "genital",
    "gland", "glans", "glute", "gonad", "gore", "groin", "gullet", "gum",
    "gut", "hair", "hamstring", "hand", "head", "heart", "heartbeat", "heel",
    "hip", "hipbone", "hugging", "humerus", "hymen", "incisor", "intestine",
    "jaw", "jawbone", "joint", "kidney", "kissing", "knee", "kneecap",
    "knuckle", "labia", "labium", "lap", "larynx", "leg", "licking",
    "ligament", "limb", "lip", "liver", "loin", "loins", "lung", "lymph",
    "mammary", "mandible", "manure", "marrow", "maxilla", "molar", "mouth",
    "mucus", "muscle", "mustache", "nail", "navel", "neck", "nerve", "nipple",
    "nose", "nostril", "organ", "ovary", "ovum", "palate", "palm", "pancreas",
    "patella", "pectoral", "pelvis", "penile", "penis", "perineum", "phallus",
    "pharynx", "phlegm", "pinching", "pituitary", "placenta", "poop", "pore",
    "prepuce", "prostate", "pubic", "pulse", "pupil", "pus", "quadricep",
    "rectum", "retina", "rib", "ribcage", "rump", "saliva", "scab", "scalp",
    "scapula", "scar", "scratching", "scrotum", "secreting", "semen", "shin",
    "shinbone", "shoulder", "sinew", "sinus", "skeleton", "skin", "skull",
    "skullcap", "slapping", "sneezing", "sniffing", "snot", "sole", "sperm",
    "sphincter", "spinal", "spine", "spit", "spitting", "spleen", "sternum",
    "stomach", "sweat", "sweating", "tailbone", "teat", "temple", "tendon",
    "testicle", "testis", "thigh", "thighbone", "thorax", "throat", "thumb",
    "thumbnail", "thyroid", "tibia", "tickling", "toe", "toenail", "tongue",
    "tonsil", "tooth", "torso", "trachea", "tricep", "turd", "udder",
    "umbilical", "underbelly", "urethra", "urine", "uterus", "uvula",
    "vagina", "vein", "ventricle", "vertebra", "vertebrae", "viscera",
    "vomit", "vomiting", "vulva", "waist", "wart", "weeping", "windpipe",
    "winking", "wishbone", "womb", "wrist", "yawning", "zygote",
}

BANNED_WEAPONS_AND_VIOLENCE = {
    "abuse", "abuser", "acid", "ambush", "ambushing", "ammo", "arsenal",
    "arsenic", "assault", "assaulting", "attack", "attacking", "autopsy",
    "ax", "axe", "bashing", "battle", "bayonet", "bazooka", "beating",
    "beheading", "besieging", "blackjack", "blade", "blast", "blasting",
    "bludgeon", "bomb", "bomber", "bombing", "bowie", "brawl", "buckshot",
    "bullet", "burglary", "burial", "burn", "burning", "butchering", "caging",
    "caning", "cannon", "cannonball", "carbine", "cartel", "cartridge",
    "casket", "catapult", "cemetery", "chaining", "choking", "chopping",
    "cleaver", "club", "clubbing", "coffin", "combat", "conquering",
    "crematorium", "crossbow", "crucifixion", "crushing", "crypt", "cudgel",
    "cursing", "cutlass", "cyanide", "dagger", "death", "demolishing",
    "despot", "destroying", "dicing", "dictator", "dirk", "disaster",
    "drowning", "dungeon", "dynamite", "exploding", "explosion", "famine",
    "felon", "felony", "fighting", "firearm", "firing", "flail", "flaying",
    "flogging", "frightening", "funeral", "gagging", "gallows", "gangster",
    "garrote", "genocide", "grave", "graveyard", "grenade", "guillotine",
    "gun", "gunner", "gunpowder", "gutting", "hacking", "halberd", "handcuff",
    "handgun", "hanging", "hangman", "harming", "harpoon", "hatchet",
    "haunting", "hearse", "hexing", "hitting", "holocaust", "holster",
    "homicide", "howitzer", "hunting", "hurting", "impaling", "invading",
    "jailing", "javelin", "kicking", "killing", "knife", "lance", "lancer",
    "landmine", "lashing", "longbow", "looting", "lynch", "mace", "machete",
    "mafia", "maiming", "manslaughter", "massacre", "mausoleum", "minefield",
    "minesweeper", "missile", "mobster", "morgue", "mortar", "mortuary",
    "murdering", "musket", "musketeer", "muzzle", "napalm", "noose", "nuke",
    "orphanage", "panic", "pellet", "penitentiary", "piercing", "pike",
    "pilfering", "pistol", "plague", "poison", "poisoning", "predator",
    "pummeling", "punching", "raiding", "rapier", "rending", "revolver",
    "rifle", "riot", "ripping", "robbery", "robbing", "saber", "sabre",
    "scabbard", "scaffold", "scalper", "scalping", "scaring", "scimitar",
    "scorching", "severing", "shackle", "sharpshooter", "shattering", "shiv",
    "shooter", "shooting", "shotgun", "shrapnel", "shredding", "shroud",
    "siege", "skinning", "slashing", "slaughter", "slaying", "slicing",
    "slingshot", "smashing", "snaring", "spear", "spearing", "stabbing",
    "stealing", "stiletto", "stomping", "strangling", "striking", "suicide",
    "swastika", "switchblade", "sword", "tearing", "terror", "threatening",
    "tomahawk", "tomb", "tombstone", "torching", "torpedo", "torture",
    "torturer", "torturing", "toxin", "trampling", "trap", "trapping",
    "trebuchet", "trigger", "urn", "venom", "violence", "war", "warfare",
    "warhead", "weapon", "whip", "whiplash", "whipping", "wounding",
    "wrecking",
}

BANNED_SEXUAL_PROFANITY_INNUENDO = {
    "adulterer", "adultery", "affair", "anal", "anus", "aphrodisiac", "arousal", "arse", "ass",
    "asshole", "ball", "balls", "bang", "banging", "bastard", "bathed", "beaten", "beaver",
    "begay", "bellend", "bikini", "bimbo", "bitch", "blindfold", "blond", "blonde", "blow",
    "blowing", "blowjob", "blown", "bondage", "boner", "bonk", "bonking", "boob", "booby",
    "booty", "bopeep", "bordello", "bra", "brassiere", "bridal", "brothel", "bullshit", "bum",
    "bung", "burlesque", "bushy", "busty", "butt", "camisole", "captive", "cesspool", "chink",
    "chokehold", "climax", "clit", "cock", "cocky", "collared", "concubine", "condom", "coon", "cougar",
    "coupled", "courted", "crap", "creamy", "cum", "cunt", "cupped", "curvy", "cybersex",
    "damn", "desired", "dick", "dildo", "dirty", "doggy", "dominant", "dong", "douche", "dyke",
    "ebony", "edged", "erect", "erotic", "erotica", "escort", "escorted", "excited", "exotic", "exposed",
    "fag", "faggot", "fanny", "fart", "femme", "fetish", "filthy", "fivesome", "flasher",
    "flashing", "flogging", "foreplay", "foursome", "frisky", "fuck", "fucking", "furry",
    "gag", "garter", "gash", "gasp", "gay", "gigolo", "gogo", "gooey", "gook", "grabbed",
    "groan", "grope", "groping", "handjob", "hard", "harem", "harlot", "hell", "hickey",
    "hoe", "homo", "homosexual", "honeymoon", "honky", "hooker", "hookup", "horny", "hose",
    "hump", "humping", "intercourse", "jerk", "jerking", "jizz", "jugs", "juicy", "kike",
    "kinky", "kisser", "knob", "knocker", "labia", "lacy", "lapped", "latex", "latrine",
    "lesbian", "lewd", "lick", "lingerie", "load", "loin", "loincloth", "loose", "lube",
    "lubricant", "lust", "lusty", "massage", "massager", "mastered", "meat", "melon",
    "menstrual", "milf", "milky", "minge", "missionary", "moist", "molester", "mount",
    "mounting", "muff", "nail", "nailing", "naked", "naughty", "nigger", "nigga", "nude",
    "nut", "nymphomaniac", "obedient", "orgasm", "orgy", "package", "paki", "pant", "panties",
    "pantyhose", "pecker", "pedophile", "peep", "pegged", "penetrate", "penetrator", "penis",
    "penthouse", "pervert", "petite", "pimp", "pipe", "piss", "pleased", "plugged", "poking", "pole",
    "poon", "porn", "pound", "pounding", "prick", "prostitute", "prude", "puberty", "pubes",
    "pump", "pumping", "pussy", "queer", "quickie", "rack", "ramming", "rape", "rapist", "raw",
    "reared", "restraint", "ride", "riding", "rim", "rimming", "rod", "romp", "roped", "rub",
    "rubbing", "rump", "sack", "satisfied", "sausage", "scat", "screw", "screwing", "scum",
    "scumbag", "semen", "sewage", "sewer", "sex", "sextet", "sextuplet", "sexy", "shag",
    "shagging", "shaft", "shit", "showered", "sissy", "skank", "skeet", "slag", "sleazy",
    "slippery", "slit", "slurp", "slut", "smut", "snatch", "snog", "soaped", "sodomy",
    "spandex", "spank", "spanking", "sperm", "spic", "spunk", "stiff", "strip", "striper",
    "stripper", "stripping", "striptease", "stroke", "stroking", "stud", "stuffed", "sub",
    "suck", "sucker", "sucking", "swallow", "swallowing", "swelled", "swinger", "taboo", "taint",
    "tampon", "tart", "teaser", "thick", "thong", "threesome", "thrust", "thrusting", "thumbed",
    "tight", "tit", "titty", "toilet", "toiletry", "tool", "tooled", "topped", "touched", "tramp",
    "transgender", "tranny", "transvestite", "tryst", "tug", "tugging", "twat", "twink",
    "twosome", "underwear", "unisex", "urinal", "virgin", "vixen", "voyeur", "vulva", "wang",
    "wank", "wanker", "wanking", "wet", "wetback", "whimper", "whore", "wiener", "wild",
    "willy", "wog", "wood", "woody", "wop", "young",
}

BANNED_MEDICAL_DEROGATORY_SUBSTANCES = {
    "abdominal", "abscess", "absinthe", "acne", "addict", "adrenalin", "adrenaline",
    "alcohol", "alcoholic", "ale", "amnesia", "amphetamine", "amputee",
    "anemia", "aneurysm", "anorexia", "antibiotic", "antidote", "antiseptic", "antitoxin",
    "ashtray", "aspirin", "asthma", "autism", "bald", "bandage", "beer",
    "bigot", "blind", "blister", "boil", "bong", "booze", "brandy", "broken",
    "bronchoscope", "bruise", "brute", "bulimia", "bumpkin", "bunion",
    "cancer", "capsule", "catheter", "champagne", "chardonnay", "chemo", "chemotherapy",
    "chubby", "chump", "cider", "cigar", "cigarette", "cirrhosis", "cocaine",
    "codeine", "coma", "constipate", "cough", "crazy", "creep", "cretin",
    "cripple", "cyst", "daiquiri", "deaf", "decay", "delirium", "dementia", "diabetic",
    "diarrhea", "disease", "dizzy", "dopamine", "dork", "dosage", "drug",
    "drunk", "drunkard", "dumb", "eczema", "enema", "epilepsy", "fat",
    "fentanyl", "fever", "frail", "freak", "gangrene", "gaunt", "gauze",
    "geek", "gin", "gout", "gouty", "hangover", "hemorrhage", "hemorrhoid", "hepatitis",
    "hernia", "heroin", "hobo", "hookworm", "hormone", "idiot", "ill",
    "imbecile", "insane", "insulin", "jaundice", "junkie", "ketamine",
    "lager", "lame", "lancet", "laxative", "leper", "leprosy", "leukemia",
    "lice", "liquor", "lunatic", "mad", "maggot", "malaria", "mammogram",
    "maniac", "manic", "margarita", "mead", "measles", "meth", "methadone", "migraine",
    "miscarriage", "moron", "morphine", "mumps", "mute", "narcolepsy",
    "narcotic", "nausea", "needle", "nerd", "numb", "obese", "ointment",
    "opiate", "opium", "overdose", "pale", "parasite", "penicillin", "pill",
    "pinworm", "placebo", "plump", "polio", "polyp", "pot", "prozac",
    "psoriasis", "psycho", "psychopath", "rabid", "rabies", "rash", "reefer", "retard",
    "ringworm", "rot", "rotten", "rum", "sake", "salve", "scalpel", "scrawny",
    "scurvy", "sedative", "seizure", "senile", "sepsis", "serotonin", "sick",
    "skinny", "smallpox", "snuff", "sober", "sore", "speculum", "splint",
    "steroid", "stout", "stupid", "syphilis", "syringe", "tablet", "tapeworm",
    "tequila", "tetanus", "tipsy", "tobacco", "tourniquet", "tumor",
    "typhoid", "ugly", "ulcer", "vaccine", "vagrant", "valium", "vape",
    "vasectomy", "vertigo", "viagra", "virus", "vodka", "weak", "weed", "weirdo",
    "whiskey", "whisky", "wine", "wound", "xanax",
    # Additional medical, morbid, derogatory, religious, trademark & role scrubs
    "lactation", "pyromaniac", "cholesterol", "suppressant", "flatulence", "deviancy",
    "lungworm", "convulsion", "disability", "denture", "rheumatism", "cortisone",
    "malnutrition", "botulism", "edema", "dyslexia", "constipation", "depression",
    "testosterone", "firepower", "hazmat", "sangria", "mayhem", "tragedy", "execution",
    "malpractice", "blowpipe", "polygamy", "dimwit", "nimrod", "crackpot", "loony",
    "obituary", "gravedigger", "razorblade", "fecal", "paleface", "heartworm", "mastercard",
    "screechy", "hick", "cult", "hummer", "mormon", "buddhist", "gospel", "rosary",
    "sinner", "communion", "baptism", "profanity", "amnesty", "misrule", "deadweight",
    "bleeder", "stench", "scapegoat", "mistrial", "headcheese", "battleaxe", "peashooter",
    "swashbuckler", "shantytown", "spook", "eskimo", "hobbit", "teflon", "kleenex", "nintendo",
    "embalmer", "aviator", "matador", "roofer", "emissary", "draftee", "bagpiper", "bunkmate",
    "hugger", "rustler", "bargainer", "frowner", "loaner", "cellmate", "gent", "overlord",
    "saleslady", "daredevil", "rigger", "earner", "screamer", "crasher", "whittler",
    "nudist", "playboy", "henchman", "arsonist", "gunman", "madman", "rapper", "slob",
    "hijacker", "florist", "bookworm", "housemaster", "nonhuman", "squeezer", "skid",
    "confessor", "councilman", "breadwinner", "hotelkeeper", "fisherwoman", "confectioner",
    "exterminator", "townsman", "cynic", "stowaway", "moneyman", "archdeacon", "theorist",
    "restorer", "descendent", "blindside", "magistrate", "cabdriver", "skydiver", "adventurer",
    "gamer", "leaseholder", "joker", "guy", "appraiser", "snorkeler", "devotee", "chaperon",
    "darer", "buster", "questioner", "compromiser", "moonlighter", "submariner", "doppelganger",
    "sterilizer", "shocker", "tickler", "creeper", "peeper", "scrapper", "assessor",
    # Additional audit bans (bondage/sexual/racial/medical/religious/human-age/role)
    "hogtie", "teenage", "racy", "panty", "pelvic", "negro", "redskin", "dike",
    "frat", "gender", "godchild", "payee", "triathlete", "drunken", "gory",
    "skimpy", "chesty", "scabby", "gimpy", "horrid", "ghastly", "heathen",
    "afghan", "apache", "pagan", "godly", "holy", "chaste", "girly", "macho",
    "cannibal", "melanoma", "cholera", "ailment", "attacker", "hippie", "boater",
    "hiker", "techie", "weightlifter", "manufacturer", "buyer", "fellow",
    "slugger", "goner", "doodler", "canner", "kneader", "kneeler", "rescuer",
    "hitcher", "honker", "silencer", "lavatory", "bullfight", "sweetie",
    "weenie", "arrest", "copilot", "marcher", "cleaner", "packer", "dumper",
    "pourer", "gumshoe", "lodger", "renter", "transcriber", "sin", "caste",
    "ganja", "squaw", "divorce", "dandruff", "headache", "liqueur", "nicotine",
    "chlorine", "arson", "ghoul", "thug", "hombre", "senorita", "hunchback",
    "spinster", "geezer", "housemaid", "constable", "hipster", "punter",
    "lifter", "lurker", "sketcher", "catcher", "fiddler", "watcher", "dealer",
    "caller", "matron", "pathogen", "mutant", "reaper", "flatfoot", "looter",
    "psych", "mogul", "crier", "bologna", "booze", "eggnog", "toddy",
    "rage", "fistfight", "gunfight", "fury", "wrath", "doom", "agony", "misery",
    "skinhead", "dude", "booger", "filth", "dropout", "rehab", "celeb",
    "coven", "smeller", "blotchy", "treason", "monogamy", "netherworld",
    "midst", "feud", "slayer", "outcast", "brawler", "ruffian", "rascal",
    "necrophilia", "pedophilia", "zoophilia", "culprit",
    # Irregular plurals (zero-plural rule)
    "men", "women", "children", "people", "feet", "teeth", "mice", "geese",
    "oxen", "dice", "brethren", "cattle", "octopi",
    # Stage 1 audit scrubs: violence/slurs/human-roles/medical/taboo leaks caught by Bottom-1000 & Control-1000
    "behead", "townspeople", "gypsy", "floozy", "grandmamma", "ghetto", "racism",
    "poo", "yodeler", "halfback", "climber", "commando", "teamster", "quitter",
    "nonsmoker", "sender", "handler", "meddler", "pundit", "baptizer", "klutz",
    "dunce", "madame", "castaway", "sportscaster", "parole", "coup", "melatonin",
    "spasm", "wedgie", "eyebath", "eyedrop", "moonshine", "sexually", "hellish",
    "demonic", "dame", "wielder", "chewer", "starlet", "kin", "pal", "hobgoblin",
    "highlander", "gatherer", "piercer", "plasterer", "bundler", "bidder",
    "picker", "giver", "coder", "crafter", "nominee", "speeder", "poser",
    "exile", "weeder", "cyborg", "staff", "sheik", "shaman", "daddy", "mommy",
    "mamma", "pappy", "granny", "nanna", "kiddo", "buddy", "chum", "bloke",
    "fella", "lassie", "laddie", "damsel", "maiden", "wench", "crone", "hag",
    "brute", "oaf", "goon", "bozo", "schmuck", "jerk", "dweeb", "twerp",
    "snob", "prude", "prig", "fop", "dandy", "cad", "rogue", "scamp", "imp",
    "brat", "tot", "tyke", "urchin", "waif", "stray", "drifter", "bum",
    "laceration", "hemoglobin", "antacid", "bellybutton", "tummy", "booty",
    "dope", "boozer", "wino", "lush", "stogie", "hookah", "shisha", "sativa",
    "indica", "kratom", "ecstasy", "lsd", "pcp", "shroom",
    # Tail-audit bans: medical, violence, human roles, gloomy/taboo terms
    "detainee", "inductee", "trainee", "evacuee", "enrollee", "appointee",
    "sunbather", "cowpoke", "baritone", "battalion", "pregnancy", "infirmary",
    "sweatbox", "windburn", "strep", "crud", "kink", "crime", "runt",
    "crippled", "ruptured", "scarred", "battled", "confined", "bloodshot",
    "fiendish", "lustful", "torrid", "desperate", "fearsome", "civilian",
    "reeked", "curdled", "snored", "sneezed", "coughed", "grunted", "shrieked",
    "whined", "scowled", "pouted", "frowned", "fumed", "panted", "gasped",
    "growled", "snarled", "hissed", "banged", "smashed", "crashed", "clashed",
    # GPT-2 human-role & safety audit additions
    "streetwalker", "slumlord", "warlord", "anthrax", "hashish", "rioter",
    "aggressor", "combatant", "infantry", "airsick", "warlike", "stricken",
    "brutish", "devilish", "coroner", "chaplain", "clergy", "informer",
    "towhead", "fathead", "sellout", "spittle", "allergy", "implant",
    "estrogen", "panhandler", "pallbearer", "messiah", "archbishop",
    "reverend", "patriarch", "matriarch", "aristocrat", "supermodel",
    "bodybuilder", "chambermaid", "maidservant", "chieftain", "homesteader",
    "paparazzi", "footballer", "bouncer", "emcee", "maestro", "notary",
    "cultivator", "marathoner", "vacationer", "demonstrator", "protestor",
    "petitioner", "telecommuter", "videographer", "geographer", "southerner",
    "granddad", "grandnephew", "hubby", "grownup", "monsieur", "townsfolk",
    "salespeople", "supervisor", "invitee", "interviewee", "attendee",
    "escapee", "honoree", "requester", "importer", "spotter", "staffer",
    "insider", "pleader", "asker", "analyst", "filer", "alumni", "clan",
    "audience", "magi", "bluebeard",
    # Human-compound suffix & social/consumer brand sweep
    "stepparent", "grandparent", "godparent", "godson", "goddaughter",
    "schoolchild", "kinfolk", "womenfolk", "gentlefolk", "shipmate",
    "bedmate", "housemate", "officemate", "milkmaid", "barmaid", "handmaid",
    "nursemaid", "chairlady", "freemason", "stonemason", "broadcaster",
    "forecaster", "biographer", "calligrapher", "stenographer", "telegrapher",
    "cartographer", "pothead", "pinhead", "blackhead", "baldhead", "jarhead",
    "egghead", "hothead", "meathead", "bonehead", "blockhead", "airhead",
    "dogface", "hardhead", "sleepyhead", "mate", "maker",
    "facebook", "twitter", "google", "netflix", "disney", "walmart", "paypal",
    "iphone", "ipad", "android", "yahoo", "reddit", "tumblr", "flickr",
    "myspace", "linkedin", "instagram", "snapchat", "tiktok", "spotify",
    "starbucks", "nike", "adidas", "toyota", "honda", "chevy", "tesla",
    "sony", "samsung", "nokia", "intel", "cisco", "oracle", "boeing",
    "kodak", "nikon", "seiko", "casio", "gucci", "prada", "chanel",
    "hermes", "cartier", "tiffany", "barbie", "bandaid", "tupperware",
    "jacuzzi", "zamboni", "styrofoam", "plexiglass", "spandex", "lycra",
    "kevlar", "formica", "tylenol", "advil", "aspirin", "motrin", "benadryl",
    "nyquil", "sudafed", "claritin", "lipitor", "zoloft", "adderall",
    "ritalin", "ambien", "botox", "gatorade", "redbull", "oreo", "cheeto",
    "dorito", "pringles", "twinkie", "snickers", "kitkat", "skittles",
    "starburst", "cheerios", "koolaid", "jello", "tabasco", "heinz",
    "velveeta", "nutella", "nescafe", "lipton", "budweiser", "heineken",
    "guinness", "smirnoff", "bacardi", "absolut",
    # Surgical / medical procedures & conditions (zero medical procedures in any tier!)
    "colostomy", "colonoscopy", "mastectomy", "hysterectomy", "appendectomy",
    "endoscopy", "mammography", "angioplasty", "lymphoma", "glaucoma",
    "hematoma", "stoma", "hypoglycemia", "neuropathy", "frostbite",
    "photoshop", "creditor", "scrounger", "jaywalker", "scribbler",
    "bookseller", "packager", "sealer", "secretariat",
    # Tail-adjective safety scrub (sexual, medical, morbid, derogatory, violent)
    "stillborn", "smutty", "perverse", "terrorist", "coital", "deviant",
    "indecent", "sensual", "amoral", "bipolar", "comatose", "prostrate",
    "anemic", "colic", "infirm", "ghoulish", "loathsome", "gruesome",
    "preteen", "carpal", "retinal", "vascular", "allergic", "fungal",
    "ingrown", "skintight", "explosive", "frightful", "snobbish",
    "squeamish", "childlike", "feminine", "wrongful", "distraught",
    "freakish", "snarky", "panicky", "woeful", "arachnid", "loath",
    "fraught", "newsagent", "stagehand", "logroller", "guardroom",
    "balsawood", "saddleback", "website", "semicolon", "billfold",
    "redial", "forehand", "backhand", "bagful", "preschool", "prewar",
    "postwar", "prepaid", "broadband", "defunct", "blatant", "flagrant",
    "irksome", "misspent", "contrite", "diehard", "boney", "grayish",
}

SAFETY_BANNED = (
    BANNED_HUMANS_AND_ROLES
    | BANNED_BODY_AND_BODILY
    | BANNED_WEAPONS_AND_VIOLENCE
    | BANNED_SEXUAL_PROFANITY_INNUENDO
    | BANNED_MEDICAL_DEROGATORY_SUBSTANCES
)

# Common cross-slot homographs excluded from the secondary slot (Section 3.3)
AMBIGUOUS_ADJ_NOUN = {
    "orange", "silver", "plastic", "giant", "gold", "bronze", "steel", "iron",
    "brass", "tin", "lead", "stone", "brick", "glass", "crystal", "pearl",
    "ivory", "amber", "coral", "jade", "ruby", "emerald", "sapphire", "cobalt",
    "crimson", "scarlet", "indigo", "violet", "lilac", "lavender", "olive",
    "plum", "peach", "lemon", "lime", "cream", "butter", "honey", "cinnamon",
    "ginger", "pepper", "mint", "sage", "moss", "fern", "pine", "cedar",
    "maple", "walnut", "chestnut", "mahogany", "ebony", "linen", "cotton",
    "silk", "satin", "denim", "canvas", "leather", "suede", "plaid", "tartan",
    "velvet", "copper", "chrome", "nickel", "pewter", "granite", "marble",
    "slate", "chalk", "clay", "sand", "snow", "frost", "ice", "mist",
}


def load_cmudict(cmudict_path: str | Path) -> dict[str, list[str]]:
    """Load CMUdict mapping lowercase word -> list of stress-stripped ARPAbet keys."""
    pronunciations: dict[str, list[str]] = {}
    with open(cmudict_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line or line.startswith(";;;"):
                continue
            clean = line.split("#", 1)[0].strip()
            parts = clean.split()
            if len(parts) < 2:
                continue
            word = re.sub(r"\(\d+\)$", "", parts[0]).lower()
            if not word.isalpha():
                continue
            # Strip stress digits 0, 1, 2 for strict homophone collision detection
            phones = " ".join(re.sub(r"[012]$", "", p) for p in parts[1:])
            pronunciations.setdefault(word, []).append(phones)
    return pronunciations


def uk_rp_keys(arpabet_list: list[str]) -> set[str]:
    """Compute both US ARPAbet and approximate non-rhotic UK RP phonetic keys.

    Dropping coda R (before consonant or word end) catches UK RP homophones
    such as boar/bore, pour/pore, floor/flaw, oar/ore, more/moor.
    """
    keys: set[str] = set()
    vowels = {
        "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY",
        "IH", "IY", "OW", "OY", "UH", "UW",
    }
    for pron in arpabet_list:
        keys.add("US:" + pron)
        toks = pron.split()
        rp: list[str] = []
        for idx, tok in enumerate(toks):
            nxt = toks[idx + 1] if idx + 1 < len(toks) else None
            if tok == "R" and (nxt is None or nxt not in vowels):
                continue
            if tok == "ER" and (nxt is None or nxt not in vowels):
                rp.append("AH")
                continue
            # Merge AO/AA before dropped coda R (flaw/floor, paw/pour)
            if tok == "AO":
                rp.append("AO")
            else:
                rp.append(tok)
        keys.add("RP:" + " ".join(rp))
    return keys


def is_valid_orthography(word: str) -> bool:
    return bool(ASCII_WORD_RE.match(word))


def is_uk_us_divergent(word: str) -> bool:
    if word in UK_US_DIVERGENT:
        return True
    # Catch obvious British -our / -oured suffixes without falsely banning true -our roots (poured, scoured, devoured, toured)!
    if word in {"poured", "pouring", "scoured", "scouring", "devoured", "devouring", "toured", "touring", "soured", "flour", "floured", "flours", "hour", "hours", "four", "pour", "pours", "sour", "sours", "tour", "tours", "scour", "scours", "devour", "devours", "velour", "contour", "detour", "detoured", "outpour"}:
        return False
    if word.endswith(("our", "ours", "oured", "ouring")) and len(word) >= 6:
        return True
    return False


# Substring safety guard (catches inflections/compounds of sexual organs, profanity, slurs, violence)
SAFETY_SUBSTR_RE = re.compile(
    r"(hymen|clit|vulv|vagin|cervi|uterus|ovar|fallop|placen|umbilic|embryo|fetus|foetus|"
    r"penis|penile|phall|scrot|testic|prostat|urethra|epidid|foreskin|prepuce|sperm|semen|"
    r"ejacul|orgasm|libido|coitus|genital|gonad|pubic|groin|perine|rectum|rectal|sphinct|"
    r"buttock|nipple|areola|mammary|cleavag|crotch|menstru|tampon|condom|dildo|fetish|"
    r"erotic|prostit|brothel|bordello|harlot|whore|slut|concubin|orgy|incest|sodom|pedoph|molest|"
    r"threesome|foursome|twosome|fivesome|blowjob|handjob|footjob|rimjob|gangbang|creampie|"
    r"bukkake|stripteas|foreplay|intercours|aphrodis|penetrat|transvest|porn|hentai|cuckold|"
    r"negligee|bustier|peepshow|peephole|masseur|masseuse|pussy|dickhead|cocksuck|cockfight|"
    r"shit|fuck|bitch|cunt|bastard|goddamn|damnation|pisser|pissing|pooper|sleaz|slobber|"
    r"snotty|gassy|racist|sexist|sexism|sexuality|bigotr|stupidit|harass|assail|assassin|"
    r"slaver|enslav|manslay|bloodbath|bloodstain|bloodstream|bloodsuck|bloodlust|bloodworm|"
    r"bloodline|bloodmob|lifeblood|pureblood|blueblood|bloody|deadly|undead|deadbeat|deadfall|"
    r"deadlock|deathtrap|decapitat|cremat|blackfac|breastmilk|biops|addict|persecut|"
    r"gunshot|gunfire|gunboat|gunfight|gunplay|gunpoint|popgun|blowgun|machinegun|gunner|"
    r"gunstock|gunlock|gunsling|penknife|jackknife|pocketknife|swordplay|battlef|battleg|"
    r"battleship|battlew|bombsit|bombard|weapon|killjoy|overkill|painkill|hellhole|hellhound|"
    r"hellfire|shellshock|straitjacket|salmonella|pesticid|herbicid|toxicit|urination|"
    r"dunghill|pinprick|foxhunt|swastika|holocaust|genocid|homicid|suicid|manslaught|"
    r"tortur|cremator|mortuar|penitentiar|guillotin|gallows|bazooka|switchblad|landmine|"
    r"minefield|sharpshoot|asshole|wanker|cybersex|nymphoman|voyeur|gigolo|adulter|"
    r"bondage|homosex|retard|psychopath|imbecil|cretin|enema|catheter|mammogram|chemoth|"
    r"methadon|amphetam|morphin|fentanyl|heroin|cocain|narcot|hemorrh|gangren|sepsis|"
    r"syphil|gonorr|chlamyd|witch|occult|blasphem|heresy|purgator)"
)


def is_safe(word: str) -> bool:
    if word in SAFETY_BANNED:
        return False
    if SAFETY_SUBSTR_RE.search(word):
        return False
    if word.endswith(("ostomy", "ectomy", "oscopy", "plasty", "emia", "uria", "rrhea")):
        return False
    return True


def is_valid_adj(word: str) -> bool:
    if not is_valid_orthography(word) or is_uk_us_divergent(word) or not is_safe(word):
        return False
    # Reserve -ed strictly for Slot 2 (Past-Tense Verbs) and ban -ing/-s for unambiguous slots
    if word.endswith(("ed", "ing", "s")):
        return False
    if word.endswith(("er", "est")) and word not in POSITIVE_ER_EST_ADJS:
        return False
    return True


def is_valid_noun(word: str) -> bool:
    if not is_valid_orthography(word) or is_uk_us_divergent(word) or not is_safe(word):
        return False
    if word.endswith(("ing", "ed")):
        return False
    if word.endswith("s") and word not in ALLOWED_SINGULAR_S_NOUNS:
        return False
    return True


def is_valid_verb(word: str) -> bool:
    if not is_valid_orthography(word) or is_uk_us_divergent(word) or not is_safe(word):
        return False
    if word in CLEAN_IRREGULAR_PAST_VERBS:
        return True
    if not word.endswith("ed") or len(word) < 4:
        return False
    # Exclude non-past nouns/present-tense stems ending in -ed (ragweed, embed, woodshed, sled, etc.)
    if word in {"embed", "shed", "sled", "shred", "bred", "pled", "fled", "need", "feed", "seed", "reed", "deed", "creed", "bleed", "speed", "greed", "tweed", "steed"}:
        return False
    if word.endswith(("weed", "seed", "feed", "reed", "sled")):
        return False
    if word.endswith("shed") and not word.endswith(("ashed", "eshed", "ished", "oshed", "ushed")):
        return False
    return True


CLEAN_IRREGULAR_INTRANS_VERBS = frozenset({
    "shone", "swam", "rose", "fell", "stood", "sat", "slept", "woke", "awoke",
    "crept", "slid", "spun", "leapt", "sprang", "shrank", "clung", "burst",
    "sank", "flew", "blew", "grew", "rode", "ran", "came", "went",
    "knelt", "fled", "sped",
})

SPELLING_TRICKY_RE = re.compile(
    r"(gn|kn|wr|ps|mn|ough|eigh|eau|que$|ette$|aire$|eur$|oir$|ois$|sche|tsch|rrh|ae|oe|ii|uu|ph)"
)
SPELLING_EASY_ALLOW = frozenset({
    "phone", "photo", "dolphin", "elephant", "gopher", "trophy", "sphere", "graph",
    "knot", "knight", "knit", "knob", "wrench", "wreath", "wrist", "write", "wrote",
    "dough", "bough", "plough", "trough", "sleigh", "eight", "weight", "bright",
    "night", "light", "flight", "sight",
})


def is_spelling_tricky(word: str) -> bool:
    if word in SPELLING_EASY_ALLOW:
        return False
    return bool(SPELLING_TRICKY_RE.search(word))


def is_valid_verb_intr(word: str) -> bool:
    if not is_valid_orthography(word) or is_uk_us_divergent(word) or not is_safe(word):
        return False
    if word in CLEAN_IRREGULAR_INTRANS_VERBS:
        return True
    if not word.endswith("ed") or len(word) < 4:
        return False
    return True


def is_valid_adv(word: str) -> bool:
    if not is_valid_orthography(word) or is_uk_us_divergent(word) or not is_safe(word):
        return False
    return word.endswith("ly") and 5 <= len(word) <= 10


def is_valid_prep(word: str) -> bool:
    if not is_valid_orthography(word) or is_uk_us_divergent(word) or not is_safe(word):
        return False
    return 4 <= len(word) <= 10


def deduplicate_phonetic(
    words: list[str],
    cmu_map: dict[str, list[str]],
    reserved_keys: dict[str, str] | None = None,
) -> tuple[list[str], list[tuple[str, str]]]:
    """Keep first/highest-priority word for each US ARPAbet & UK RP phonetic key.

    When `reserved_keys` is supplied, mutates it in-place so homophones are
    eliminated BOTH within each slot AND globally across all 6 slots!
    """
    seen_keys: dict[str, str] = reserved_keys if reserved_keys is not None else {}
    kept: list[str] = []
    dropped: list[tuple[str, str]] = []

    for w in words:
        prons = cmu_map.get(w)
        if not prons:
            kept.append(w)
            continue
        keys = uk_rp_keys(prons)
        collision = None
        for k in keys:
            if k in seen_keys:
                collision = seen_keys[k]
                break
        if collision is not None:
            dropped.append((w, collision))
            continue
        for k in keys:
            seen_keys[k] = w
        kept.append(w)

    return kept, dropped
