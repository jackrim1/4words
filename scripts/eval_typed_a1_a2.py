"""Compare Option A1 (Cleaned Typed Grammar for <= 75 km, 3.68T) vs
Option A2 (Tight Typed Grammar for <= 50 km, 2.17T) vs LIVE on the exact same Habited grids!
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

sys.path.insert(0, str(ROOT / "scripts"))
from eval_typed_grammar import (
    A_ANIMATE_ONLY,
    A_FOOD_ONLY,
    A_PLACE_WEATHER_ONLY,
    BANNED_NEW_NOUNS,
    DYN_PLACE_NATURE_WORDS,
    FOOD_PLANT_WORDS,
    STRICT_BAD_ADJS,
    V_DYN_CLEAN,
    V_OBJ_REALLY_GOOD,
    feistel_permute,
    unpack_typed,
)

# Strictly CLEAN, positive/neutral universal replacement adjectives (NO boozy/grisly/carsick/snippy!)
CLEAN_UNIV_ADJS = [
    "ornate", "homemade", "stellar", "moonlit", "alpine", "gallant", "orderly",
    "distinct", "organic", "bluish", "gusty", "hilly", "frothy", "spiny",
    "frugal", "tactful", "soulful", "concise", "diverse", "positive",
    "emerald", "cobalt", "indigo", "ivory", "coral", "crimson", "scarlet",
    "magenta", "ochre", "pewter", "silvery", "gilded", "starlit", "checkered",
    "striped", "spotted", "speckled", "dappled", "carved", "painted", "quilted",
    "knitted", "braided", "pleated", "domed", "arched", "curved", "tapered",
    "matte", "velvety", "brassy", "woody", "foamy", "savory", "creamy",
    "juicy", "sugary", "buttery", "tranquil", "jaunty", "dapper", "cozy",
    "timeless", "endless", "spotless", "flawless", "precious", "glorious",
    "charming", "striking", "glowing", "gleaming", "shining", "sparkling",
    "vibrant", "radiant", "luminous", "celestial", "whimsical", "jovial",
    "buoyant", "resilient", "steadfast", "stalwart", "intrepid", "dauntless",
    "gracious", "courteous", "generous", "curious", "patient", "devoted",
    "idyllic", "pastoral", "verdant", "sylvan", "maritime", "nautical",
    "glacial", "boreal", "vernal", "autumnal", "nocturnal", "diurnal",
    "amber", "auburn", "russet", "tawny", "mahogany", "ebony", "saffron",
    "cerulean", "turquoise", "fuchsia", "burgundy", "charcoal", "alabaster",
    "porcelain", "ceramic", "granite", "basalt", "oaken", "ashen", "woolen",
    "leathery", "feathery", "mossy", "bushy", "twiggy", "reedy", "marshy",
    "misty", "breezy", "breezy", "crisp", "brisk", "snug", "plush",
]

# Extra-tight V_OBJ (~140 best physical/spatial/visual/affecting verbs — NO 'slotted', 'scuffed', 'loosened', 'prolonged', 'widened', 'enlarged', 'revived', 'renewed', 'restored', 'expanded', 'hooked', 'reached')
V_OBJ_TIGHT = {
    "held", "hid", "covered", "framed", "shaded", "matched", "mirrored",
    "sheltered", "enclosed", "contained", "blocked", "shielded", "guarded",
    "protected", "anchored", "linked", "joined", "paired", "connected",
    "bridged", "divided", "crossed", "sealed", "lined", "faced", "veiled",
    "cloaked", "wrapped", "draped", "outlined", "crowned", "topped",
    "shadowed", "masked", "concealed", "uncovered", "bounded", "circled",
    "banded", "meshed", "aligned", "centered", "spaced", "grouped",
    "attached", "fastened", "secured", "wedged", "braced", "balanced",
    "lodged", "seated", "suspended", "sheathed", "padded", "coated",
    "plated", "glazed", "crusted", "warmed", "cooled", "chilled", "filled",
    "darkened", "dimmed", "softened", "sweetened", "tinted", "marked",
    "stamped", "shaped", "enriched", "enhanced", "adorned", "decorated",
    "trimmed", "dazzled", "impressed", "amused", "thrilled", "calmed",
    "soothed", "welcomed", "lured", "attracted", "revealed", "displayed",
    "pictured", "captured", "preserved", "kept", "muffled", "silenced",
    "roused", "combined", "merged", "fused", "united", "blended", "mixed",
    "tangled", "dangled", "tilted", "tipped", "toppled", "struck", "cracked",
    "broke", "shook", "rattled", "snapped", "dropped", "lifted", "raised",
    "lowered", "grazed", "brushed", "bounced", "rolled", "turned", "swung",
    "waved", "twirled", "rustled", "ruffled", "swished", "soaked", "splashed",
    "spilled", "melted", "froze", "thawed", "blurred", "smudged", "warped",
    "scattered", "quenched", "ignited", "kindled", "powered", "carried",
    "brought", "gave", "saved", "helped", "healed", "blessed", "uplifted",
    "refreshed", "beamed", "guided", "rang", "sank", "blew", "fed", "piled",
    "opened", "closed", "stopped", "passed", "changed", "made",
}


def build_clean_nouns(raw_nouns: list[str], brys: dict, animals_file: set[str], forbidden: set[str], target_n: int, conc_min: float = 3.5) -> tuple[list[str], list[str], list[str], list[str]]:
    """Filter strictly concrete physical nouns (conc >= conc_min) to strip out 'hassle', 'sin', 'caste', 'loan', 'billion', 'footnote', 'thingy', 'mayday', 'vogue'."""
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
        "duckling", "gosling", "piglet", "lamb", "cub", "pup", "joey",
        "owlet", "eaglet", "corgi", "poodle", "beagle", "terrier", "collie",
        "bulldog", "retriever", "spaniel", "pug", "dachshund", "greyhound",
        "mastiff", "tabby", "calico", "chimp", "jaybird", "glowworm", "cockatoo",
        "bobtail", "basilisk", "axolotl", "papillon", "panther",
    }
    # Extra role/abstract/weird endings to exclude from concrete Habited pool
    extra_bad_n = BANNED_NEW_NOUNS | {
        "sin", "hassle", "caste", "billion", "footnote", "headlock", "loan",
        "thingy", "mayday", "vogue", "text", "ethyl", "copilot", "marcher",
        "cleaner", "packer", "dumper", "pourer", "gumshoe", "cooker",
        "quintet", "lunchtime", "daybreak", "manual", "buffet", "parish",
        "gender", "fame", "trend", "sham", "duet", "pro", "warp", "span",
        "mile", "north", "south", "east", "west", "runoff", "stipend",
        "lodger", "renter", "blocker", "cutter", "cackle", "trace", "imprint",
        "headline", "lotto", "methane", "footpad", "breastplate",
    }
    clean = []
    for w in raw_nouns:
        if w in extra_bad_n or w in forbidden:
            continue
        d = brys.get(w)
        if d and d["conc"] < conc_min and w not in EXTRA_ANIM:
            continue
        # Exclude -er human agents except known objects
        if len(w) >= 6 and w.endswith(("er", "or")) and d and d["conc"] < 4.2 and w not in DYN_PLACE_NATURE_WORDS and w not in EXTRA_ANIM:
            continue
        clean.append(w)

    # Add up to 140 short familiar animals from animals.txt
    extra_anim = sorted(
        [a for a in animals_file if a not in set(clean) and a not in forbidden and is_valid_noun(a) and len(a) <= 8],
        key=lambda w: (len(w), w),
    )[:140]
    pool = clean[: max(0, target_n - len(extra_anim))] + extra_anim

    n_anim = [w for w in pool if w in EXTRA_ANIM]
    used = set(n_anim)
    n_dyn = [w for w in pool if w not in used and w in DYN_PLACE_NATURE_WORDS]
    used |= set(n_dyn)
    n_food = [w for w in pool if w not in used and w in FOOD_PLANT_WORDS]
    used |= set(n_food)
    n_obj = [w for w in pool if w not in used]
    return n_anim, n_dyn, n_food, n_obj


def main() -> None:
    brys = load_brysbaert(ROOT / "data/raw/brysbaert_concreteness.tsv")
    raw_adjs = (ROOT / "data/generated/adj.txt").read_text().splitlines()
    raw_verbs = (ROOT / "data/generated/verb.txt").read_text().splitlines()
    raw_nouns = (ROOT / "data/generated/noun.txt").read_text().splitlines()
    animals_file = set((ROOT / "data/generated/animals.txt").read_text().splitlines())

    # Clean curated 750 adjs (NO boozy/grisly/carsick/snippy!)
    base_adjs = [a for a in raw_adjs if a not in STRICT_BAD_ADJS]
    adj_set = set(base_adjs)
    verb_set = set(raw_verbs)
    noun_set = set(raw_nouns)
    extras = []
    for w in CLEAN_UNIV_ADJS:
        if w not in adj_set and w not in verb_set and w not in noun_set and is_valid_adj(w):
            extras.append(w)
            adj_set.add(w)
    adjs_750 = (base_adjs + extras)[:750]
    a_anim = [a for a in adjs_750 if a in A_ANIMATE_ONLY]
    a_food = [a for a in adjs_750 if a in A_FOOD_ONLY and a not in A_ANIMATE_ONLY]
    a_place = [a for a in adjs_750 if a in A_PLACE_WEATHER_ONLY and a not in A_ANIMATE_ONLY and a not in A_FOOD_ONLY]
    used_a = set(a_anim) | set(a_food) | set(a_place)
    a_univ = [a for a in adjs_750 if a not in used_a]

    # Fetch live Habited control grids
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
        out.push({ tierIdx: r.tierLocalIdx.toString(), live: r.phrase });
      }
    }
    console.log(JSON.stringify(out));
    """
    res = subprocess.run(["node", "--input-type=module", "-e", node_code], cwd=str(ROOT), capture_output=True, text=True, check=True)
    hab = json.loads(res.stdout)

    # Config A1: <= 75 km (3.684T) — Conc>=3.5 concrete nouns (5,150), clean 750 adjs, V_OBJ=237
    v_obj_a1 = [v for v in raw_verbs if v in V_OBJ_REALLY_GOOD]
    v_dyn_a1 = [v for v in raw_verbs if v in V_DYN_CLEAN and v not in set(v_obj_a1)]
    v_sent_a1 = [v for v in raw_verbs if v not in set(v_obj_a1) and v not in set(v_dyn_a1)]
    na1, nd1, nf1, no1 = build_clean_nouns(raw_nouns, brys, animals_file, adj_set | verb_set, 5150, conc_min=3.5)

    # Config A2: <= 50 km (2.17T) — Top 3,900 ultra-concrete nouns (Conc>=3.8!), clean 750 adjs, TIGHT V_OBJ=162!
    v_obj_a2 = [v for v in raw_verbs if v in V_OBJ_TIGHT]
    v_dyn_a2 = [v for v in raw_verbs if v in (V_DYN_CLEAN | (V_OBJ_REALLY_GOOD - V_OBJ_TIGHT)) and v not in set(v_obj_a2)]
    v_sent_a2 = [v for v in raw_verbs if v not in set(v_obj_a2) and v not in set(v_dyn_a2)]
    na2, nd2, nf2, no2 = build_clean_nouns(raw_nouns, brys, animals_file, adj_set | verb_set, 4100, conc_min=3.8)

    def cap(na, nd, nf, no, vo, vd, vs):
        NA, ND, NF, NO = len(na), len(nd), len(nf), len(no)
        VO, VD, VS = len(vo), len(vd), len(vs)
        AU, AA, AF, AP = len(a_univ), len(a_anim), len(a_food), len(a_place)
        N_ALL = NA + ND + NF + NO
        V_ALL = VO + VD + VS
        P2 = N_ALL * AU + NA * AA + NF * AF + ND * AP
        tot = (
            NA * V_ALL * (P2 - AU - AA)
            + ND * (VO + VD) * (P2 - AU - AP)
            + NF * VO * (P2 - AU - AF)
            + NO * VO * (P2 - AU)
        )
        anim_pct = (NA * V_ALL) / (NA * V_ALL + ND * (VO + VD) + (NF + NO) * VO) * 100
        return tot, anim_pct

    tot1, ap1 = cap(na1, nd1, nf1, no1, v_obj_a1, v_dyn_a1, v_sent_a1)
    tot2, ap2 = cap(na2, nd2, nf2, no2, v_obj_a2, v_dyn_a2, v_sent_a2)
    print(f"Adjs (750 clean): Univ={len(a_univ)}, Anim={len(a_anim)}, Food={len(a_food)}, Place={len(a_place)}")
    print(f"A1 (<=75km, need 3.684T): N={len(na1)+len(nd1)+len(nf1)+len(no1)} (Anim={len(na1)}) | V_OBJ={len(v_obj_a1)} -> Cap={tot1/1e12:.3f}T | Anim subj={ap1:.1f}%")
    print(f"A2 (<=50km, need 2.170T): N={len(na2)+len(nd2)+len(nf2)+len(no2)} (Anim={len(na2)}) | V_OBJ={len(v_obj_a2)} -> Cap={tot2/1e12:.3f}T | Anim subj={ap2:.1f}%")

    rows = []
    for s in hab:
        t = int(s["tierIdx"])
        p1 = feistel_permute(t, tot1, 42, 0x51A7F3C9B2E4810D)
        w1 = unpack_typed(p1, na1, nd1, nf1, no1, v_obj_a1, v_dyn_a1, v_sent_a1, a_univ, a_anim, a_food, a_place)
        # Map t into A2 domain modulo 2.17T for sampling
        p2 = feistel_permute(t % min(tot2, 2_170_000_000_000), tot2, 42, 0x73B9E1A4C5D2803F)
        w2 = unpack_typed(p2, na2, nd2, nf2, no2, v_obj_a2, v_dyn_a2, v_sent_a2, a_univ, a_anim, a_food, a_place)
        rows.append((s["live"], f"{w1[0]} {w1[1]} {w1[2]} {w1[3]}", f"{w2[0]} {w2[1]} {w2[2]} {w2[3]}"))

    def metrics(ps, label):
        ws = [p.split() for p in ps]
        al = sum(len(w) for r in ws for w in r) / (4 * len(ws))
        le8 = sum(1 for r in ws if all(len(w) <= 8 for w in r)) / len(ws) * 100
        le7 = sum(1 for r in ws if all(len(w) <= 7 for w in r)) / len(ws) * 100
        conc = sum(brys[w]["conc"] for r in ws for w in [r[0], r[3]] if w in brys) / max(1, sum(1 for r in ws for w in [r[0], r[3]] if w in brys))
        print(f"  {label:20s} | avgLen={al:.2f} | all<=8={le8:4.1f}% | all<=7={le7:4.1f}% | nounConc={conc:.2f}")

    print("\n=== METRICS ===")
    metrics([r[0] for r in rows], "LIVE (<=75km)")
    metrics([r[1] for r in rows], "A1 Clean (<=75km)")
    metrics([r[2] for r in rows], "A2 Tight (<=50km)")

    print("\n=== 25 SIDE-BY-SIDE EXAMPLES ===")
    print(f"{'#':>2}  {'LIVE (current)':34s}  {'A1 Clean Typed (<=75km)':34s}  {'A2 Tight Typed (<=50km)':34s}")
    print("-" * 108)
    for i in range(25):
        print(f"{i+1:2d}  {rows[i][0]:34s}  {rows[i][1]:34s}  {rows[i][2]:34s}")

if __name__ == "__main__":
    main()
