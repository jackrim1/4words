"""Prototype Light Option A (Zero-bloat, 0-KB Typed Grammar) on the cleaned wordlists:
- Quarantines ONLY the ~135 purely mental/speech/eating/buying/wearing verbs to Animate creatures
  (eliminates 'photo guessed', 'anvil wanted', 'chair loved', 'spoon baked', 'kettle bought')
- Quarantines ONLY the ~105 purely mood/personality & food-taste adjectives to Animate / Food nouns
  (eliminates 'sleepy droplet', 'polite brick', 'spicy hammer', 'cheesy compass')
- Keeps Habited nouns compact (~4,050, preserving ~83%+ short <=8-char words!)
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path("/Users/j/code/fourwords")
sys.path.insert(0, str(ROOT / "pipeline"))
from word_scoring import load_brysbaert
sys.path.insert(0, str(ROOT / "scripts"))
from eval_typed_grammar import FOOD_PLANT_WORDS, feistel_permute

# Purely mental / emotional / speech / eating / buying / wearing / craft verbs -> ANIMATE ONLY!
V_MENTAL_SENTIENT_ONLY = {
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
}

# Purely human/animal mood & personality adjectives -> ANIMATE ONLY!
A_MOOD_ONLY = {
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
}

# Purely food/taste adjectives -> FOOD/PLANT ONLY!
A_TASTE_ONLY = {
    "tasty", "yummy", "spicy", "salty", "tangy", "zesty", "minty", "fruity",
    "nutty", "cheesy", "crispy", "crunchy", "flaky", "crumbly", "chewy",
    "ripe", "toasty", "peachy", "crusty", "soupy", "fizzy", "bland",
    "edible", "hearty", "herbal",
}


def unpack_light_a(
    idx: int,
    n_anim: list[str],
    n_food: list[str],
    n_other: list[str],
    v_gen: list[str],
    v_sent: list[str],
    a_univ: list[str],
    a_mood: list[str],
    a_taste: list[str],
) -> tuple[str, str, str, str]:
    NA, NF, NO = len(n_anim), len(n_food), len(n_other)
    VG, VS = len(v_gen), len(v_sent)
    AU, AM, AT = len(a_univ), len(a_mood), len(a_taste)
    all_n = n_anim + n_food + n_other
    all_v = v_gen + v_sent
    N_ALL = len(all_n)
    V_ALL = len(all_v)

    P2_FULL = N_ALL * AU + NA * AM + NF * AT
    boxes = [
        ("Anim",  0,       NA, V_ALL, P2_FULL - AU - AM),
        ("Food",  NA,      NF, VG,    P2_FULL - AU - AT),
        ("Other", NA + NF, NO, VG,    P2_FULL - AU),
    ]
    rem = idx
    for cls, n_off, n_cnt, v_cnt, p2_cnt in boxes:
        sz = n_cnt * v_cnt * p2_cnt
        if rem < sz:
            p1 = rem // p2_cnt
            p2 = rem % p2_cnt
            n1_l = p1 // v_cnt
            v_i = p1 % v_cnt
            n1_i = n_off + n1_l

            s0 = AU * (N_ALL - 1)
            if p2 < s0:
                ai = p2 // (N_ALL - 1)
                n2i = p2 % (N_ALL - 1)
                if n2i >= n1_i:
                    n2i += 1
                return all_n[n1_i], all_v[v_i], a_univ[ai], all_n[n2i]
            p2 -= s0

            na_eff = NA - (1 if cls == "Anim" else 0)
            s1 = AM * na_eff
            if p2 < s1:
                ai = p2 // na_eff
                n2l = p2 % na_eff
                if cls == "Anim" and n2l >= n1_l:
                    n2l += 1
                return all_n[n1_i], all_v[v_i], a_mood[ai], n_anim[n2l]
            p2 -= s1

            nf_eff = NF - (1 if cls == "Food" else 0)
            ai = p2 // nf_eff
            n2l = p2 % nf_eff
            if cls == "Food" and n2l >= n1_l:
                n2l += 1
            return all_n[n1_i], all_v[v_i], a_taste[ai], n_food[n2l]
        rem -= sz
    raise ValueError("out of range")


def main() -> None:
    brys = load_brysbaert(ROOT / "data/raw/brysbaert_concreteness.tsv")
    adjs = (ROOT / "data/generated/adj.txt").read_text().splitlines()
    verbs = (ROOT / "data/generated/verb.txt").read_text().splitlines()
    nouns = (ROOT / "data/generated/noun.txt").read_text().splitlines()
    animals_file = set((ROOT / "data/generated/animals.txt").read_text().splitlines()) | {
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
    }

    # Use top 500 verbs (all crisp!) and top 700 adjs (all crisp!) -> NO bloat!
    hab_adjs = adjs[:700]
    a_mood = [a for a in hab_adjs if a in A_MOOD_ONLY]
    a_taste = [a for a in hab_adjs if a in A_TASTE_ONLY and a not in A_MOOD_ONLY]
    a_univ = [a for a in hab_adjs if a not in A_MOOD_ONLY and a not in A_TASTE_ONLY]

    hab_verbs = verbs[:520]
    v_sent = [v for v in hab_verbs if v in V_MENTAL_SENTIENT_ONLY]
    v_gen = [v for v in hab_verbs if v not in V_MENTAL_SENTIENT_ONLY]

    # Find smallest N_HAB that clears 3.6844T + 100B margin!
    TARGET = 3_684_358_589_440
    for n_cut in range(3750, 4600, 50):
        pool = nouns[:n_cut]
        na = [w for w in pool if w in animals_file]
        nf = [w for w in pool if w not in animals_file and w in FOOD_PLANT_WORDS]
        no = [w for w in pool if w not in animals_file and w not in FOOD_PLANT_WORDS]
        NA, NF, NO = len(na), len(nf), len(no)
        VG, VS = len(v_gen), len(v_sent)
        AU, AM, AT = len(a_univ), len(a_mood), len(a_taste)
        N_ALL = NA + NF + NO
        P2 = N_ALL * AU + NA * AM + NF * AT
        tot = (
            NA * (VG + VS) * (P2 - AU - AM)
            + NF * VG * (P2 - AU - AT)
            + NO * VG * (P2 - AU)
        )
        if tot >= TARGET + 80_000_000_000:
            break

    print("=== LIGHT OPTION A SUMMARY ===")
    print(f"Adjs (top 700): Univ={AU}, Mood={AM}, Taste={AT}")
    print(f"Verbs (top 520): General={VG}, Mental/Sentient-only={VS}")
    print(f"Nouns (top {N_ALL}): Anim={NA}, Food={NF}, Other={NO}")
    print(f"Capacity: {tot:,} ({tot/1e12:.3f}T) vs Target {TARGET:,} -> margin {(tot-TARGET)/1e9:+.1f}B")

    # Fetch cleaned LIVE Habited control grids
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

    pairs = []
    for s in hab:
        t = int(s["tierIdx"])
        p = feistel_permute(t, tot, 42, 0x51A7F3C9B2E4810D)
        w = unpack_light_a(p, na, nf, no, v_gen, v_sent, a_univ, a_mood, a_taste)
        pairs.append((s["live"], " ".join(w)))

    sent_set = set(v_sent)
    anim_set = set(na)
    mood_set = set(a_mood)
    taste_set = set(a_taste)
    food_set = set(nf)

    def stats(ps: list[str], label: str) -> None:
        ws = [p.split() for p in ps]
        al = sum(len(w) for r in ws for w in r) / (4 * len(ws))
        le8 = sum(1 for r in ws if all(len(w) <= 8 for w in r)) / len(ws) * 100
        le7 = sum(1 for r in ws if all(len(w) <= 7 for w in r)) / len(ws) * 100
        m_cl = sum(1 for r in ws if r[0] not in anim_set and r[1] in sent_set) / len(ws) * 100
        a_cl = sum(1 for r in ws if r[2] in mood_set and r[3] not in anim_set) / len(ws) * 100
        f_cl = sum(1 for r in ws if r[2] in taste_set and r[3] not in food_set) / len(ws) * 100
        print(f"  {label:18s} | avgLen={al:.2f} | all<=8={le8:4.1f}% | all<=7={le7:4.1f}% | MentalClash={m_cl:4.1f}% | MoodClash={a_cl:4.1f}% | FoodClash={f_cl:4.1f}%")

    print("\n=== METRICS (396 Habited control grids) ===")
    stats([p[0] for p in pairs], "Cleaned LIVE")
    stats([p[1] for p in pairs], "Light Option A")

    print("\n=== 25 SIDE-BY-SIDE EXAMPLES (Cleaned LIVE vs Light Option A) ===")
    for i in range(25):
        print(f"{i+1:2d}  {pairs[i][0]:36s}  |  {pairs[i][1]}")


if __name__ == "__main__":
    main()
