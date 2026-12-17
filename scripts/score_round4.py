"""Round 4 Word Scoring Engine (Final Candidate):
Smooth Merit Scoring prioritizing Short, Well-Known Animate Creatures & Simple Everyday Objects.

- Top 4,700 overall nouns -> Land (short animate creatures like dog/cat/parrot/fox/owl/otter
  + simple everyday tangible objects like cup/hat/lamp/boat/cake/kite score highest;
  long/formal/architectural/technical words like sextant/courtyard/promenade score low -> Ocean;
  human roles like magistrate are excluded completely).
- Next 3,800 overall nouns -> Ocean (100% real Brysbaert English words, zero web2 gibberish).
- Top 750 short, positive/neutral, combinatorially versatile adjectives (nice, warm, tiny, bright...).
- Top 600 strictly transitive verbs (~545 regular -ed + ~55 short unambiguous irregulars like
  found, built, caught, held, kept, made, sold, took, gave, stole, wore, paid, threw, sang).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_adjs import CORE_PRIME_ADJS, SECONDARY_ADJS
from build_nouns import OBJECT_PRIORITY, OCEAN_TECH_PRIORITY
from build_verbs import TRANSITIVE_ED_VERBS
from score_experiments import (
    HIGH_VERSATILITY_ADJS,
    HIGH_VERSATILITY_VERBS,
    freq_points,
    is_valid_irreg_verb,
    known_points,
    load_brysbaert,
    syllable_count,
    verb_brys_lookup,
)
from score_round2 import CLEAN_IRREGULAR_TRANSITIVE
from score_round3 import (
    BANNED_ADJS_R3,
    BANNED_VERBS_R3,
    EXTRA_BAD_NOUNS_R3,
    is_role_noun,
)
from word_filters import (
    deduplicate_phonetic,
    is_valid_adj,
    is_valid_noun,
    is_valid_verb,
    load_cmudict,
)

CMU = ROOT / "data/raw/cmudict.dict"
ANIMALS_FILE = ROOT / "data/generated/animals.txt"
EXP_ROOT = ROOT / "data/eval/experiments"

BANNED_ADJS_R4 = BANNED_ADJS_R3 | {
    "flirty", "barren", "coy", "sulky", "rowdy", "uptight", "ducky", "bodily", "freaky",
    "shifty", "ghostly", "wheezy", "manly", "vague", "sane", "driven",
    "actual", "humane", "docile", "discreet", "burly", "airborne",
    "extreme", "intense", "indoor", "outdoor", "southern", "northern",
    "eastern", "western", "chosen", "spoken", "written", "broken",
    "stolen", "frozen", "hidden", "swollen", "rotten", "sunken",
    "male", "female", "single", "double", "triple", "whole", "half",
    "late", "early", "extra", "super", "ultra", "mega", "micro",
    "legal", "royal", "local", "vocal", "focal", "moral", "total",
    "equal", "final", "ideal", "vital", "real", "true", "free", "open",
    "close", "near", "far", "high", "low", "wide", "deep", "flat",
    # Wait — keep short universal visual/friendly ones (real, true, free, open, near, far, high, low, wide, deep, flat, royal, local, ideal, whole, early, late, extra, golden, sunken, hidden)!
} - {
    "real", "true", "free", "open", "close", "near", "far", "high", "low",
    "wide", "deep", "flat", "royal", "local", "ideal", "whole", "early",
    "late", "extra", "hidden", "frozen", "chosen", "sunken", "northern",
    "southern", "eastern", "western", "indoor", "outdoor", "super",
}

BANNED_VERBS_R4 = BANNED_VERBS_R3 | {
    "polled", "quoted", "ushered", "exhausted", "skimmed", "sloped",
    "conceived", "occupied", "inferred", "portrayed", "stylized",
    "predicted", "pronounced", "married", "resisted", "emitted",
}

EXTRA_BAD_NOUNS_R4 = EXTRA_BAD_NOUNS_R3 | {
    "decapitation", "deathtrap", "cremation", "blackface", "breastmilk",
    "biopsy", "earache", "addiction", "persecutor", "guy", "cabdriver",
    "skydiver", "adventurer", "gamer", "leaseholder", "joker", "magistrate",
    "darer", "buster", "questioner", "compromiser", "moonlighter",
    "submariner", "doppelganger", "sterilizer", "fib", "gutter", "imbalance",
    "commandment", "ejection", "severity", "parlay", "election", "defense",
    "senate", "stunt", "payback", "millionth", "intermission", "liberation",
    "supervision", "audacity", "significance", "aeration", "pleasantry",
    "dexterity", "logarithm", "abracadabra", "subcompact", "exhale",
    "bogey", "alum", "site", "browser", "scrawl", "gallop", "blinker",
    "scooper", "cottonmouth", "cryptograph", "carpetbag", "congregation",
    "persecutor", "lowercase", "sideswipe", "shovelful", "whiskbroom",
    "photomontage", "tinplate", "peeve", "infield", "multiplex",
    "inductor", "beefsteak", "kleenex", "unpin", "associate", "faux", "fruiter", "audition",
    "shocker", "tickler", "creeper", "peeper", "scrapper", "appraiser", "snorkeler",
    "devotee", "chaperon", "octopi", "bloodhound", "trampled", "cockpit", "tepee",
    "nincompoop", "assessor", "tearjerker", "speedball", "stickler", "peewee",
    "schoolyard", "schoolroom", "candleholder", "disfavor", "arrogance", "turmoil",
}

EXTRA_SAFETY_SUBSTR_R4 = re.compile(
    r"(decapitat|cremat|blackfac|deathtrap|breastmilk|biops|addict|"
    r"persecut|witch|occult|blasphem|heresy|purgator|abortion|suicide|"
    r"homicid|murder|tortur|slaughter|massacr|terror|hijack|kidnap|"
    r"arson|felon|convict|prison|dungeo|guillotin|gallows|corpse|cadaver|"
    r"cemetery|morgue|autops|cancer|leukem|melanom|diabet|asthma|epilep|"
    r"schizo|psychot|neurot|dement|alzheimer|malaria|cholera|typhoid|"
    r"rabies|smallpox|anthrax|ebola|herpes|syphil|gonorr|chlamyd|"
    r"cocain|heroin|morphin|fentanyl|amphetam|methadon|ketamin|opium|"
    r"cannabis|marijuan|tobacco|nicotin|alcohol|whiskey|whisky|vodka|"
    r"tequila|bourbon|champagn|cocktai|hangover)"
)


def brevity_points_r4(w: str, cmu: dict[str, list[str]]) -> float:
    """Strong brevity reward (-11 .. +34 pts): short 3-6 char 1-2 syl words dominate Land;
    long 9-12 char 3-4 syl words drop sharply toward Ocean."""
    n = len(w)
    if n <= 4:
        len_pts = 22.0
    elif n == 5:
        len_pts = 20.0
    elif n == 6:
        len_pts = 16.0
    elif n == 7:
        len_pts = 10.0
    elif n == 8:
        len_pts = 4.0
    elif n == 9:
        len_pts = -2.0
    else:
        len_pts = -7.0

    syl = syllable_count(w, cmu)
    if syl <= 1:
        syl_pts = 12.0
    elif syl == 2:
        syl_pts = 8.0
    elif syl == 3:
        syl_pts = 1.0
    else:
        syl_pts = -4.0

    return len_pts + syl_pts


def build_adjs_r4(brys: dict, cmu: dict, target: int = 750) -> list[str]:
    pool: set[str] = set()
    for w in CORE_PRIME_ADJS + SECONDARY_ADJS:
        if is_valid_adj(w) and w not in BANNED_ADJS_R4 and not EXTRA_SAFETY_SUBSTR_R4.search(w):
            pool.add(w)
    for w, d in brys.items():
        if (
            d["pos"] == "Adjective"
            and d["pk"] >= 0.90
            and d["freq"] >= 10
            and is_valid_adj(w)
            and w not in BANNED_ADJS_R4
            and not EXTRA_SAFETY_SUBSTR_R4.search(w)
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
        bp = brevity_points_r4(w, cmu)
        pos_pts = 8.0 if d["pos"] == "Adjective" else -4.0
        gen_pts = 12.0 if w in HIGH_VERSATILITY_ADJS else 0.0
        if w.endswith(("ative", "itive", "atory", "ical", "istic", "esque", "arian")):
            gen_pts -= 8.0
        scored.append((fp + kp + bp + pos_pts + gen_pts, w))

    scored.sort(key=lambda x: (-x[0], x[1]))
    kept, _ = deduplicate_phonetic([w for _, w in scored], cmu)
    assert len(kept) >= target, f"Only {len(kept)} R4 adjs; need {target}"
    return kept[:target]


def build_verbs_r4(brys: dict, cmu: dict, adj_set: set[str], target: int = 600) -> list[str]:
    cands: set[str] = set()
    for w in list(TRANSITIVE_ED_VERBS) + list(HIGH_VERSATILITY_VERBS):
        if (
            w not in BANNED_VERBS_R4
            and w not in adj_set
            and is_valid_verb(w)
            and not EXTRA_SAFETY_SUBSTR_R4.search(w)
        ):
            cands.add(w)
    irreg_set = set(CLEAN_IRREGULAR_TRANSITIVE)
    for w in CLEAN_IRREGULAR_TRANSITIVE:
        if w not in adj_set and w not in BANNED_VERBS_R4 and is_valid_irreg_verb(w):
            cands.add(w)

    scored: list[tuple[float, str]] = []
    for w in cands:
        is_irreg = w in irreg_set
        eff_freq, pk, is_true_v = verb_brys_lookup(w, brys)
        if not is_irreg and pk < 0.88:
            continue
        fp = freq_points(eff_freq)
        kp = known_points(pk if pk > 0 else 0.99)
        bp = brevity_points_r4(w, cmu)
        pos_pts = 10.0 if (is_true_v or is_irreg) else -10.0
        gen_pts = 10.0 if (w in HIGH_VERSATILITY_VERBS or is_irreg) else 0.0
        if w.startswith("un") and len(w) >= 8:
            gen_pts -= 5.0
        scored.append((fp + kp + bp + pos_pts + gen_pts, w))

    scored.sort(key=lambda x: (-x[0], x[1]))
    kept, _ = deduplicate_phonetic([w for _, w in scored], cmu)
    assert len(kept) >= target, f"Only {len(kept)} R4 verbs; need {target}"
    return kept[:target]


def build_nouns_r4(
    brys: dict, cmu: dict, forbidden: set[str], n_land: int = 4700, n_total: int = 8500
) -> list[str]:
    """Pure Smooth Meritocracy:
      - Short, well-known animate creatures (dog, cat, parrot, fox, owl, otter...) -> highest boost (+16)
      - Short, well-known simple everyday objects (cup, hat, lamp, boat, cake...) -> strong boost (+12)
      - Smooth brevity + spoken frequency + recognition + gentle concreteness (no hard cliff!)
      - Formal/technical/architectural/abstract compounds (sextant, courtyard, promenade...) score low -> Ocean
      - Top 4,700 overall -> Land; next 3,800 -> Ocean!
    """
    animals = set(ANIMALS_FILE.read_text(encoding="utf-8").splitlines())
    obj_pri = set(OBJECT_PRIORITY)
    ocean_tech = set(OCEAN_TECH_PRIORITY)

    def score_noun(w: str, d: dict) -> float:
        fp = freq_points(d["freq"]) * 0.95       # 0..33 pts
        kp = known_points(d["pk"]) * 0.95        # 0..19 pts
        bp = brevity_points_r4(w, cmu)           # -11..+34 pts (massive brevity advantage!)
        conc_pts = max(0.0, (d["conc"] - 2.0) / 3.0) * 16.0  # 0..16 pts smooth concreteness
        pos_pts = 8.0 if d["pos"] == "Noun" else -8.0

        bonus = 0.0
        # Animate creatures (dog, cat, parrot, fox, owl, otter, panda...) score highest when short & well known!
        if w in animals:
            if len(w) <= 7 and d["pk"] >= 0.92 and d["freq"] >= 10:
                bonus += 16.0
            elif len(w) <= 8 and d["pk"] >= 0.88:
                bonus += 8.0

        # Simple everyday physical objects (cup, hat, lamp, boat, cake, kite...) score strongly!
        if w in obj_pri:
            if len(w) <= 7 and d["pk"] >= 0.92 and d["freq"] >= 10:
                bonus += 12.0
            elif len(w) <= 8 and d["pk"] >= 0.88:
                bonus += 6.0

        # Penalize formal / technical / architectural / abstract words so they naturally drop to Ocean
        if w in ocean_tech:
            bonus -= 14.0
        if w.endswith((
            "tion", "sion", "ment", "ness", "ity", "ance", "ence", "ism",
            "ship", "hood", "logy", "cracy", "ware", "yard", "house", "room",
            "work", "land", "scape", "graph", "meter", "scope", "phone", "front",
        )) and len(w) >= 8:
            bonus -= 16.0
        if d["conc"] < 3.2:
            bonus -= 10.0

        return fp + kp + bp + conc_pts + pos_pts + bonus

    pool: list[tuple[float, str]] = []
    for w, d in brys.items():
        if (
            w in forbidden
            or w in EXTRA_BAD_NOUNS_R4
            or is_role_noun(w)
            or EXTRA_SAFETY_SUBSTR_R4.search(w)
            or not is_valid_noun(w)
        ):
            continue
        if (w in animals or w in obj_pri) and d["pk"] >= 0.85:
            # Always include curated animals & objects even if Brysbaert tagged e.g. 'fox'/'robin' as Name!
            d_eff = {**d, "pos": "Noun"}
            pool.append((score_noun(w, d_eff), w))
        elif d["pos"] == "Noun" and d["pk"] >= 0.72:
            pool.append((score_noun(w, d), w))
        elif d["pos"] == "#N/A" and d["conc"] >= 3.85 and d["pk"] >= 0.88:
            pool.append((score_noun(w, d) - 10.0, w))

    # Pure merit sort: top 4,700 -> Land, next 3,800 -> Ocean!
    pool.sort(key=lambda x: (-x[0], x[1]))
    kept, _ = deduplicate_phonetic([w for _, w in pool], cmu)
    assert len(kept) >= n_total, f"Only {len(kept)} R4 nouns; need {n_total}"
    return kept[:n_total], dict((w, round(sc, 1)) for sc, w in pool)


def main() -> None:
    brys = load_brysbaert()
    cmu = load_cmudict(CMU)

    out_dir = EXP_ROOT / "R4_animate_short"
    out_dir.mkdir(parents=True, exist_ok=True)

    adjs = build_adjs_r4(brys, cmu, 750)
    adj_set = set(adjs)
    verbs = build_verbs_r4(brys, cmu, adj_set, 600)
    verb_set = set(verbs)
    nouns, scores = build_nouns_r4(brys, cmu, adj_set | verb_set, 4700, 8500)

    assert len(set(adjs)) == 750 and len(set(verbs)) == 600 and len(set(nouns)) == 8500
    assert not (adj_set & verb_set) and not (adj_set & set(nouns)) and not (verb_set & set(nouns))

    (out_dir / "adj.txt").write_text("\n".join(adjs) + "\n", encoding="utf-8")
    (out_dir / "verb.txt").write_text("\n".join(verbs) + "\n", encoding="utf-8")
    (out_dir / "noun.txt").write_text("\n".join(nouns) + "\n", encoding="utf-8")

    # Sanity-check exact user example words!
    noun_rank = {w: i for i, w in enumerate(nouns)}
    print("[R4_animate_short] OK! Example word ranks (0..4699 = Land, 4700..8499 = Ocean):")
    for ex in ["dog", "cat", "parrot", "otter", "fox", "owl", "cup", "hat", "boat", "courtyard", "sextant", "magistrate"]:
        r = noun_rank.get(ex)
        tier = "EXCLUDED" if r is None else ("LAND" if r < 4700 else "OCEAN")
        print(f"   {ex:12s} -> {tier:8s} (rank={r}, score={scores.get(ex)})")

    print(f"\n   Adj  top/bot : {adjs[:12]} ... {adjs[-10:]}")
    print(f"   Verb top/bot : {verbs[:12]} ... {verbs[-10:]}")
    print(f"   Land top/bot : {nouns[:12]} ... {nouns[4690:4700]}")
    print(f"   Ocean top/bot: {nouns[4700:4708]} ... {nouns[-8:]}")


if __name__ == "__main__":
    main()
