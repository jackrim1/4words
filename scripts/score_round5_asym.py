"""Round 5 Experiment: Asymmetric N1 (2,500 ultra-concrete short animate/physical things)
x N2 (7,500 clean real English nouns) with 850 Adj x 600 Verb (8,050 total nouns).

Exact 4m x 4m capacities (zero overlap, 100% bijective):
  - Land  (Box L) : 850 x 600 x 2,500 x 7,499 =  9.561T (need  9.413T, +148B surplus)
  - Ocean (O1+O2) : 850 x 600 x (5,550 x 8,049 + 2,500 x 550) = 23.484T (need 22.519T, +965B surplus)

Every single Land Word #1 (N1) is strictly:
  - Concrete physical thing or animate creature (Conc.M >= 4.0)
  - Short (<= 8 chars)
  - Widely known (Percent_known >= 90%)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_nouns import OBJECT_PRIORITY, OCEAN_TECH_PRIORITY
from score_experiments import freq_points, known_points, load_brysbaert
from score_round3 import is_role_noun
from score_round4 import (
    BANNED_ADJS_R4,
    EXTRA_BAD_NOUNS_R4,
    EXTRA_SAFETY_SUBSTR_R4,
    brevity_points_r4,
    build_adjs_r4,
    build_verbs_r4,
)
from word_filters import deduplicate_phonetic, is_valid_noun, load_cmudict

CMU = ROOT / "data/raw/cmudict.dict"
ANIMALS_FILE = ROOT / "data/generated/animals.txt"
EXP_ROOT = ROOT / "data/eval/experiments"

# Clean up the ~10 stragglers noticed in R4 samples
EXTRA_SCRUB_NOUNS_R5 = EXTRA_BAD_NOUNS_R4 | {
    "spook", "cellmate", "gent", "nimrod", "overlord", "crackpot",
    "saleslady", "rheumatism", "screechy", "loony", "underworld",
    "apathy", "infamy", "freethinker", "sidekick", "affiliate",
    "relent", "charade", "turnoff", "relapse", "upscale", "brainwork",
    "noncombat", "dignity", "detachment", "obedience", "heredity",
    "propriety", "sponsorship", "encirclement", "deference", "noncommittal",
    "coherence", "redemption", "telethon", "heft", "locale", "markup",
    "completion", "farce", "sanity", "fatigue", "triumph", "reign", "update",
}


def build_nouns_r5_asym(
    brys: dict,
    cmu: dict,
    forbidden: set[str],
    n1_land: int = 2500,
    n_total: int = 8050,
) -> tuple[list[str], dict[str, float]]:
    animals = set(ANIMALS_FILE.read_text(encoding="utf-8").splitlines())
    obj_pri = set(OBJECT_PRIORITY)
    ocean_tech = set(OCEAN_TECH_PRIORITY)

    def score_noun(w: str, d: dict) -> float:
        fp = freq_points(d["freq"]) * 0.95
        kp = known_points(d["pk"]) * 0.95
        bp = brevity_points_r4(w, cmu)
        conc_pts = max(0.0, (d["conc"] - 2.0) / 3.0) * 18.0
        pos_pts = 8.0 if d["pos"] == "Noun" else -8.0

        bonus = 0.0
        if w in animals:
            if len(w) <= 7 and d["pk"] >= 0.92 and d["freq"] >= 10:
                bonus += 18.0
            elif len(w) <= 8 and d["pk"] >= 0.88:
                bonus += 10.0
        if w in obj_pri:
            if len(w) <= 7 and d["pk"] >= 0.92 and d["freq"] >= 10:
                bonus += 12.0
            elif len(w) <= 8 and d["pk"] >= 0.88:
                bonus += 6.0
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

    # Tier N1 [0..2499]: STRICTLY short (<=8ch), widely known (>=90%), ultra-concrete (Conc.M >= 4.0)
    # animate creatures & tangible physical things!
    n1_pool: list[tuple[float, str]] = []
    rest_pool: list[tuple[float, str]] = []

    for w, d in brys.items():
        if (
            w in forbidden
            or w in EXTRA_SCRUB_NOUNS_R5
            or is_role_noun(w)
            or EXTRA_SAFETY_SUBSTR_R4.search(w)
            or not is_valid_noun(w)
        ):
            continue

        is_curated = (w in animals or w in obj_pri) and d["pk"] >= 0.85
        if is_curated:
            d_eff = {**d, "pos": "Noun"}
        elif d["pos"] == "Noun" and d["pk"] >= 0.72:
            d_eff = d
        elif d["pos"] == "#N/A" and d["conc"] >= 3.85 and d["pk"] >= 0.88:
            d_eff = d
        else:
            continue

        sc = score_noun(w, d_eff) - (10.0 if (not is_curated and d["pos"] == "#N/A") else 0.0)

        if d_eff["conc"] >= 4.0 and d_eff["pk"] >= 0.90 and len(w) <= 8 and w not in ocean_tech:
            n1_pool.append((sc, w))
        else:
            rest_pool.append((sc, w))

    n1_pool.sort(key=lambda x: (-x[0], x[1]))
    rest_pool.sort(key=lambda x: (-x[0], x[1]))

    n1_kept, _ = deduplicate_phonetic([w for _, w in n1_pool], cmu)
    print(f"   Strict N1 pool (Conc.M>=4.0, pk>=90%, len<=8): {len(n1_kept)}")
    assert len(n1_kept) >= n1_land, f"Only {len(n1_kept)} strict N1 nouns; need {n1_land}"
    n1_final = n1_kept[:n1_land]

    # Combine overflow of strict N1 + rest_pool sorted by smooth merit for [2500..8049]
    n1_overflow = [(sc, w) for sc, w in n1_pool if w not in set(n1_final)]
    tail_merged = sorted(n1_overflow + rest_pool, key=lambda x: (-x[0], x[1]))
    full_kept, _ = deduplicate_phonetic(n1_final + [w for _, w in tail_merged], cmu)
    assert full_kept[:n1_land] == n1_final
    assert len(full_kept) >= n_total, f"Only {len(full_kept)} total nouns; need {n_total}"

    scores_map = {w: round(sc, 1) for sc, w in (n1_pool + rest_pool)}
    return full_kept[:n_total], scores_map


def main() -> None:
    brys = load_brysbaert()
    cmu = load_cmudict(CMU)

    # Also add loony/screechy to BANNED_ADJS_R4 cleanly
    BANNED_ADJS_R4.update({"loony", "screechy", "tabloid", "inert", "genetic", "nosey", "askew", "viable"})

    out_dir = EXP_ROOT / "R5_asym"
    out_dir.mkdir(parents=True, exist_ok=True)

    adjs = build_adjs_r4(brys, cmu, 850)
    adj_set = set(adjs)
    verbs = build_verbs_r4(brys, cmu, adj_set, 600)
    verb_set = set(verbs)
    nouns, scores = build_nouns_r5_asym(brys, cmu, adj_set | verb_set, 2500, 8050)

    assert len(set(adjs)) == 850 and len(set(verbs)) == 600 and len(set(nouns)) == 8050
    assert not (adj_set & verb_set) and not (adj_set & set(nouns)) and not (verb_set & set(nouns))

    (out_dir / "adj.txt").write_text("\n".join(adjs) + "\n", encoding="utf-8")
    (out_dir / "verb.txt").write_text("\n".join(verbs) + "\n", encoding="utf-8")
    (out_dir / "noun.txt").write_text("\n".join(nouns) + "\n", encoding="utf-8")
    (out_dir / "meta.json").write_text(
        json.dumps(
            {
                "name": "R5_asym",
                "n_adj": 850,
                "n_verb": 600,
                "n1_land": 2500,
                "n2_land": 7500,
                "n_total": 8050,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print("[R5_asym] OK — 850 Adj x 600 Verb x N1=2500 (strict concrete <=8ch) x N2=7500 (total 8050)")
    print(f"   N1 [0..2499] top/bot : {nouns[:12]} ... {nouns[2490:2500]}")
    print(f"   N2 [2500..7499] bot  : {nouns[7490:7500]}")
    print(f"   Ocean [7500..8049]   : {nouns[7500:7508]} ... {nouns[-8:]}")


if __name__ == "__main__":
    main()
