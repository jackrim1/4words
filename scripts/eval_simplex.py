"""Prototype & benchmark 0-KB Top-Score Simplex (Light Option A + Merit-Score Simplex)
against Current Live (Light Option A Box) on our exact 396 Habited control grids (<= 75 km).
Does NOT modify any production files.
"""
from __future__ import annotations

import bisect
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path("/Users/j/code/fourwords")
sys.path.insert(0, str(ROOT / "pipeline"))
from word_scoring import brevity_points, freq_points, known_points, load_brysbaert, verb_brys_lookup
from word_filters import load_cmudict

# Exact Light Option A block boundaries (already live in data/generated/*)
A_UNIV_END, A_MOOD_END, A_HAB_END = 552, 675, 700
V_GEN_END, V_HAB_END = 366, 520
N_ANIM_END, N_FOOD_END, N_HAB_END = 350, 690, 4250

TARGET_HABITED = 3_684_358_589_440  # exact Tier 1 <= 75 km cells


def feistel_permute(x: int, domain: int, bits: int, key: int) -> int:
    half_l = bits // 2
    half_r = bits - half_l
    mask_l = (1 << half_l) - 1
    mask_r = (1 << half_r) - 1

    def rf(r: int, rnd: int) -> int:
        z = (r ^ (key + rnd * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        z = z ^ (z >> 31)
        return z & mask_l

    cur = x
    while True:
        L = (cur >> half_r) & mask_l
        R = cur & mask_r
        for rnd in range(4):
            nL = R & mask_l
            nR = (L ^ rf(R, rnd)) & mask_r
            L, R = nL, nR
        cur = (L << half_r) | R
        if cur < domain:
            return cur


def make_box_size(n10: int, n11: int, v0: int, v1: int, a0: int, a1: int, n20: int, n21: int) -> tuple[int, int, int, int, int, int, bool]:
    a_cnt = a1 - a0
    v_cnt = v1 - v0
    n1_cnt = n11 - n10
    n2_cnt = n21 - n20
    ov0 = max(n10, n20)
    ov1 = min(n11, n21)
    has_ov = ov1 > ov0
    pre_cnt = (ov0 - n10) if has_ov else n1_cnt
    ov_cnt = (ov1 - ov0) if has_ov else 0
    post_cnt = (n11 - ov1) if has_ov else 0
    pre_pairs = pre_cnt * n2_cnt
    ov_pairs = ov_cnt * (n2_cnt - 1)
    post_pairs = post_cnt * n2_cnt
    nn_pairs = pre_pairs + ov_pairs + post_pairs
    size = a_cnt * v_cnt * nn_pairs
    return size, nn_pairs, pre_pairs, ov_pairs, ov0, ov1, has_ov


def unpack_box(b: dict, local_off: int) -> tuple[int, int, int, int]:
    nn_pairs = b["nn_pairs"]
    nn_idx = local_off % nn_pairs
    q = local_off // nn_pairs
    v_cnt = b["v1"] - b["v0"]
    v = b["v0"] + (q % v_cnt)
    a = b["a0"] + (q // v_cnt)
    n2_cnt = b["n21"] - b["n20"]

    if nn_idx < b["pre_pairs"]:
        n1 = b["n10"] + (nn_idx // n2_cnt)
        n2 = b["n20"] + (nn_idx % n2_cnt)
    elif nn_idx < b["pre_pairs"] + b["ov_pairs"]:
        r = nn_idx - b["pre_pairs"]
        n2m1 = n2_cnt - 1
        n1 = b["ov0"] + (r // n2m1)
        raw_n2 = b["n20"] + (r % n2m1)
        n2 = raw_n2 + 1 if raw_n2 >= n1 else raw_n2
    else:
        r = nn_idx - b["pre_pairs"] - b["ov_pairs"]
        n1 = b["ov1"] + (r // n2_cnt)
        n2 = b["n20"] + (r % n2_cnt)
    return a, n1, v, n2


def split_range(lo: int, hi: int, cuts: list[int], scores: list[float], tag: str) -> list[dict]:
    """Split [lo, hi) at relative cuts into contiguous scored bands (0 KB!)."""
    pts = [lo] + [lo + c for c in cuts] + [hi]
    out = []
    for i in range(len(pts) - 1):
        out.append({"lo": pts[i], "hi": pts[i + 1], "score": scores[i], "tag": tag, "band": i})
    return out


def main() -> None:
    adjs = (ROOT / "data/generated/adj.txt").read_text().splitlines()
    verbs = (ROOT / "data/generated/verb.txt").read_text().splitlines()
    nouns = (ROOT / "data/generated/noun.txt").read_text().splitlines()
    brys = load_brysbaert(ROOT / "data/raw/brysbaert_concreteness.tsv")
    cmu = load_cmudict(ROOT / "data/raw/cmudict.dict")

    # Compute true empirical average merit score of each band directly from our live wordlists!
    # Notice: within each semantic block, words are ALREADY sorted best-to-worst by merit score!
    def band_merit_noun(lo: int, hi: int, is_anim: bool = False) -> float:
        vals = []
        for w in nouns[lo:hi]:
            d = brys.get(w, {"freq": 10, "pk": 0.9, "conc": 3.5})
            sc = brevity_points(w, cmu) + freq_points(d["freq"]) * 0.8 + known_points(d["pk"]) * 0.6 + (d["conc"] - 2.0) * 5.0
            if is_anim:
                sc += 10.0  # bonus for vivid animate creatures!
            vals.append(sc)
        return sum(vals) / len(vals)

    def band_merit_verb(lo: int, hi: int) -> float:
        vals = []
        for w in verbs[lo:hi]:
            f, pk, _ = verb_brys_lookup(w, brys)
            sc = brevity_points(w, cmu) + freq_points(f) * 0.8 + known_points(pk if pk > 0 else 0.99) * 0.6
            vals.append(sc)
        return sum(vals) / len(vals)

    def band_merit_adj(lo: int, hi: int) -> float:
        vals = []
        for w in adjs[lo:hi]:
            d = brys.get(w, {"freq": 10, "pk": 0.95})
            sc = brevity_points(w, cmu) + freq_points(d["freq"]) * 0.8 + known_points(d["pk"]) * 0.6
            vals.append(sc)
        return sum(vals) / len(vals)

    # Partition each semantic block into fine, clean merit bands (0 KB — pure index boundaries!)
    # Notice we ALSO include the top ~1,200 clean words of T2 nouns [4250..5450] as a low-score band
    # so "dog ate warm apricot" can outrank "asterisk prolonged dense baritone"!
    n_bands = []
    for tag, lo, hi, cuts, is_anim in [
        ("Anim",  0,          N_ANIM_END, [70, 160, 260], True),
        ("Food",  N_ANIM_END, N_FOOD_END, [70, 160, 250], False),
        ("Other", N_FOOD_END, N_HAB_END,  [300, 750, 1400, 2200, 3000], False),
        ("T2N",   N_HAB_END,  8500,       [750, 1750, 3000], False),
    ]:
        pts = [lo] + [lo + c for c in cuts] + [hi]
        for i in range(len(pts) - 1):
            a, b = pts[i], pts[i + 1]
            n_bands.append({"lo": a, "hi": b, "tag": tag, "score": band_merit_noun(a, b, is_anim)})

    v_bands = []
    for tag, lo, hi, cuts in [
        ("VGen",  0,         V_GEN_END, [60, 140, 240]),
        ("VSent", V_GEN_END, V_HAB_END, [50, 105]),
        ("T2V",   V_HAB_END, 600,       [40]),
    ]:
        pts = [lo] + [lo + c for c in cuts] + [hi]
        for i in range(len(pts) - 1):
            a, b = pts[i], pts[i + 1]
            v_bands.append({"lo": a, "hi": b, "tag": tag, "score": band_merit_verb(a, b)})

    a_bands = []
    for tag, lo, hi, cuts in [
        ("AUniv",  0,          A_UNIV_END, [80, 180, 310, 440]),
        ("AMood",  A_UNIV_END, A_MOOD_END, [40, 85]),
        ("ATaste", A_MOOD_END, A_HAB_END,  []),
        ("T2A",    A_HAB_END,  750,        []),
    ]:
        pts = [lo] + [lo + c for c in cuts] + [hi]
        for i in range(len(pts) - 1):
            a, b = pts[i], pts[i + 1]
            a_bands.append({"lo": a, "hi": b, "tag": tag, "score": band_merit_adj(a, b)})

    # Build ALL Typed-Grammar-compatible 4D band boxes and score each by S = s(n1)+s(v)+s(a)+s(n2)!
    # Enforce Light Option A semantic compatibility strictly:
    # - Pair 1: Anim -> VGen/VSent/T2V? Keep VGen+VSent for Anim, VGen only for Food/Other/T2N!
    # - Pair 2: AUniv -> any N; AMood -> Anim only; ATaste -> Food only!
    def p1_ok(nb: dict, vb: dict) -> bool:
        if nb["tag"] == "Anim":
            return vb["tag"] in ("VGen", "VSent")
        return vb["tag"] == "VGen"

    def p2_ok(ab: dict, nb: dict) -> bool:
        if ab["tag"] == "AUniv":
            return True
        if ab["tag"] == "AMood":
            return nb["tag"] == "Anim"
        if ab["tag"] == "ATaste":
            return nb["tag"] == "Food"
        return False

    typed_boxes = []
    for n1b in n_bands:
        for vb in v_bands:
            if not p1_ok(n1b, vb):
                continue
            for ab in a_bands:
                for n2b in n_bands:
                    if not p2_ok(ab, n2b):
                        continue
                    size, nn_pairs, pre_pairs, ov_pairs, ov0, ov1, has_ov = make_box_size(
                        n1b["lo"], n1b["hi"], vb["lo"], vb["hi"],
                        ab["lo"], ab["hi"], n2b["lo"], n2b["hi"],
                    )
                    if size == 0:
                        continue
                    # Extra slight bonus when N1 is Animate (vivid mini-sentences!)
                    anim_subj_bonus = 6.0 if n1b["tag"] == "Anim" else 0.0
                    total_sc = n1b["score"] + vb["score"] + ab["score"] + n2b["score"] + anim_subj_bonus
                    typed_boxes.append({
                        "score": total_sc,
                        "size": size,
                        "n10": n1b["lo"], "n11": n1b["hi"], "n1tag": n1b["tag"],
                        "v0": vb["lo"], "v1": vb["hi"], "vtag": vb["tag"],
                        "a0": ab["lo"], "a1": ab["hi"], "atag": ab["tag"],
                        "n20": n2b["lo"], "n21": n2b["hi"], "n2tag": n2b["tag"],
                        "nn_pairs": nn_pairs, "pre_pairs": pre_pairs, "ov_pairs": ov_pairs,
                        "ov0": ov0, "ov1": ov1, "has_ov": has_ov,
                    })

    # Sort ALL Typed-Grammar boxes descending by total 4-word merit score!
    typed_boxes.sort(key=lambda b: -b["score"])

    # Greedily take the TOP-SCORING boxes until we clear TARGET_HABITED + ~90B surplus!
    hab_boxes = []
    cum = 0
    starts = []
    for b in typed_boxes:
        starts.append(cum)
        hab_boxes.append(b)
        cum += b["size"]
        if cum >= TARGET_HABITED + 90_000_000_000:
            break

    print("=== 0-KB TOP-SCORE SIMPLEX SUMMARY ===")
    print(f"Selected Top {len(hab_boxes)} highest-scoring 4D band-boxes out of {len(typed_boxes)} typed boxes")
    print(f"Habited Capacity: {cum:,} ({cum/1e12:.3f}T) vs Target {TARGET_HABITED:,} -> margin {(cum-TARGET_HABITED)/1e9:+.1f}B")
    print(f"Score range in Habited: max={hab_boxes[0]['score']:.1f} .. cutoff={hab_boxes[-1]['score']:.1f}")

    # Load LIVE Light Option A control grids via node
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

    simplex_phrases = []
    anim_subj_cnt = 0
    for s in hab:
        t = int(s["tierIdx"])
        perm = feistel_permute(t, cum, 42, 0x51A7F3C9B2E4810D)
        bi = bisect.bisect_right(starts, perm) - 1
        b = hab_boxes[bi]
        a, n1, v, n2 = unpack_box(b, perm - starts[bi])
        if n1 < N_ANIM_END:
            anim_subj_cnt += 1
        simplex_phrases.append(f"{nouns[n1]} {verbs[v]} {adjs[a]} {nouns[n2]}")

    anim_set = set(nouns[:N_ANIM_END])

    def metrics(ps: list[str], label: str) -> None:
        ws = [p.split() for p in ps]
        al = sum(len(w) for r in ws for w in r) / (4 * len(ws))
        le8 = sum(1 for r in ws if all(len(w) <= 8 for w in r)) / len(ws) * 100
        le7 = sum(1 for r in ws if all(len(w) <= 7 for w in r)) / len(ws) * 100
        le6 = sum(1 for r in ws if all(len(w) <= 6 for w in r)) / len(ws) * 100
        anim_p = sum(1 for r in ws if r[0] in anim_set) / len(ws) * 100
        pk95 = sum(1 for r in ws for w in r if w in brys and brys[w]["pk"] >= 0.95) / (4 * len(ws)) * 100
        freq50 = sum(1 for r in ws for w in r if w in brys and brys[w]["freq"] >= 50) / (4 * len(ws)) * 100
        long9 = sum(1 for r in ws if any(len(w) >= 9 for w in r)) / len(ws) * 100
        # Worst-case: phrases with >= 2 words of length >= 8
        heavy2 = sum(1 for r in ws if sum(1 for w in r if len(w) >= 8) >= 2) / len(ws) * 100
        print(
            f"  {label:24s} | avgLen={al:.2f} | all<=8={le8:4.1f}% | all<=7={le7:4.1f}% | all<=6={le6:4.1f}% | "
            f"2+long(>=8)={heavy2:4.1f}% | AnimSubj={anim_p:4.1f}% | pk>=95%={pk95:4.1f}% | freq>=50={freq50:4.1f}%"
        )

    print("\n=== QUALITY METRICS ON EXACT SAME 396 HABITED CONTROL GRIDS ===")
    metrics([h["live"] for h in hab], "LIVE (Light A Box)")
    metrics(simplex_phrases, "0-KB Top-Score Simplex")

    print("\n=== 30 SIDE-BY-SIDE EXAMPLES (SAME EXACT 4m HABITED GRIDS) ===")
    print(f"{'#':>2}  {'LIVE (Light Option A Box)':36s}  {'0-KB Top-Score Simplex (Habited)':36s}")
    print("-" * 78)
    for i in range(30):
        print(f"{i+1:2d}  {hab[i]['live']:36s}  {simplex_phrases[i]:36s}")


if __name__ == "__main__":
    main()
