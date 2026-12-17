"""Build Precomputed 3-Bit Neural + Mental Imagery Pair-Score Tables (`data/generated/neural_tables.bin`, FWPK v1).

Scores all 6 shared compatibility matrices for the 4 strictly POS-disjoint Option B templates
using local offline GPT-2 (exact multi-token continuation log-prob + visual-caption imagery prompts
+ PMI + Brysbaert concreteness/consensus/speech brevity) on top of HARD semantic & speech guardrails:

  1. Q_nv    [4800 x 480]  Subject N1 -> Transitive Verb V
     - HARD 0 if N1 >= 480 (inanimate) and V >= 160 (V_AGENT) -> ZERO inanimate-doing-human-verb clashes!
     - HARD 0 if N1 == stem(V) (same-root echo)
  2. Q_vn    [480  x 4800] Transitive Verb V -> Object N2
     - HARD 0 if N2 == stem(V)
     - HARD 0 if V is strictly culinary/eating and N2 not in Food/Plant [480..840)
  3. Q_an    [650  x 4800] Adjective A -> Noun N (shared across T1, T3, T4!)
     - HARD 0 if A in Mood [240..300) and N not in Anim [0..300)
     - HARD 0 if A in Taste [620..650) and N not in Food/Plant [480..840)
  4. Q_adv_v [140  x 480]  Manner Adverb Adv -> Transitive Verb V (T2)
  5. Q_nvi   [4800 x 180]  Noun N -> Intransitive Verb Vi (T3)
     - HARD 0 if N == stem(Vi)
  6. Q_n1p   [4800 x 20] & Q_pn2 [20 x 4800] Spatial Preposition Prep (T4)

Exact Binary Format (`FWPK` v1, little-endian, 4-bit nibble-packed = 2 scores per byte):
  - Header (128 bytes):
      magic          4s   b"FWPK"
      version        u32  1
      n_t1a          u32  3800
      n_t1b          u32  4800
      n_total        u32  8500
      a_r1           u32  300
      a_hab          u32  650
      a_total        u32  750
      v_phys         u32  160
      v_hab          u32  480
      v_total        u32  560
      adv_cnt        u32  140
      vi_cnt         u32  180
      prep_cnt       u32  20
      t1a_thresh[4]  4x u8  (per-template Tier 1A score cutoffs for T1, T2, T3, T4)
      t1b_thresh[4]  4x u8  (per-template Tier 1B score cutoffs for T1, T2, T3, T4)
      tier_caps[3]   3x u64 (exact Tier 1, Tier 2, Tier 3 total phrase capacities)
      tmpl_t1_caps   4x u64 (exact Tier 1 capacity per template T1..T4)
      tmpl_t2_caps   4x u64 (exact Tier 2 capacity per template T1..T4)
      reserved       4 bytes (zero-padded to 152 bytes)
  - Payload (each matrix flattened row-major, 2 nibbles per byte: low nibble = even idx, high nibble = odd idx):
      Q_nv, Q_vn, Q_an, Q_adv_v, Q_nvi, Q_n1p, Q_pn2
"""
from __future__ import annotations

import gzip
import hashlib
import math
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))

from semantic_classes import (
    A_HAB_COUNT,
    A_R1_END,
    A_R1_MOOD_COUNT,
    A_R1_UNIV_COUNT,
    A_R2_TASTE_COUNT,
    A_R2_UNIV_COUNT,
    A_TOTAL_COUNT,
    ADV_COUNT,
    N_AGENT_END,
    N_ANIM_COUNT,
    N_FOOD_END,
    N_T1A_COUNT,
    N_T1B_COUNT,
    N_TOTAL_COUNT,
    PREP_COUNT,
    V_HAB_COUNT,
    V_PHYS_COUNT,
    V_TOTAL_COUNT,
    VI_COUNT,
)
from word_filters import is_spelling_tricky, load_cmudict
from word_scoring import load_brysbaert, syllable_count

GEN_DIR = ROOT / "data/generated"
CACHE_DIR = ROOT / "data/cache"
OUT_BIN = GEN_DIR / "neural_tables.bin"

VOWEL_START_PHONES = {
    "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY",
    "IH", "IY", "OW", "OY", "UH", "UW",
}

# Strictly culinary / eating verbs -> strictly Food/Plant N2 [N_AGENT_END..N_FOOD_END) ONLY!
STRICT_FOOD_OBJECT_VERBS = frozenset({
    "ate", "drank", "tasted", "munched", "nibbled", "sipped", "baked", "cooked",
    "fried", "grilled", "roasted", "stewed", "poached", "braised", "simmered",
    "boiled", "steamed", "peeled", "kneaded", "buttered", "salted", "spiced",
    "sweetened", "peppered", "sugared", "brewed", "grated", "whisked", "sifted",
    "marinated", "seasoned", "basted", "diced", "minced", "mashed", "pureed",
    "pickled", "toasted", "frosted", "glazed", "broiled", "sauteed", "charred",
})

# Strictly wearable verbs -> prefer clothing/accessories (softly enforced by GPT-2 + hard ban on buildings/animals)
STRICT_INANIM_OBJECT_ONLY_VERBS = frozenset({
    "wore", "built", "rebuilt", "carved", "folded", "unfolded", "wrapped",
    "unwrapped", "stitched", "sewed", "knitted", "braided", "mended", "patched",
    "polished", "sanded", "varnished", "waxed", "oiled", "ironed", "pressed",
    "mailed", "packed", "unpacked", "stowed", "zipped", "unzipped", "buttoned",
    "unbuttoned", "laced", "unlaced", "locked", "unlocked", "opened", "closed",
    "sealed", "unsealed", "framed", "sketched", "painted", "engraved", "etched",
    "melted", "thawed", "forged", "welded", "bolted", "clamped", "glued",
    "taped", "stapled", "pinned", "clipped", "cranked", "hoisted", "steered",
    "rowed", "paddled", "sailed", "drove", "strummed", "tuned", "poured",
    "spilled", "drained", "filtered", "bottled", "scooped", "stirred",
})


# Animate-only intransitive verbs -> Animate N [0..N_ANIM_COUNT) ONLY (prevents "teapot.laughed" / "lamp.yelled"!)
ANIMATE_ONLY_INTRANS_VERBS = frozenset({
    "danced", "called", "slept", "yelled", "woke", "awoke", "fled", "stared",
    "laughed", "hopped", "swam", "crawled", "yawned", "listened", "howled",
    "escaped", "skated", "basked", "roamed", "cheered", "dozed", "nodded",
    "crept", "shouted", "clapped", "giggled", "meowed", "hollered", "wandered",
    "napped", "rambled", "pounced", "oinked", "snuggled", "snoozed", "croaked",
    "scuttled", "plodded", "trudged", "gazed", "hiked", "saluted", "reclined",
    "squawked", "chirped", "waddled", "barked", "crowed", "peeked", "peeped",
    "peered", "sighed", "smiled", "yelped", "tiptoed", "slouched", "beckoned",
    "waded", "yapped", "crooned", "dawdled", "scampered", "scurried", "blushed",
    "flocked", "glanced", "grinned", "marched", "perched", "swarmed", "trekked",
    "whooped", "roosted", "hooted", "trotted", "skied", "huddled", "lunged",
    "vaulted", "flapped", "dived", "waited", "hurried", "rushed", "leapt",
    "sprang", "swooped", "sprinted", "frolicked", "romped", "galloped",
    "pranced", "bounded", "slithered", "purred", "quacked", "chattered",
    "warbled", "trilled", "kneeled", "knelt", "bowed", "crouched", "lounged",
    "sprawled", "clung", "shivered", "flushed",
})

# Strictly botanical/food-plant intransitive verbs -> Food/Plant N [N_AGENT_END..N_FOOD_END) ONLY!
PLANT_ONLY_INTRANS_VERBS = frozenset({
    "bloomed", "wilted", "ripened", "sprouted", "blossomed", "flourished",
    "thrived", "simmered", "crisped", "browned",
})


def indef_article(word: str, cmu: dict[str, list[str]]) -> str:
    prons = cmu.get(word)
    if prons:
        first_phone = prons[0].split()[0].rstrip("012")
        return "an" if first_phone in VOWEL_START_PHONES else "a"
    return "an" if word[0] in "aeiou" else "a"


def verb_stems(v: str) -> set[str]:
    out = {v}
    if v.endswith("ied"):
        out.add(v[:-3] + "y")
    elif v.endswith("ed"):
        b = v[:-2]
        out.add(b)
        out.add(b + "e")
        if len(b) >= 2 and b[-1] == b[-2]:
            out.add(b[:-1])
    return out


@torch.no_grad()
def score_pair_matrix_fast_exact_cont(
    model,
    tok,
    prompts: list[str],
    targets: list[str],
    cont_prefix: str,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    """Fast exact-continuation pair scoring [len(prompts), len(targets)]:
    Eliminates BPE first-token inflation by adding exact subword continuation log-probs!
    """
    first_ids = []
    cont_lp = np.zeros(len(targets), dtype=np.float32)
    multi_items = []
    pref_ids = tok.encode(cont_prefix, add_special_tokens=False)
    for i, w in enumerate(targets):
        ids = tok.encode(" " + w, add_special_tokens=False)
        first_ids.append(ids[0])
        if len(ids) > 1:
            multi_items.append((i, pref_ids + ids, len(pref_ids) + 1))

    if multi_items:
        by_len: dict[int, list[tuple[int, list[int], int]]] = {}
        for item in multi_items:
            by_len.setdefault(len(item[1]), []).append(item)
        for _, grp in by_len.items():
            for st in range(0, len(grp), batch_size):
                batch = grp[st : st + batch_size]
                inp = torch.tensor([x[1] for x in batch], dtype=torch.long, device=device)
                logits = model(inp).logits[:, :-1, :]
                logp = torch.log_softmax(logits, dim=-1)
                tgt = inp[:, 1:].unsqueeze(-1)
                tlp = logp.gather(-1, tgt).squeeze(-1).float().cpu().numpy()
                for row_i, (orig_idx, _, start_tok) in enumerate(batch):
                    cont_lp[orig_idx] = float(tlp[row_i, start_tok - 1 :].sum())

    tgt_tensor = torch.tensor(first_ids, dtype=torch.long, device=device)
    enc = [tok.encode(p, add_special_tokens=False) for p in prompts]
    by_len_p: dict[int, list[int]] = {}
    for idx, ids in enumerate(enc):
        by_len_p.setdefault(len(ids), []).append(idx)

    out = np.empty((len(prompts), len(targets)), dtype=np.float32)
    for _, idxs in sorted(by_len_p.items()):
        for st in range(0, len(idxs), batch_size):
            bi = idxs[st : st + batch_size]
            inp = torch.tensor([enc[i] for i in bi], dtype=torch.long, device=device)
            logits = model(inp).logits[:, -1, :]
            lp = torch.log_softmax(logits, dim=-1)
            sel = lp.index_select(1, tgt_tensor).float().cpu().numpy()
            out[bi] = sel + cont_lp[None, :]
    return out


def blend_fluency_pmi(mat: np.ndarray, pmi_weight: float = 0.28) -> np.ndarray:
    """Blend raw neural fluency (rewards common vivid pairings) + symmetric PMI (rewards specific match)."""
    col_pmi = mat - mat.mean(axis=0, keepdims=True)
    row_pmi = mat - mat.mean(axis=1, keepdims=True)
    return (1.0 - pmi_weight) * mat + pmi_weight * 0.5 * (col_pmi + row_pmi)


def quantize_masked_3bit(score_mat: np.ndarray, allowed_mask: np.ndarray, drop_frac: float = 0.08) -> np.ndarray:
    """Quantize allowed entries into {1..7} (with bottom `drop_frac` hard-pruned to 0) and forbidden -> 0."""
    q = np.zeros(score_mat.shape, dtype=np.uint8)
    valid_vals = score_mat[allowed_mask]
    if valid_vals.size == 0:
        return q
    # 7 non-zero buckets from drop_frac..1.0 (skewed slightly so 6-7 are elite vivid pairs!)
    edges = np.quantile(
        valid_vals,
        [
            drop_frac,
            drop_frac + (1.0 - drop_frac) * 0.16,
            drop_frac + (1.0 - drop_frac) * 0.34,
            drop_frac + (1.0 - drop_frac) * 0.52,
            drop_frac + (1.0 - drop_frac) * 0.68,
            drop_frac + (1.0 - drop_frac) * 0.82,
            drop_frac + (1.0 - drop_frac) * 0.92,
        ],
    )
    dig = np.digitize(score_mat, edges).astype(np.uint8)  # 0..7
    q[allowed_mask] = dig[allowed_mask]
    return q


def pack_nibbles(arr: np.ndarray) -> bytes:
    """Pack uint8 array with values in [0..7] into 4-bit nibbles (2 per byte, low nibble first)."""
    flat = np.ascontiguousarray(arr.ravel(), dtype=np.uint8)
    if flat.size % 2 == 1:
        flat = np.concatenate([flat, np.zeros(1, dtype=np.uint8)])
    packed = (flat[0::2] & 0x0F) | ((flat[1::2] & 0x0F) << 4)
    return packed.tobytes()


# ---------------------------------------------------------------------------
# Exact DP Tuple Counters (MUST match src/core/packer.js bit-for-bit!)
# ---------------------------------------------------------------------------
def count_t1(q_nv: np.ndarray, q_vn: np.ndarray, q_an: np.ndarray, n_lim: int, thresh: int) -> int:
    """Exact count of (n1, v, a, n2) in [0..n_lim) with n1 != n2, q1,q2,q3 > 0, q1+q2+q3 >= thresh."""
    V = q_nv.shape[1]
    sub_nv = q_nv[:n_lim, :]   # [n_lim, V]
    sub_vn = q_vn[:, :n_lim]   # [V, n_lim]
    sub_an = q_an[:, :n_lim]   # [A, n_lim]

    # S_v[v, s1] for s1 in 0..7
    S_v = np.zeros((V, 8), dtype=np.int64)
    for s in range(1, 8):
        S_v[:, s] = (sub_nv == s).sum(axis=0)

    # A_n2[n2, s3] for s3 in 0..7 -> suffix sums A_ge[n2, t3] = sum_{s3 >= t3} A_n2[n2, s3]
    A_n2 = np.zeros((n_lim, 8), dtype=np.int64)
    for s in range(1, 8):
        A_n2[:, s] = (sub_an == s).sum(axis=0)
    A_ge = np.zeros((n_lim, 9), dtype=np.int64)
    for t in range(7, 0, -1):
        A_ge[:, t] = A_ge[:, t + 1] + A_n2[:, t]
    A_ge[:, 0] = A_ge[:, 1]  # s3 must be >= 1!

    total = 0
    for v in range(V):
        s2_vec = sub_vn[v]  # [n_lim]
        nz = np.nonzero(s2_vec > 0)[0]
        if nz.size == 0:
            continue
        s2_nz = s2_vec[nz].astype(np.int32)
        s1_self = sub_nv[nz, v]  # score of n1==n2 for skip correction
        v_sum = 0
        for s1 in range(1, 8):
            cnt_n1 = S_v[v, s1]
            if cnt_n1 == 0:
                continue
            # Need s3 >= max(1, thresh - s1 - s2)
            req_s3 = np.clip(thresh - s1 - s2_nz, 1, 8)
            a_ok = A_ge[nz, req_s3]
            eff_n1 = cnt_n1 - (s1_self == s1).astype(np.int64)
            v_sum += int(np.sum(eff_n1 * a_ok))
        total += v_sum
    return total


def count_t2(q_nv: np.ndarray, q_vn: np.ndarray, q_adv_v: np.ndarray, n_lim: int, thresh: int) -> int:
    """Exact count of (n1, adv, v, n2) in [0..n_lim) with n1 != n2, q1,q2,q3 > 0, q1+q2+q3 >= thresh."""
    V = q_nv.shape[1]
    sub_nv = q_nv[:n_lim, :]
    sub_vn = q_vn[:, :n_lim]

    S_v = np.zeros((V, 8), dtype=np.int64)
    for s in range(1, 8):
        S_v[:, s] = (sub_nv == s).sum(axis=0)

    Adv_v = np.zeros((V, 8), dtype=np.int64)
    for s in range(1, 8):
        Adv_v[:, s] = (q_adv_v == s).sum(axis=0)
    Adv_ge = np.zeros((V, 9), dtype=np.int64)
    for t in range(7, 0, -1):
        Adv_ge[:, t] = Adv_ge[:, t + 1] + Adv_v[:, t]
    Adv_ge[:, 0] = Adv_ge[:, 1]

    total = 0
    for v in range(V):
        s2_vec = sub_vn[v]
        nz = np.nonzero(s2_vec > 0)[0]
        if nz.size == 0:
            continue
        s2_nz = s2_vec[nz].astype(np.int32)
        s1_self = sub_nv[nz, v]
        v_sum = 0
        for s1 in range(1, 8):
            cnt_n1 = S_v[v, s1]
            if cnt_n1 == 0:
                continue
            req_s3 = np.clip(thresh - s1 - s2_nz, 1, 8)
            adv_ok = Adv_ge[v, req_s3]
            eff_n1 = cnt_n1 - (s1_self == s1).astype(np.int64)
            v_sum += int(np.sum(eff_n1 * adv_ok))
        total += v_sum
    return total


def count_t3(q_an: np.ndarray, q_nvi: np.ndarray, n_lim: int, thresh: int) -> int:
    """Exact count of (a1 in [0..A_R1_END), a2 in [A_R1_END..A_HAB), n in [0..n_lim), vi) with q1,q2,q3>0 & sum>=thresh."""
    q1 = q_an[:A_R1_END, :n_lim]
    q2 = q_an[A_R1_END:A_HAB_COUNT, :n_lim]
    q3 = q_nvi[:n_lim, :]

    C1 = np.zeros((n_lim, 8), dtype=np.int64)
    C2 = np.zeros((n_lim, 8), dtype=np.int64)
    C3 = np.zeros((n_lim, 8), dtype=np.int64)
    for s in range(1, 8):
        C1[:, s] = (q1 == s).sum(axis=0)
        C2[:, s] = (q2 == s).sum(axis=0)
        C3[:, s] = (q3 == s).sum(axis=1)

    C3_ge = np.zeros((n_lim, 9), dtype=np.int64)
    for t in range(7, 0, -1):
        C3_ge[:, t] = C3_ge[:, t + 1] + C3[:, t]
    C3_ge[:, 0] = C3_ge[:, 1]

    total = 0
    for s1 in range(1, 8):
        for s2 in range(1, 8):
            req_s3 = max(1, min(8, thresh - s1 - s2))
            total += int(np.sum(C1[:, s1] * C2[:, s2] * C3_ge[:, req_s3]))
    return total


def count_t4(q_an: np.ndarray, q_n1p: np.ndarray, q_pn2: np.ndarray, n_lim: int, thresh: int) -> int:
    """Exact count of (a, n1, p, n2) in [0..n_lim) with n1 != n2, q(a,n1),q(n1,p),q(p,n2)>0 & sum>=thresh."""
    P = q_n1p.shape[1]
    sub_an = q_an[:, :n_lim]     # [A, n_lim]
    sub_n1p = q_n1p[:n_lim, :]   # [n_lim, P]
    sub_pn2 = q_pn2[:, :n_lim]   # [P, n_lim]

    A_n1 = np.zeros((n_lim, 8), dtype=np.int64)
    for s in range(1, 8):
        A_n1[:, s] = (sub_an == s).sum(axis=0)
    A_ge = np.zeros((n_lim, 9), dtype=np.int64)
    for t in range(7, 0, -1):
        A_ge[:, t] = A_ge[:, t + 1] + A_n1[:, t]
    A_ge[:, 0] = A_ge[:, 1]

    N2_p = np.zeros((P, 8), dtype=np.int64)
    for s in range(1, 8):
        N2_p[:, s] = (sub_pn2 == s).sum(axis=1)

    total = 0
    for p in range(P):
        s2_vec = sub_n1p[:, p]
        nz = np.nonzero(s2_vec > 0)[0]
        if nz.size == 0:
            continue
        s2_nz = s2_vec[nz].astype(np.int32)
        s3_self = sub_pn2[p, nz]
        p_sum = 0
        for s3 in range(1, 8):
            cnt_n2 = N2_p[p, s3]
            if cnt_n2 == 0:
                continue
            req_s1 = np.clip(thresh - s2_nz - s3, 1, 8)
            a_ok = A_ge[nz, req_s1]
            eff_n2 = cnt_n2 - (s3_self == s3).astype(np.int64)
            p_sum += int(np.sum(a_ok * eff_n2))
        total += p_sum
    return total


def main() -> None:
    t0 = time.time()
    preps = (GEN_DIR / "prep.txt").read_text(encoding="utf-8").splitlines()
    advs = (GEN_DIR / "adv.txt").read_text(encoding="utf-8").splitlines()
    adjs = (GEN_DIR / "adj.txt").read_text(encoding="utf-8").splitlines()
    verbs = (GEN_DIR / "verb.txt").read_text(encoding="utf-8").splitlines()
    verbs_intr = (GEN_DIR / "verb_intr.txt").read_text(encoding="utf-8").splitlines()
    nouns = (GEN_DIR / "noun.txt").read_text(encoding="utf-8").splitlines()

    brys = load_brysbaert(ROOT / "data/raw/brysbaert_concreteness.tsv")
    cmu = load_cmudict(ROOT / "data/raw/cmudict.dict")

    n_hab = nouns[:N_T1B_COUNT]   # 4,800
    a_hab = adjs[:A_HAB_COUNT]    # 650
    v_hab = verbs[:V_HAB_COUNT]   # 480

    art_a = {w: indef_article(w, cmu) for w in a_hab}
    art_n = {w: indef_article(w, cmu) for w in n_hab}

    # Mental-imagery + speech-clarity per-word bonus (gently boosts ultra-vivid, 1-2 syllable words!)
    def word_img_bonus(w: str) -> float:
        d = brys.get(w)
        pts = 0.0
        if d:
            pts += (d["conc"] - 4.0) * 0.55
            pts += (0.85 - d.get("conc_sd", 0.85)) * 0.45
        syl = syllable_count(w, cmu)
        pts += 0.30 if syl <= 2 else (-0.25 if syl == 3 else -0.75)
        if len(w) <= 6:
            pts += 0.35
        elif len(w) >= 9:
            pts -= 0.90
        if is_spelling_tricky(w):
            pts -= 1.00
        if w not in cmu:
            pts -= 0.80
        return pts

    n_bonus = np.array([word_img_bonus(w) for w in n_hab], dtype=np.float32)
    a_bonus = np.array([word_img_bonus(w) for w in a_hab], dtype=np.float32)
    v_bonus = np.array([word_img_bonus(w) for w in v_hab], dtype=np.float32)
    vi_bonus = np.array([word_img_bonus(w) for w in verbs_intr], dtype=np.float32)
    adv_bonus = np.array([word_img_bonus(w) for w in advs], dtype=np.float32)

    # ------------------------------------------------------------------
    # 1. Score ALL 6 shared neural pair matrices (with SHA-256 keyed cache in data/cache/)
    # ------------------------------------------------------------------
    h = hashlib.sha256()
    for fname in ("prep.txt", "adv.txt", "adj.txt", "verb.txt", "verb_intr.txt", "noun.txt"):
        h.update((GEN_DIR / fname).read_bytes())
    h.update(f":{N_T1A_COUNT}:{N_T1B_COUNT}:{A_HAB_COUNT}:{V_HAB_COUNT}:{ADV_COUNT}:{VI_COUNT}:{PREP_COUNT}".encode())
    sig = h.hexdigest()[:16]
    cache_path = CACHE_DIR / f"neural_pair_scores_{sig}.npz"

    if cache_path.exists():
        print(f"Loading cached raw GPT-2 pair matrices from {cache_path.name}...")
        npz = np.load(cache_path)
        lp_nv_plain = npz["lp_nv_plain"]
        lp_vn = npz["lp_vn"]
        lp_an = npz["lp_an"]
        lp_adv_v = npz["lp_adv_v"]
        lp_nvi = npz["lp_nvi"]
        lp_n1p = npz["lp_n1p"]
        lp_pn2 = npz["lp_pn2"]
    else:
        device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
        if device.type == "cpu":
            torch.set_num_threads(min(8, os.cpu_count() or 4))
        print(f"Loading local offline gpt2 on {device} (threads={torch.get_num_threads()})...")
        tok = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained("gpt2", local_files_only=True).to(device)
        model.eval()

        print(f"1/6 Scoring Q_nv [{N_T1B_COUNT} x {V_HAB_COUNT}] (Subject N1 -> Verb V)...")
        t1 = time.time()
        lp_nv_plain = score_pair_matrix_fast_exact_cont(model, tok, [f"The {n}" for n in n_hab], v_hab, "The dog", device)
        print(f"    raw lp_nv done in {time.time() - t1:.1f}s")

        print(f"2/6 Scoring Q_vn [{V_HAB_COUNT} x {N_T1B_COUNT}] (Verb V -> Direct Object N2)...")
        t2 = time.time()
        lp_vn_anim = score_pair_matrix_fast_exact_cont(model, tok, [f"The fox {v} a" for v in v_hab], n_hab, "a small", device)
        lp_vn_phys = score_pair_matrix_fast_exact_cont(model, tok, [f"The storm {v} a" for v in v_hab[:V_PHYS_COUNT]], n_hab, "a small", device)
        lp_vn = lp_vn_anim.copy()
        lp_vn[:V_PHYS_COUNT] = 0.55 * lp_vn_anim[:V_PHYS_COUNT] + 0.45 * lp_vn_phys
        print(f"    raw lp_vn done in {time.time() - t2:.1f}s")

        print(f"3/6 Scoring Q_an [{A_HAB_COUNT} x {N_T1B_COUNT}] (Adjective A -> Noun N, shared by T1/T3/T4)...")
        t3 = time.time()
        lp_an_plain = score_pair_matrix_fast_exact_cont(model, tok, [f"{art_a[a]} {a}" for a in a_hab], n_hab, "a small", device)
        lp_an_paint = score_pair_matrix_fast_exact_cont(model, tok, [f"A painting of {art_a[a]} {a}" for a in a_hab], n_hab, "a small", device)
        lp_an = 0.55 * lp_an_plain + 0.45 * lp_an_paint
        print(f"    raw lp_an done in {time.time() - t3:.1f}s")

        print(f"4/6 Scoring Q_adv_v [{ADV_COUNT} x {V_HAB_COUNT}] (Manner Adverb Adv -> Verb V)...")
        t4 = time.time()
        lp_adv_v = score_pair_matrix_fast_exact_cont(model, tok, [f"The fox {adv}" for adv in advs], v_hab, "The fox", device)
        print(f"    raw lp_adv_v done in {time.time() - t4:.1f}s")

        print(f"5/6 Scoring Q_nvi [{N_T1B_COUNT} x {VI_COUNT}] (Noun N -> Intransitive Verb Vi)...")
        t5 = time.time()
        lp_nvi = score_pair_matrix_fast_exact_cont(model, tok, [f"The {n}" for n in n_hab], verbs_intr, "The dog", device)
        print(f"    raw lp_nvi done in {time.time() - t5:.1f}s")

        print(f"6/6 Scoring Q_n1p [{N_T1B_COUNT} x {PREP_COUNT}] & Q_pn2 [{PREP_COUNT} x {N_T1B_COUNT}] (Spatial Preps, T4)...")
        t6 = time.time()
        lp_n1p = score_pair_matrix_fast_exact_cont(model, tok, [f"A small {n}" for n in n_hab], preps, "A small box", device)
        lp_pn2 = score_pair_matrix_fast_exact_cont(model, tok, [f"A painting of a lantern {p} a" for p in preps], n_hab, "a small", device)
        print(f"    raw lp_n1p & lp_pn2 done in {time.time() - t6:.1f}s")

        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache_path,
            lp_nv_plain=lp_nv_plain,
            lp_vn=lp_vn,
            lp_an=lp_an,
            lp_adv_v=lp_adv_v,
            lp_nvi=lp_nvi,
            lp_n1p=lp_n1p,
            lp_pn2=lp_pn2,
        )
        print(f"Saved raw GPT-2 cache to {cache_path.name}")

    # Apply fluency + PMI + mental-imagery/speech bonus + HARD guardrails + 3-bit quantization
    s_nv = blend_fluency_pmi(lp_nv_plain, 0.26) + 0.35 * n_bonus[:, None] + 0.35 * v_bonus[None, :]
    allow_nv = np.ones((N_T1B_COUNT, V_HAB_COUNT), dtype=bool)
    allow_nv[N_AGENT_END:, V_PHYS_COUNT:] = False
    for vi, vw in enumerate(v_hab):
        st = verb_stems(vw)
        for ni, nw in enumerate(n_hab):
            if nw in st:
                allow_nv[ni, vi] = False
    Q_nv = quantize_masked_3bit(s_nv, allow_nv, drop_frac=0.025)

    s_vn = blend_fluency_pmi(lp_vn, 0.28) + 0.35 * v_bonus[:, None] + 0.35 * n_bonus[None, :]
    allow_vn = np.ones((V_HAB_COUNT, N_T1B_COUNT), dtype=bool)
    for vi, vw in enumerate(v_hab):
        st = verb_stems(vw)
        if vw in STRICT_FOOD_OBJECT_VERBS:
            allow_vn[vi, :N_AGENT_END] = False
            allow_vn[vi, N_FOOD_END:] = False
        elif vw in STRICT_INANIM_OBJECT_ONLY_VERBS:
            allow_vn[vi, :N_ANIM_COUNT] = False
        for ni, nw in enumerate(n_hab):
            if nw in st:
                allow_vn[vi, ni] = False
    Q_vn = quantize_masked_3bit(s_vn, allow_vn, drop_frac=0.025)

    s_an = blend_fluency_pmi(lp_an, 0.28) + 0.35 * a_bonus[:, None] + 0.35 * n_bonus[None, :]
    allow_an = np.ones((A_HAB_COUNT, N_T1B_COUNT), dtype=bool)
    allow_an[A_R1_UNIV_COUNT:A_R1_END, N_ANIM_COUNT:] = False
    taste_start = A_HAB_COUNT - A_R2_TASTE_COUNT
    allow_an[taste_start:A_HAB_COUNT, :N_AGENT_END] = False
    allow_an[taste_start:A_HAB_COUNT, N_FOOD_END:] = False
    Q_an = quantize_masked_3bit(s_an, allow_an, drop_frac=0.025)

    s_adv_v = blend_fluency_pmi(lp_adv_v, 0.28) + 0.30 * adv_bonus[:, None] + 0.30 * v_bonus[None, :]
    Q_adv_v = quantize_masked_3bit(s_adv_v, np.ones((ADV_COUNT, V_HAB_COUNT), dtype=bool), drop_frac=0.03)

    s_nvi = blend_fluency_pmi(lp_nvi, 0.30) + 0.35 * n_bonus[:, None] + 0.35 * vi_bonus[None, :]
    allow_nvi = np.ones((N_T1B_COUNT, VI_COUNT), dtype=bool)
    for vii, viw in enumerate(verbs_intr):
        if viw in ANIMATE_ONLY_INTRANS_VERBS:
            allow_nvi[N_ANIM_COUNT:, vii] = False
        elif viw in PLANT_ONLY_INTRANS_VERBS:
            allow_nvi[:N_AGENT_END, vii] = False
            allow_nvi[N_FOOD_END:, vii] = False
        st = verb_stems(viw)
        for ni, nw in enumerate(n_hab):
            if nw in st:
                allow_nvi[ni, vii] = False
    Q_nvi = quantize_masked_3bit(s_nvi, allow_nvi, drop_frac=0.03)

    s_n1p = blend_fluency_pmi(lp_n1p, 0.28) + 0.35 * n_bonus[:, None]
    s_pn2 = blend_fluency_pmi(lp_pn2, 0.28) + 0.35 * n_bonus[None, :]
    Q_n1p = quantize_masked_3bit(s_n1p, np.ones_like(s_n1p, dtype=bool), drop_frac=0.025)
    Q_pn2 = quantize_masked_3bit(s_pn2, np.ones_like(s_pn2, dtype=bool), drop_frac=0.025)
    print(
        f"Quantized 3-bit tables: Q_nv={(Q_nv>0).sum():,}, Q_vn={(Q_vn>0).sum():,}, "
        f"Q_an={(Q_an>0).sum():,}, Q_adv_v={(Q_adv_v>0).sum():,}, Q_nvi={(Q_nvi>0).sum():,}"
    )

    # ------------------------------------------------------------------
    # Calibrate EXACT Tier 1A (Populated <=30km + Urban: 1,134,093,664,256 cells -> target ~1.22T..1.35T)
    # and EXACT Tier 1B (Rural Habited 30..75km: 2,553,118,100,480 cells -> target ~2.65T..3.20T)
    # ------------------------------------------------------------------
    print("\nCalibrating exact 3-bit DP thresholds for Tier 1A (Populated) and Tier 1B (Rural Habited)...")
    TARGET_T1A_CELLS = 1_134_093_664_256
    TARGET_T1B_CELLS = 2_553_118_100_480
    MIN_T1A_CAP = 1_210_000_000_000  # >= +75B Genesis surplus!

    # Sweep integer thresholds for each template inside N < N_T1A_COUNT (3,800)
    t1_t1a_map = {t: count_t1(Q_nv, Q_vn, Q_an, N_T1A_COUNT, t) for t in range(3, 18)}
    t2_t1a_map = {t: count_t2(Q_nv, Q_vn, Q_adv_v, N_T1A_COUNT, t) for t in range(3, 18)}
    t3_t1a_map = {t: count_t3(Q_an, Q_nvi, N_T1A_COUNT, t) for t in range(3, 18)}
    t4_t1a_map = {t: count_t4(Q_an, Q_n1p, Q_pn2, N_T1A_COUNT, t) for t in range(3, 18)}

    print("  Tier 1A (N<3800) capacity curve by cutoff T:")
    for t in range(6, 16):
        tot = t1_t1a_map[t] + t2_t1a_map[t] + t3_t1a_map[t] + t4_t1a_map[t]
        print(f"    T={t:2d}: total={tot/1e12:5.3f}T (T1={t1_t1a_map[t]/1e12:.3f}T, T2={t2_t1a_map[t]/1e12:.3f}T, T3={t3_t1a_map[t]/1e12:.3f}T, T4={t4_t1a_map[t]/1e12:.3f}T)")

    # Choose T3 (Royal Intransitive) & T4 (Spatial Prep) slightly generously (they have the HIGHEST mental imagery!)
    # and tighten T1/T2 to hit clean ~1.22T..1.35T total Tier 1A capacity!
    best_cfg = None
    for th1 in range(15, 5, -1):
        for th2 in range(th1, max(5, th1 - 3), -1):
            for th3 in range(max(6, th1 - 3), max(5, th1 - 5), -1):
                for th4 in range(max(6, th1 - 3), max(5, th1 - 5), -1):
                    c1, c2, c3, c4 = t1_t1a_map[th1], t2_t1a_map[th2], t3_t1a_map[th3], t4_t1a_map[th4]
                    tot = c1 + c2 + c3 + c4
                    if tot >= MIN_T1A_CAP and tot <= 1_450_000_000_000:
                        # Prefer highest th1 (tightest SVO selectivity) and closest tot above MIN_T1A_CAP
                        key = (th1, th2, -(tot - MIN_T1A_CAP))
                        if best_cfg is None or key > best_cfg[0]:
                            best_cfg = (key, (th1, th2, th3, th4), (c1, c2, c3, c4))
    assert best_cfg is not None, "Could not find Tier 1A threshold clearing MIN_T1A_CAP!"
    _, (th1a_1, th1a_2, th1a_3, th1a_4), (c1a_1, c1a_2, c1a_3, c1a_4) = best_cfg
    cap_t1 = c1a_1 + c1a_2 + c1a_3 + c1a_4

    # Tier 1B (Rural Habited <=75km): ALL remaining non-zero valid tuples inside N < N_T1B_COUNT (4,800)
    # with threshold = 3 (every pair > 0, still 100% hard-guardrailed & zero inanimate-agentive clashes!)
    th1b_1, th1b_2, th1b_3, th1b_4 = 3, 3, 3, 3
    tot_hab_1 = count_t1(Q_nv, Q_vn, Q_an, N_T1B_COUNT, th1b_1)
    tot_hab_2 = count_t2(Q_nv, Q_vn, Q_adv_v, N_T1B_COUNT, th1b_2)
    tot_hab_3 = count_t3(Q_an, Q_nvi, N_T1B_COUNT, th1b_3)
    tot_hab_4 = count_t4(Q_an, Q_n1p, Q_pn2, N_T1B_COUNT, th1b_4)

    c1b_1 = tot_hab_1 - c1a_1
    c1b_2 = tot_hab_2 - c1a_2
    c1b_3 = tot_hab_3 - c1a_3
    c1b_4 = tot_hab_4 - c1a_4
    cap_t2 = c1b_1 + c1b_2 + c1b_3 + c1b_4
    assert cap_t2 >= TARGET_T1B_CELLS + 50_000_000_000, f"Tier 1B cap too low: {cap_t2:,} vs {TARGET_T1B_CELLS:,}"

    # Exact Universe Sizes across all 4 POS-disjoint templates (zero repetition N1 != N2 where 2 nouns):
    #   T1: A_TOTAL * V_TOTAL * N_TOTAL * (N_TOTAL - 1)
    #   T2: ADV_COUNT * V_TOTAL * N_TOTAL * (N_TOTAL - 1)
    #   T3: A_R1_END * (A_TOTAL - A_R1_END) * N_TOTAL * VI_COUNT
    #   T4: A_TOTAL * PREP_COUNT * N_TOTAL * (N_TOTAL - 1)
    nn_all = N_TOTAL_COUNT * (N_TOTAL_COUNT - 1)
    univ_1 = A_TOTAL_COUNT * V_TOTAL_COUNT * nn_all
    univ_2 = ADV_COUNT * V_TOTAL_COUNT * nn_all
    univ_3 = A_R1_END * (A_TOTAL_COUNT - A_R1_END) * N_TOTAL_COUNT * VI_COUNT
    univ_4 = A_TOTAL_COUNT * PREP_COUNT * nn_all
    total_univ = univ_1 + univ_2 + univ_3 + univ_4
    cap_t3 = total_univ - cap_t1 - cap_t2
    assert cap_t3 >= 28_245_450_249_706 + 500_000_000_000

    print("\n=== CALIBRATED 3-TIER 4-TEMPLATE EXACT CAPACITIES ===")
    print(f"  Tier 1 (Populated <=30km+Urb) : {cap_t1:>18,} ({cap_t1/1e12:.4f}T vs {TARGET_T1A_CELLS/1e12:.4f}T cells, +{(cap_t1-TARGET_T1A_CELLS)/1e9:.1f}B surplus)")
    print(f"    Thresholds=(T1>={th1a_1}, T2>={th1a_2}, T3>={th1a_3}, T4>={th1a_4})")
    print(f"    Shares: T1={c1a_1/cap_t1*100:.1f}%, T2={c1a_2/cap_t1*100:.1f}%, T3={c1a_3/cap_t1*100:.1f}%, T4={c1a_4/cap_t1*100:.1f}%")
    print(f"  Tier 2 (Rural Habited <=75km) : {cap_t2:>18,} ({cap_t2/1e12:.4f}T vs {TARGET_T1B_CELLS/1e12:.4f}T cells, +{(cap_t2-TARGET_T1B_CELLS)/1e9:.1f}B surplus)")
    print(f"    Shares: T1={c1b_1/cap_t2*100:.1f}%, T2={c1b_2/cap_t2*100:.1f}%, T3={c1b_3/cap_t2*100:.1f}%, T4={c1b_4/cap_t2*100:.1f}%")
    print(f"  Tier 3 (Wilderness & Oceans)  : {cap_t3:>18,} ({cap_t3/1e12:.4f}T, complement of {total_univ/1e12:.4f}T universe)")

    # Write FWPK v1 binary file (152-byte header + 7 nibble-packed 3-bit matrices)
    header = struct.pack(
        "<4s13I8B3Q4Q4QI",
        b"FWPK",
        1,
        N_T1A_COUNT,
        N_T1B_COUNT,
        N_TOTAL_COUNT,
        A_R1_END,
        A_HAB_COUNT,
        A_TOTAL_COUNT,
        V_PHYS_COUNT,
        V_HAB_COUNT,
        V_TOTAL_COUNT,
        ADV_COUNT,
        VI_COUNT,
        PREP_COUNT,
        th1a_1, th1a_2, th1a_3, th1a_4,
        th1b_1, th1b_2, th1b_3, th1b_4,
        cap_t1, cap_t2, cap_t3,
        c1a_1, c1a_2, c1a_3, c1a_4,
        c1b_1, c1b_2, c1b_3, c1b_4,
        0,
    )
    assert len(header) == 156, f"Unexpected header len: {len(header)}"

    payload = b"".join([
        pack_nibbles(Q_nv),
        pack_nibbles(Q_vn),
        pack_nibbles(Q_an),
        pack_nibbles(Q_adv_v),
        pack_nibbles(Q_nvi),
        pack_nibbles(Q_n1p),
        pack_nibbles(Q_pn2),
    ])
    raw_bytes = header + payload
    OUT_BIN.write_bytes(raw_bytes)
    gz_bytes = gzip.compress(raw_bytes, compresslevel=9)
    print(
        f"\nWrote {OUT_BIN.name}: {len(raw_bytes)/1024/1024:.2f} MB raw "
        f"({len(gz_bytes)/1024/1024:.2f} MB gzipped) in {time.time()-t0:.1f}s!"
    )


if __name__ == "__main__":
    main()
