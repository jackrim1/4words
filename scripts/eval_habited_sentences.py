"""Neural Sentence-ness & Visual-Scene Mental Imagery Evaluator for 4words v0.3 (5-Template Storybook + 4-Tier).

Computes and live-verifies FIVE apples-to-apples cohorts using local offline GPT-2:
  1. Top 1,000 Tier 1 Prime Sentences     (highest fluency + mental imagery across all 5 adverb-free templates)
  2. 1,000-Grid Tier 1 Prime Control      (locked 2 km sharp Anglosphere + global urban cores)
  3. 1,000-Grid Tier 2 Urban Control      (locked Global Urban & Towns)
  4. 1,000-Grid Tier 3 Rural Control      (locked Rural Habited)
  5. Bottom 1,000 Tier 1 Prime Sentences  (worst valid Tier 1 Prime sentences at the 4-bit DP floor)

Measures TWO independent neural axes on every single sentence:
  A. Exact Full-Sentence Fluency (`totalLp`, `meanNll`, `ppl`):
       T1 (SVO-ObjAdj)  : "The {n1} {v} {a/an} {adj} {n2}."
       T2 (SubjAdj-SVO) : "The {adj} {n1} {v} {a/an} {n2}."
       T3 (Royal-Intr)  : "The {adj1} {adj2} {n} {vi}."
       T4 (Spatial-L)   : "{A/An} {adj} {n1} {prep} {a/an} {n2}."
       T5 (Spatial-R)   : "{A/An} {n1} {prep} {a/an} {adj} {n2}."
  B. Neural Visual-Scene Mental Imagery (`visualLp`, `visualPpl`):
       Scores how naturally the 4-word scene fits an illustration caption:
       "A vivid illustration of {scene}."

Outputs:
  - data/eval/habited_sentence_benchmark.json
  - data/eval/habited_top_1000.txt
  - data/eval/habited_bottom_1000.txt

Usage:
  /Users/j/code/paint-outline/.venv/bin/python scripts/eval_habited_sentences.py
  # or: npm run eval:sentences
"""
from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
GEN_DIR = ROOT / "data/generated"
EVAL_DIR = ROOT / "data/eval"
sys.path.insert(0, str(ROOT / "pipeline"))
from semantic_classes import (
    A_R1_END,
    A_R1_MOOD_PRIME,
    A_R1_UNIV_COUNT,
    A_R1_UNIV_PRIME,
    A_R2_TASTE_PRIME,
    A_R2_UNIV_COUNT,
    A_R2_UNIV_PRIME,
    N_AGENT_END,
    N_T1_PRIME,
    PREP_PRIME_COUNT,
    V_PRIME_COUNT,
    VI_PRIME_COUNT,
)
from word_filters import load_cmudict

VOWEL_START_PHONES = {
    "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY",
    "IH", "IY", "OW", "OY", "UH", "UW",
}


def indef_article(word: str, cmu: dict[str, list[str]]) -> str:
    prons = cmu.get(word)
    if prons:
        first_phone = prons[0].split()[0].rstrip("012")
        return "an" if first_phone in VOWEL_START_PHONES else "a"
    return "an" if word[0] in "aeiou" else "a"


def format_sentence_and_visual(tup: dict, lists: dict, art: dict[str, str], mass_nouns: set[str] | None = None) -> tuple[str, str, str]:
    mass = mass_nouns or set()
    t = tup["template"]
    if t == 1:
        n1, v, a, n2 = lists["nouns"][tup["n1"]], lists["verbs"][tup["v"]], lists["adjs"][tup["a"]], lists["nouns"][tup["n2"]]
        phrase = f"{n1} {v} {a} {n2}"
        a_n2 = "the" if n2 in mass else art[a]
        a_n1 = "the" if n1 in mass else art[n1]
        sent = f"The {n1} {v} {a_n2} {a} {n2}."
        vis = f"A vivid illustration of {a_n1} {n1} that {v} {a_n2} {a} {n2}."
    elif t == 2:
        a, n1, v, n2 = lists["adjs"][tup["a"]], lists["nouns"][tup["n1"]], lists["verbs"][tup["v"]], lists["nouns"][tup["n2"]]
        phrase = f"{a} {n1} {v} {n2}"
        a_n1 = "the" if n1 in mass else art[a]
        a_n2 = "the" if n2 in mass else art[n2]
        sent = f"The {a} {n1} {v} {a_n2} {n2}."
        vis = f"A vivid illustration of {a_n1} {a} {n1} that {v} {a_n2} {n2}."
    elif t == 3:
        a1, a2, n, vi = lists["adjs"][tup["a1"]], lists["adjs"][tup["a2"]], lists["nouns"][tup["n"]], lists["verbs_intr"][tup["vi"]]
        phrase = f"{a1} {a2} {n} {vi}"
        a_n = "the" if n in mass else art[a1]
        sent = f"The {a1} {a2} {n} {vi}."
        vis = f"A vivid illustration of {a_n} {a1} {a2} {n} that {vi}."
    elif t == 4:
        a, n1, p, n2 = lists["adjs"][tup["a"]], lists["nouns"][tup["n1"]], lists["preps"][tup["p"]], lists["nouns"][tup["n2"]]
        phrase = f"{a} {n1} {p} {n2}"
        a_n1 = "the" if n1 in mass else art[a]
        a_n2 = "the" if n2 in mass else art[n2]
        sent = f"{a_n1.capitalize()} {a} {n1} {p} {a_n2} {n2}."
        vis = f"A vivid illustration of {a_n1} {a} {n1} {p} {a_n2} {n2}."
    else:
        n1, p, a, n2 = lists["nouns"][tup["n1"]], lists["preps"][tup["p"]], lists["adjs"][tup["a"]], lists["nouns"][tup["n2"]]
        phrase = f"{n1} {p} {a} {n2}"
        a_n1 = "the" if n1 in mass else art[n1]
        a_n2 = "the" if n2 in mass else art[a]
        sent = f"{a_n1.capitalize()} {n1} {p} {a_n2} {a} {n2}."
        vis = f"A vivid illustration of {a_n1} {n1} {p} {a_n2} {a} {n2}."
    return phrase, sent, vis


@torch.no_grad()
def score_sentences_exact(
    model,
    tok,
    sentences: list[str],
    device: torch.device,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (total_log_prob, mean_token_nll) for exact full-sentence GPT-2 scoring."""
    enc = [tok.encode(s, add_special_tokens=False) for s in sentences]
    by_len: dict[int, list[int]] = {}
    for i, ids in enumerate(enc):
        by_len.setdefault(len(ids), []).append(i)
    total_lp = np.empty(len(sentences), dtype=np.float32)
    mean_nll = np.empty(len(sentences), dtype=np.float32)
    for seq_len, idxs in sorted(by_len.items()):
        n_pred = max(1, seq_len - 1)
        for st in range(0, len(idxs), batch_size):
            bi = idxs[st : st + batch_size]
            inp = torch.tensor([enc[i] for i in bi], dtype=torch.long, device=device)
            logits = model(inp).logits[:, :-1, :]
            logp = torch.log_softmax(logits, dim=-1)
            targets = inp[:, 1:].unsqueeze(-1)
            tok_lp = logp.gather(-1, targets).squeeze(-1)
            s_lp = tok_lp.sum(dim=-1).float().cpu().numpy()
            total_lp[bi] = s_lp
            mean_nll[bi] = -s_lp / n_pred
    return total_lp, mean_nll


def unpack_nibbles(raw: bytes, offset: int, count: int) -> tuple[np.ndarray, int]:
    nbytes = (count + 1) // 2
    chunk = np.frombuffer(raw, dtype=np.uint8, count=nbytes, offset=offset)
    out = np.empty(nbytes * 2, dtype=np.uint8)
    out[0::2] = chunk & 0x0F
    out[1::2] = chunk >> 4
    return out[:count], offset + nbytes


def load_fwpk(path: Path) -> dict:
    raw = path.read_bytes()
    hdr = struct.unpack("<4sIIIIIIIIIII5B5B5BB4Q5Q5Q5Q", raw[:216])
    assert hdr[0] == b"FWPK" and hdr[1] == 2, f"Expected FWPK v2, got {hdr[0]!r} v{hdr[1]}"
    (
        _, _,
        n_core, n_total,
        a_r1, a_hab, a_total,
        v_phys, v_hab, v_total,
        vi_cnt, prep_cnt,
    ) = hdr[:12]
    t1_thresh = hdr[12:17]
    t2_thresh = hdr[17:22]
    t3_thresh = hdr[22:27]
    off = 216
    q_nv, off = unpack_nibbles(raw, off, n_core * v_hab)
    q_vn, off = unpack_nibbles(raw, off, v_hab * n_core)
    q_an, off = unpack_nibbles(raw, off, a_hab * n_core)
    q_nvi, off = unpack_nibbles(raw, off, n_core * vi_cnt)
    q_n1p, off = unpack_nibbles(raw, off, n_core * prep_cnt)
    q_pn2, off = unpack_nibbles(raw, off, prep_cnt * n_core)
    return {
        "n_core": n_core,
        "n_total": n_total,
        "a_r1": a_r1,
        "a_hab": a_hab,
        "v_phys": v_phys,
        "v_hab": v_hab,
        "vi_cnt": vi_cnt,
        "prep_cnt": prep_cnt,
        "t1_thresh": t1_thresh,
        "t2_thresh": t2_thresh,
        "t3_thresh": t3_thresh,
        "Q_nv": q_nv.reshape(n_core, v_hab),
        "Q_vn": q_vn.reshape(v_hab, n_core),
        "Q_an": q_an.reshape(a_hab, n_core),
        "Q_nvi": q_nvi.reshape(n_core, vi_cnt),
        "Q_n1p": q_n1p.reshape(n_core, prep_cnt),
        "Q_pn2": q_pn2.reshape(prep_cnt, n_core),
    }


def mine_extreme_tier1_candidates(
    fwpk: dict,
    u_n: np.ndarray,
    u_a: np.ndarray,
    u_v: np.ndarray,
    u_vi: np.ndarray,
    desc: bool,
    target_cands: int = 2600,
) -> list[dict]:
    """Discover diverse Top or Bottom valid Tier 1 Prime candidate tuples across ALL 5 templates
    directly from the live FWPK v2 4-bit DP matrices (guaranteeing tier === 1!)."""
    th1, th2, th3, th4, th5 = fwpk["t1_thresh"]
    Q_nv, Q_vn, Q_an = fwpk["Q_nv"], fwpk["Q_vn"], fwpk["Q_an"]
    Q_nvi, Q_n1p, Q_pn2 = fwpk["Q_nvi"], fwpk["Q_n1p"], fwpk["Q_pn2"]

    sort_fn = lambda idxs, arr: sorted(idxs, key=lambda i: float(arr[i]), reverse=desc)

    pool_mult = 1 if desc else 2
    n_agent_pool = sort_fn(range(0, N_AGENT_END), u_n)[: 48 * pool_mult]
    n_obj_pool = sort_fn(range(N_AGENT_END, N_T1_PRIME), u_n)[: 60 * pool_mult]
    n_all_pool = n_agent_pool[: 30 * pool_mult] + n_obj_pool
    n2_pool = sort_fn(range(0, N_T1_PRIME), u_n)[: 85 * pool_mult]

    prime_r1_idxs = list(range(0, A_R1_UNIV_PRIME)) + list(range(A_R1_UNIV_COUNT, A_R1_UNIV_COUNT + A_R1_MOOD_PRIME))
    r2_taste_start = A_R1_END + A_R2_UNIV_COUNT
    prime_r2_idxs = list(range(A_R1_END, A_R1_END + A_R2_UNIV_PRIME)) + list(range(r2_taste_start, r2_taste_start + A_R2_TASTE_PRIME))

    a1_pool = sort_fn(prime_r1_idxs, u_a)[: 35 * pool_mult]
    a2_pool = sort_fn(prime_r2_idxs, u_a)[: 35 * pool_mult]
    a_pool = a1_pool[: 24 * pool_mult] + a2_pool[: 24 * pool_mult]
    v_pool = sort_fn(range(0, V_PRIME_COUNT), u_v)[: 50 * pool_mult]
    vi_pool = sort_fn(range(0, VI_PRIME_COUNT), u_vi)[: 36 * pool_mult]

    hi_s = 13
    lo_max = min(15, max(12, max(th1, th2, th3, th4, th5) - 22))

    cands: list[dict] = []
    seen: set[tuple] = set()

    def add_cand(key: tuple, tup: dict) -> bool:
        if key in seen:
            return False
        seen.add(key)
        cands.append(tup)
        return True

    # Template 1 (SVO-ObjAdj): N1 + V_tr + Adj + N2 (~650)
    t1_added = 0
    for v in v_pool:
        per_v = 0
        for n1 in n_agent_pool:
            s1 = int(Q_nv[n1, v])
            if s1 < 9 or (desc and s1 < hi_s) or (not desc and s1 > lo_max):
                continue
            for n2 in n2_pool:
                if n1 == n2:
                    continue
                s2 = int(Q_vn[v, n2])
                if s2 < 9 or (desc and s2 < hi_s) or (not desc and s2 > lo_max + 1):
                    continue
                for a in a_pool:
                    s3 = int(Q_an[a, n2])
                    if s3 < 9:
                        continue
                    sm = s1 + s2 + s3
                    if sm < th1 or (not desc and sm > th1 + 2):
                        continue
                    if add_cand((1, n1, v, a, n2), {"template": 1, "n1": n1, "v": v, "a": a, "n2": n2}):
                        t1_added += 1
                        per_v += 1
                        if per_v >= 22 or t1_added >= 650:
                            break
                if per_v >= 22 or t1_added >= 650:
                    break
            if per_v >= 22 or t1_added >= 650:
                break
        if t1_added >= 650:
            break

    # Template 2 (SubjAdj-SVO): Adj + N1 + V_tr + N2 (~650)
    t2_added = 0
    for v in v_pool:
        per_v = 0
        for n1 in n_agent_pool:
            s2 = int(Q_nv[n1, v])
            if s2 < 9 or (desc and s2 < hi_s) or (not desc and s2 > lo_max):
                continue
            for a in a_pool:
                s1 = int(Q_an[a, n1])
                if s1 < 9 or (desc and s1 < hi_s) or (not desc and s1 > lo_max + 1):
                    continue
                for n2 in n2_pool:
                    if n1 == n2:
                        continue
                    s3 = int(Q_vn[v, n2])
                    if s3 < 9:
                        continue
                    sm = s1 + s2 + s3
                    if sm < th2 or (not desc and sm > th2 + 2):
                        continue
                    if add_cand((2, a, n1, v, n2), {"template": 2, "a": a, "n1": n1, "v": v, "n2": n2}):
                        t2_added += 1
                        per_v += 1
                        if per_v >= 22 or t2_added >= 650:
                            break
                if per_v >= 22 or t2_added >= 650:
                    break
            if per_v >= 22 or t2_added >= 650:
                break
        if t2_added >= 650:
            break

    # Template 3 (Royal-Intr): Adj1 + Adj2 + N + V_intr (~300)
    t3_added = 0
    for n in n_all_pool:
        per_n = 0
        for vi in vi_pool:
            s3 = int(Q_nvi[n, vi])
            if s3 < 9 or (desc and s3 < hi_s) or (not desc and s3 > lo_max):
                continue
            for a1 in a1_pool[:22]:
                s1 = int(Q_an[a1, n])
                if s1 < 9 or (desc and s1 < hi_s):
                    continue
                for a2 in a2_pool[:22]:
                    s2 = int(Q_an[a2, n])
                    if s2 < 9:
                        continue
                    sm = s1 + s2 + s3
                    if sm < th3 or (not desc and sm > th3 + 2):
                        continue
                    if add_cand((3, a1, a2, n, vi), {"template": 3, "a1": a1, "a2": a2, "n": n, "vi": vi}):
                        t3_added += 1
                        per_n += 1
                        if per_n >= 14 or t3_added >= 300:
                            break
                if per_n >= 14 or t3_added >= 300:
                    break
            if per_n >= 14 or t3_added >= 300:
                break
        if t3_added >= 300:
            break

    # Template 4 (Spatial-L): Adj + N1 + Prep + N2 (~500)
    t4_added = 0
    for p in range(PREP_PRIME_COUNT):
        per_p = 0
        for n1 in n_all_pool:
            s2 = int(Q_n1p[n1, p])
            if s2 < 9 or (desc and s2 < hi_s) or (not desc and s2 > lo_max):
                continue
            for a in a_pool[:30]:
                s1 = int(Q_an[a, n1])
                if s1 < 9 or (desc and s1 < hi_s):
                    continue
                for n2 in n2_pool[:55]:
                    if n1 == n2:
                        continue
                    s3 = int(Q_pn2[p, n2])
                    if s3 < 9:
                        continue
                    sm = s1 + s2 + s3
                    if sm < th4 or (not desc and sm > th4 + 2):
                        continue
                    if add_cand((4, a, n1, p, n2), {"template": 4, "a": a, "n1": n1, "p": p, "n2": n2}):
                        t4_added += 1
                        per_p += 1
                        if per_p >= 28 or t4_added >= 500:
                            break
                if per_p >= 28 or t4_added >= 500:
                    break
            if per_p >= 28 or t4_added >= 500:
                break
        if t4_added >= 500:
            break

    # Template 5 (Spatial-R): N1 + Prep + Adj + N2 (~500)
    t5_added = 0
    for p in range(PREP_PRIME_COUNT):
        per_p = 0
        for n1 in n_all_pool:
            s1 = int(Q_n1p[n1, p])
            if s1 < 9 or (desc and s1 < hi_s) or (not desc and s1 > lo_max):
                continue
            for n2 in n2_pool[:55]:
                if n1 == n2:
                    continue
                s2 = int(Q_pn2[p, n2])
                if s2 < 9 or (desc and s2 < hi_s):
                    continue
                for a in a_pool[:30]:
                    s3 = int(Q_an[a, n2])
                    if s3 < 9:
                        continue
                    sm = s1 + s2 + s3
                    if sm < th5 or (not desc and sm > th5 + 2):
                        continue
                    if add_cand((5, n1, p, a, n2), {"template": 5, "n1": n1, "p": p, "a": a, "n2": n2}):
                        t5_added += 1
                        per_p += 1
                        if per_p >= 28 or t5_added >= 500:
                            break
                if per_p >= 28 or t5_added >= 500:
                    break
            if per_p >= 28 or t5_added >= 500:
                break
        if t5_added >= 500:
            break

    return cands[:target_cands]


def pick_diverse_k(rows: list[dict], k: int, max_word: int = 45, max_pair: int = 8) -> list[dict]:
    out = []
    word_cnt: dict[str, int] = {}
    pair_cnt: dict[tuple[str, str], int] = {}
    for r in rows:
        ws = r["phrase"].split()
        pk = (ws[0], ws[1])
        if pair_cnt.get(pk, 0) >= max_pair:
            continue
        if any(word_cnt.get(w, 0) >= max_word for w in ws):
            continue
        out.append(r)
        pair_cnt[pk] = pair_cnt.get(pk, 0) + 1
        for w in ws:
            word_cnt[w] = word_cnt.get(w, 0) + 1
        if len(out) >= k:
            break
    if len(out) < k:
        seen = {r["phrase"] for r in out}
        for r in rows:
            if r["phrase"] in seen:
                continue
            out.append(r)
            seen.add(r["phrase"])
            if len(out) >= k:
                break
    return out


def summarize_neural(rows: list[dict]) -> dict:
    lps = np.array([r["totalLp"] for r in rows], dtype=np.float64)
    nlls = np.array([r["meanNll"] for r in rows], dtype=np.float64)
    vlps = np.array([r["visualLp"] for r in rows], dtype=np.float64)
    vnlls = np.array([r["visualNll"] for r in rows], dtype=np.float64)
    t_counts = {str(t): sum(1 for r in rows if r["indices"]["template"] == t) for t in (1, 2, 3, 4, 5)}
    return {
        "count": len(rows),
        "templateCounts": t_counts,
        "totalLpMean": round(float(lps.mean()), 3),
        "totalLpMedian": round(float(np.median(lps)), 3),
        "totalLpP10": round(float(np.quantile(lps, 0.10)), 3),
        "totalLpP90": round(float(np.quantile(lps, 0.90)), 3),
        "totalLpMin": round(float(lps.min()), 3),
        "totalLpMax": round(float(lps.max()), 3),
        "meanNllAvg": round(float(nlls.mean()), 3),
        "medianPpl": round(float(math.exp(float(np.median(nlls)))), 1),
        "visualLpMean": round(float(vlps.mean()), 3),
        "visualLpMedian": round(float(np.median(vlps)), 3),
        "visualMedianPpl": round(float(math.exp(float(np.median(vnlls)))), 1),
    }


def verify_with_js_codec(tuples: list[dict], expected_tier: int = 1) -> dict:
    node_code = r"""
    import fs from 'node:fs';
    import { loadCodec } from './server.js';
    const codec = loadCodec();
    const { tuples, expectedTier } = JSON.parse(fs.readFileSync(0, 'utf8'));
    let validCount = 0, mappedCount = 0, surplusCount = 0;
    for (let i = 0; i < tuples.length; i++) {
      const tup = tuples[i];
      const packed = codec.packer.packTuple(tup);
      if (packed.tier !== expectedTier) {
        throw new Error(`Expected tier ${expectedTier} at idx ${i}, got ${packed.tier}: ${JSON.stringify(tup)}`);
      }
      const d = codec.decodeTuple(tup, { allowSurplus: true });
      if (!d) throw new Error(`decodeTuple returned null at idx ${i}`);
      validCount++;
      if (d.isSurplus) surplusCount++;
      else mappedCount++;
    }
    console.log(JSON.stringify({ validCount, mappedCount, surplusCount }));
    """
    res = subprocess.run(
        ["node", "--input-type=module", "-e", node_code],
        cwd=str(ROOT),
        input=json.dumps({"tuples": tuples, "expectedTier": expected_tier}),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(res.stdout)


def main() -> None:
    t0 = time.time()
    lists = {
        "preps": (GEN_DIR / "prep.txt").read_text(encoding="utf-8").splitlines(),
        "adjs": (GEN_DIR / "adj.txt").read_text(encoding="utf-8").splitlines(),
        "verbs": (GEN_DIR / "verb.txt").read_text(encoding="utf-8").splitlines(),
        "verbs_intr": (GEN_DIR / "verb_intr.txt").read_text(encoding="utf-8").splitlines(),
        "nouns": (GEN_DIR / "noun.txt").read_text(encoding="utf-8").splitlines(),
    }
    fwpk = load_fwpk(GEN_DIR / "neural_tables.bin")
    cmu = load_cmudict(ROOT / "data/raw/cmudict.dict")

    all_art_words = set(lists["adjs"] + lists["nouns"])
    art = {w: indef_article(w, cmu) for w in all_art_words}
    mass_nouns: set[str] = set()
    nouns_tsv = GEN_DIR / "nouns_scored.tsv"
    if nouns_tsv.exists():
        import csv as _csv
        with nouns_tsv.open(encoding="utf-8") as nf:
            for row in _csv.DictReader(nf, delimiter="\t"):
                if row.get("is_mass") == "1":
                    mass_nouns.add(row["word"])

    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 4))
    print(f"Loading local offline gpt2 on {device} (threads={torch.get_num_threads()})...")
    tok = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained("gpt2", local_files_only=True).to(device)
    model.eval()

    # Step 1: Fast unigram slot priors for discovering extreme Tier 1 Prime candidates across all 5 templates
    print("Step 1/5: Computing GPT-2 visual + fluency slot priors...")
    t1 = time.time()
    u_n, _ = score_sentences_exact(model, tok, [f"A vivid illustration of {'the' if w in mass_nouns else art[w]} {w}." for w in lists["nouns"][:N_T1_PRIME]], device, 256)
    u_a, _ = score_sentences_exact(model, tok, [f"A vivid illustration of {art[w]} {w} box." for w in lists["adjs"][:fwpk["a_hab"]]], device, 256)
    u_v, _ = score_sentences_exact(model, tok, [f"The fox {w} the lantern." for w in lists["verbs"][:V_PRIME_COUNT]], device, 256)
    u_vi, _ = score_sentences_exact(model, tok, [f"The candle {w}." for w in lists["verbs_intr"][:VI_PRIME_COUNT]], device, 256)
    print(f"  Slot priors ready in {time.time() - t1:.1f}s")

    def score_cohort_tuples(tuples: list[dict]) -> list[dict]:
        phrases, sents, viss = [], [], []
        for tup in tuples:
            p, s, v = format_sentence_and_visual(tup, lists, art, mass_nouns)
            phrases.append(p)
            sents.append(s)
            viss.append(v)
        lp, nll = score_sentences_exact(model, tok, sents, device, 128)
        vlp, vnll = score_sentences_exact(model, tok, viss, device, 128)
        rows = []
        for i, tup in enumerate(tuples):
            rows.append({
                "phrase": phrases[i],
                "sentence": sents[i],
                "visualCaption": viss[i],
                "indices": tup,
                "totalLp": round(float(lp[i]), 3),
                "meanNll": round(float(nll[i]), 3),
                "ppl": round(math.exp(float(nll[i])), 1),
                "visualLp": round(float(vlp[i]), 3),
                "visualNll": round(float(vnll[i]), 3),
                "visualPpl": round(math.exp(float(vnll[i])), 1),
            })
        return rows

    # Step 2: Top 1,000 Tier 1 Prime Sentences
    print("Step 2/5: Discovering & scoring TRUE Neural Top 1,000 Tier 1 Prime sentences (all 5 templates)...")
    t2 = time.time()
    top_cands = mine_extreme_tier1_candidates(fwpk, u_n, u_a, u_v, u_vi, desc=True, target_cands=2500)
    top_scored = score_cohort_tuples(top_cands)
    top_scored.sort(key=lambda r: -(0.5 * r["totalLp"] + 0.5 * r["visualLp"]))
    top_1000 = pick_diverse_k(top_scored, 1000, max_word=45, max_pair=8)
    for rank, r in enumerate(top_1000, 1):
        r["rank"] = rank
    assert len(top_1000) == 1000, f"Expected 1000 top rows, got {len(top_1000)}"
    print(f"  Top 1,000 ready in {time.time() - t2:.1f}s (best logP={top_1000[0]['totalLp']:.2f}, visLogP={top_1000[0]['visualLp']:.2f})")

    # Step 3: Bottom 1,000 Tier 1 Prime Sentences
    print("Step 3/5: Discovering & scoring TRUE Neural Bottom 1,000 Tier 1 Prime sentences (all 5 templates)...")
    t3 = time.time()
    bot_cands = mine_extreme_tier1_candidates(fwpk, u_n, u_a, u_v, u_vi, desc=False, target_cands=2500)
    bot_scored = score_cohort_tuples(bot_cands)
    bot_scored.sort(key=lambda r: (0.5 * r["totalLp"] + 0.5 * r["visualLp"]))
    bot_1000 = pick_diverse_k(bot_scored, 1000, max_word=45, max_pair=8)
    for rank, r in enumerate(bot_1000, 1):
        r["rank"] = rank
    assert len(bot_1000) == 1000, f"Expected 1000 bottom rows, got {len(bot_1000)}"
    print(f"  Bottom 1,000 ready in {time.time() - t3:.1f}s (worst logP={bot_1000[0]['totalLp']:.2f}, visLogP={bot_1000[0]['visualLp']:.2f})")

    # Step 4: Locked 1,000-Grid Tier 1 Prime + Tier 2 Global Urban + Tier 3 Rural Controls
    print("Step 4/5: Scoring locked 1,000-grid Tier 1 Prime, Tier 2 Urban, and Tier 3 Rural controls...")
    t4 = time.time()
    ctrl_data = json.loads((EVAL_DIR / "habited_control_1000.json").read_text(encoding="utf-8"))

    def score_ctrl_slice(src_rows: list[dict]) -> tuple[list[dict], list[dict]]:
        tups = [g["indices"] for g in src_rows]
        scored = score_cohort_tuples(tups)
        for i, r in enumerate(scored):
            r["index"] = i
            r["gridId"] = src_rows[i]["gridId"]
            r["lat"] = src_rows[i]["lat"]
            r["lon"] = src_rows[i]["lon"]
        return tups, scored

    ctrl_t1_tuples, ctrl_t1_rows = score_ctrl_slice(ctrl_data["habited"])
    ctrl_t2_tuples, ctrl_t2_rows = score_ctrl_slice(ctrl_data["urban"])
    ctrl_t3_tuples, ctrl_t3_rows = score_ctrl_slice(ctrl_data["rural"])
    print(f"  Controls scored in {time.time() - t4:.1f}s")

    # Step 5: Live JS FourWordsCodec verification across ALL 5,000 tuples
    print("Step 5/5: Live-verifying all 5,000 tuples via JS FourWordsCodec...")
    v_top = verify_with_js_codec([r["indices"] for r in top_1000], expected_tier=1)
    v_ctrl = verify_with_js_codec(ctrl_t1_tuples, expected_tier=1)
    v_urban = verify_with_js_codec(ctrl_t2_tuples, expected_tier=2)
    v_rural = verify_with_js_codec(ctrl_t3_tuples, expected_tier=3)
    v_bot = verify_with_js_codec([r["indices"] for r in bot_1000], expected_tier=1)

    ctrl_sorted = sorted(ctrl_t1_rows, key=lambda r: r["totalLp"])
    report = {
        "version": "v0.3-storybook-sentence-and-imagery-benchmark",
        "model": "gpt2",
        "createdAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsedSeconds": round(time.time() - t0, 1),
        "verification": {
            "top1000": v_top,
            "control1000": v_ctrl,
            "urbanControl1000": v_urban,
            "ruralControl1000": v_rural,
            "bottom1000": v_bot,
        },
        "summary": {
            "top1000": summarize_neural(top_1000),
            "control1000": summarize_neural(ctrl_t1_rows),
            "urbanControl1000": summarize_neural(ctrl_t2_rows),
            "ruralControl1000": summarize_neural(ctrl_t3_rows),
            "bottom1000": summarize_neural(bot_1000),
        },
        "controlBest20": ctrl_sorted[-20:][::-1],
        "controlWorst20": ctrl_sorted[:20],
        "top1000": top_1000,
        "bottom1000": bot_1000,
        "control1000": ctrl_t1_rows,
        "urbanControl1000": ctrl_t2_rows,
        "ruralControl1000": ctrl_t3_rows,
    }

    (EVAL_DIR / "habited_sentence_benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (EVAL_DIR / "habited_top_1000.txt").write_text(
        "\n".join(f"{r['rank']:4d}\tT{r['indices']['template']}\t{r['totalLp']:7.2f}\t{r['visualLp']:7.2f}\t{r['ppl']:7.1f}\t{r['phrase']}" for r in top_1000) + "\n",
        encoding="utf-8",
    )
    (EVAL_DIR / "habited_bottom_1000.txt").write_text(
        "\n".join(f"{r['rank']:4d}\tT{r['indices']['template']}\t{r['totalLp']:7.2f}\t{r['visualLp']:7.2f}\t{r['ppl']:9.1f}\t{r['phrase']}" for r in bot_1000) + "\n",
        encoding="utf-8",
    )

    print(f"\n=== v0.3 STORYBOOK SENTENCE-NESS & VISUAL IMAGERY BENCHMARK (GPT-2 EXACT, {time.time()-t0:.1f}s) ===")
    for label, key in [
        ("Top 1,000 (T1 Prime)", "top1000"),
        ("Control 1,000 (T1 Prime)", "control1000"),
        ("Urban Ctrl 1k (T2 Urban)", "urbanControl1000"),
        ("Rural Ctrl 1k (T3 Rural)", "ruralControl1000"),
        ("Bottom 1,000 (T1 Prime)", "bottom1000"),
    ]:
        s = report["summary"][key]
        print(
            f"  {label:24s} | logP={s['totalLpMean']:7.2f} (med {s['totalLpMedian']:7.2f}) | "
            f"medPPL={s['medianPpl']:7.1f} | visualLogP={s['visualLpMean']:7.2f} (visPPL={s['visualMedianPpl']:6.1f})"
        )

    print("\n--- Top 15 Tier 1 Prime Sentences (Verified v0.3) ---")
    for r in top_1000[:15]:
        print(f"  #{r['rank']:4d} T{r['indices']['template']} lp={r['totalLp']:6.2f} vis={r['visualLp']:6.2f}  {r['phrase']}")

    print("\n--- Control 1,000 (Tier 1 Prime): Best 10 vs Worst 10 Actual 4m Squares ---")
    print("  [Best 10]")
    for r in report["controlBest20"][:10]:
        print(f"    T{r['indices']['template']} lp={r['totalLp']:6.2f} vis={r['visualLp']:6.2f}  {r['phrase']:36s} ({r['lat']:+.3f}, {r['lon']:+.3f})")
    print("  [Worst 10]")
    for r in report["controlWorst20"][:10]:
        print(f"    T{r['indices']['template']} lp={r['totalLp']:6.2f} vis={r['visualLp']:6.2f}  {r['phrase']:36s} ({r['lat']:+.3f}, {r['lon']:+.3f})")

    print("\n--- Bottom 15 Tier 1 Prime Sentences (Verified Tier 1 Prime Floor!) ---")
    for r in bot_1000[:15]:
        print(f"  #{r['rank']:4d} T{r['indices']['template']} lp={r['totalLp']:6.2f} vis={r['visualLp']:6.2f}  {r['phrase']}")


if __name__ == "__main__":
    main()
