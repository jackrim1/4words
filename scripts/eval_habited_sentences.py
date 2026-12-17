"""Neural Sentence-ness & Visual-Scene Mental Imagery Evaluator for 4words v0.2 (4-Template + 3-Tier).

Computes and live-verifies FOUR apples-to-apples cohorts using local offline GPT-2:
  1. Top 1,000 Tier 1A Sentences    (highest fluency + mental imagery across all 4 POS-disjoint templates)
  2. 1,000-Grid Tier 1A Control     (locked Populated & Visited <= 30 km + Urban control grids)
  3. 1,000-Grid Tier 1B Control     (locked Rural Habited 30..75 km control grids)
  4. Bottom 1,000 Tier 1A Sentences (worst valid Tier 1A sentences at the 3-bit DP floor)

Measures TWO independent neural axes on every single sentence:
  A. Exact Full-Sentence Fluency (`totalLp`, `meanNll`, `ppl`):
       T1 (SVO-Adj)     : "The {n1} {v} {a/an} {adj} {n2}."
       T2 (SVO-Adv)     : "The {n1} {adv} {v} {a/an} {n2}."
       T3 (Royal-Intr)  : "The {adj1} {adj2} {n} {vi}."
       T4 (Spatial-Prep): "{A/An} {adj} {n1} {prep} {a/an} {n2}."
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


def format_sentence_and_visual(tup: dict, lists: dict, art: dict[str, str]) -> tuple[str, str, str]:
    t = tup["template"]
    if t == 1:
        n1, v, a, n2 = lists["nouns"][tup["n1"]], lists["verbs"][tup["v"]], lists["adjs"][tup["a"]], lists["nouns"][tup["n2"]]
        phrase = f"{n1} {v} {a} {n2}"
        sent = f"The {n1} {v} {art[a]} {a} {n2}."
        vis = f"A vivid illustration of {art[n1]} {n1} that {v} {art[a]} {a} {n2}."
    elif t == 2:
        n1, adv, v, n2 = lists["nouns"][tup["n1"]], lists["advs"][tup["adv"]], lists["verbs"][tup["v"]], lists["nouns"][tup["n2"]]
        phrase = f"{n1} {adv} {v} {n2}"
        sent = f"The {n1} {adv} {v} {art[n2]} {n2}."
        vis = f"A vivid illustration of {art[n1]} {n1} that {adv} {v} {art[n2]} {n2}."
    elif t == 3:
        a1, a2, n, vi = lists["adjs"][tup["a1"]], lists["adjs"][tup["a2"]], lists["nouns"][tup["n"]], lists["verbs_intr"][tup["vi"]]
        phrase = f"{a1} {a2} {n} {vi}"
        sent = f"The {a1} {a2} {n} {vi}."
        vis = f"A vivid illustration of {art[a1]} {a1} {a2} {n} that {vi}."
    else:
        a, n1, p, n2 = lists["adjs"][tup["a"]], lists["nouns"][tup["n1"]], lists["preps"][tup["p"]], lists["nouns"][tup["n2"]]
        phrase = f"{a} {n1} {p} {n2}"
        a_cap = art[a].capitalize()
        sent = f"{a_cap} {a} {n1} {p} {art[n2]} {n2}."
        vis = f"A vivid illustration of {art[a]} {a} {n1} {p} {art[n2]} {n2}."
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
    hdr = struct.unpack("<4s13I8B3Q4Q4QI", raw[:156])
    assert hdr[0] == b"FWPK" and hdr[1] == 1
    (
        _, _,
        n_t1a, n_t1b, n_total,
        a_r1, a_hab, a_total,
        v_phys, v_hab, v_total,
        adv_cnt, vi_cnt, prep_cnt,
        th1a_1, th1a_2, th1a_3, th1a_4,
        th1b_1, th1b_2, th1b_3, th1b_4,
        *_rest,
    ) = hdr
    off = 156
    q_nv, off = unpack_nibbles(raw, off, n_t1b * v_hab)
    q_vn, off = unpack_nibbles(raw, off, v_hab * n_t1b)
    q_an, off = unpack_nibbles(raw, off, a_hab * n_t1b)
    q_adv_v, off = unpack_nibbles(raw, off, adv_cnt * v_hab)
    q_nvi, off = unpack_nibbles(raw, off, n_t1b * vi_cnt)
    q_n1p, off = unpack_nibbles(raw, off, n_t1b * prep_cnt)
    q_pn2, off = unpack_nibbles(raw, off, prep_cnt * n_t1b)
    return {
        "n_t1a": n_t1a, "n_t1b": n_t1b, "a_r1": a_r1, "a_hab": a_hab,
        "v_phys": v_phys, "v_hab": v_hab, "adv_cnt": adv_cnt, "vi_cnt": vi_cnt, "prep_cnt": prep_cnt,
        "t1a_thresh": (th1a_1, th1a_2, th1a_3, th1a_4),
        "Q_nv": q_nv.reshape(n_t1b, v_hab),
        "Q_vn": q_vn.reshape(v_hab, n_t1b),
        "Q_an": q_an.reshape(a_hab, n_t1b),
        "Q_adv_v": q_adv_v.reshape(adv_cnt, v_hab),
        "Q_nvi": q_nvi.reshape(n_t1b, vi_cnt),
        "Q_n1p": q_n1p.reshape(n_t1b, prep_cnt),
        "Q_pn2": q_pn2.reshape(prep_cnt, n_t1b),
    }


def mine_extreme_tier1a_candidates(fwpk: dict, lists: dict, u_n: np.ndarray, u_a: np.ndarray, u_v: np.ndarray, u_vi: np.ndarray, u_adv: np.ndarray, desc: bool, target_cands: int = 2600) -> list[dict]:
    """Discover diverse Top or Bottom valid Tier 1A candidate tuples across ALL 4 templates
    directly from the live FWPK 3-bit DP matrices (guaranteeing tier === 1!)."""
    n_lim = fwpk["n_t1a"]
    a_r1 = fwpk["a_r1"]
    a_hab = fwpk["a_hab"]
    v_phys = fwpk["v_phys"]
    v_hab = fwpk["v_hab"]
    th1, th2, th3, th4 = fwpk["t1a_thresh"]
    Q_nv, Q_vn, Q_an = fwpk["Q_nv"], fwpk["Q_vn"], fwpk["Q_an"]
    Q_adv_v, Q_nvi, Q_n1p, Q_pn2 = fwpk["Q_adv_v"], fwpk["Q_nvi"], fwpk["Q_n1p"], fwpk["Q_pn2"]

    sort_fn = (lambda idxs, arr: sorted(idxs, key=lambda i: float(arr[i]), reverse=desc))
    n_anim_pool = sort_fn(range(0, 480), u_n)[:40]
    n_obj_pool = sort_fn(range(480, n_lim), u_n)[:55]
    n1_pool = n_anim_pool + n_obj_pool
    n2_pool = sort_fn(range(0, n_lim), u_n)[:80]
    a1_pool = sort_fn(range(0, a_r1), u_a)[:35]
    a2_pool = sort_fn(range(a_r1, a_hab), u_a)[:35]
    a_pool = a1_pool[:24] + a2_pool[:24]
    v_pool = sort_fn(range(0, v_phys), u_v)[:24] + sort_fn(range(v_phys, v_hab), u_v)[:26]
    vi_pool = sort_fn(range(0, fwpk["vi_cnt"]), u_vi)[:32]
    adv_pool = sort_fn(range(0, fwpk["adv_cnt"]), u_adv)[:26]

    cands: list[dict] = []
    seen: set[tuple] = set()

    def add_cand(key: tuple, tup: dict) -> bool:
        if key in seen:
            return False
        seen.add(key)
        cands.append(tup)
        return True

    # Template 1 (SVO-Adj): target ~950 candidates
    t1_added = 0
    for v in v_pool:
        per_v = 0
        for n1 in n1_pool:
            s1 = int(Q_nv[n1, v])
            if s1 == 0 or (desc and s1 < 6) or (not desc and s1 > 4):
                continue
            for n2 in n2_pool:
                if n1 == n2:
                    continue
                s2 = int(Q_vn[v, n2])
                if s2 == 0 or (desc and s2 < 6) or (not desc and s1 + s2 > th1 + 1):
                    continue
                for a in a_pool:
                    s3 = int(Q_an[a, n2])
                    if s3 == 0:
                        continue
                    sm = s1 + s2 + s3
                    if sm < th1 or (not desc and sm > th1 + 1):
                        continue
                    if add_cand((1, n1, v, a, n2), {"template": 1, "n1": n1, "v": v, "a": a, "n2": n2}):
                        t1_added += 1
                        per_v += 1
                        if per_v >= 28 or t1_added >= 1000:
                            break
                if per_v >= 28 or t1_added >= 1000:
                    break
            if per_v >= 28 or t1_added >= 1000:
                break
        if t1_added >= 1000:
            break

    # Template 2 (SVO-Adv): target ~500 candidates
    t2_added = 0
    for v in v_pool[:35]:
        per_v = 0
        for n1 in n1_pool:
            s1 = int(Q_nv[n1, v])
            if s1 == 0 or (desc and s1 < 6) or (not desc and s1 > 4):
                continue
            for n2 in n2_pool[:55]:
                if n1 == n2:
                    continue
                s2 = int(Q_vn[v, n2])
                if s2 == 0 or (desc and s2 < 6):
                    continue
                for adv in adv_pool:
                    s3 = int(Q_adv_v[adv, v])
                    if s3 == 0:
                        continue
                    sm = s1 + s2 + s3
                    if sm < th2 or (not desc and sm > th2 + 1):
                        continue
                    if add_cand((2, n1, adv, v, n2), {"template": 2, "n1": n1, "adv": adv, "v": v, "n2": n2}):
                        t2_added += 1
                        per_v += 1
                        if per_v >= 20 or t2_added >= 500:
                            break
                if per_v >= 20 or t2_added >= 500:
                    break
            if per_v >= 20 or t2_added >= 500:
                break
        if t2_added >= 500:
            break

    # Template 3 (Royal-Intr): target ~450 candidates
    t3_added = 0
    for n in n1_pool:
        per_n = 0
        for vi in vi_pool:
            s3 = int(Q_nvi[n, vi])
            if s3 == 0 or (desc and s3 < 6):
                continue
            for a1 in a1_pool[:22]:
                s1 = int(Q_an[a1, n])
                if s1 == 0 or (desc and s1 < 6):
                    continue
                for a2 in a2_pool[:22]:
                    s2 = int(Q_an[a2, n])
                    if s2 == 0:
                        continue
                    sm = s1 + s2 + s3
                    if sm < th3 or (not desc and sm > th3 + 1):
                        continue
                    if add_cand((3, a1, a2, n, vi), {"template": 3, "a1": a1, "a2": a2, "n": n, "vi": vi}):
                        t3_added += 1
                        per_n += 1
                        if per_n >= 16 or t3_added >= 450:
                            break
                if per_n >= 16 or t3_added >= 450:
                    break
            if per_n >= 16 or t3_added >= 450:
                break
        if t3_added >= 450:
            break

    # Template 4 (Spatial-Prep): target ~750 candidates
    t4_added = 0
    for p in range(fwpk["prep_cnt"]):
        per_p = 0
        for n1 in n1_pool:
            s2 = int(Q_n1p[n1, p])
            if s2 == 0 or (desc and s2 < 6):
                continue
            for a in a_pool[:30]:
                s1 = int(Q_an[a, n1])
                if s1 == 0 or (desc and s1 < 6):
                    continue
                for n2 in n2_pool[:55]:
                    if n1 == n2:
                        continue
                    s3 = int(Q_pn2[p, n2])
                    if s3 == 0:
                        continue
                    sm = s1 + s2 + s3
                    if sm < th4 or (not desc and sm > th4 + 1):
                        continue
                    if add_cand((4, a, n1, p, n2), {"template": 4, "a": a, "n1": n1, "p": p, "n2": n2}):
                        t4_added += 1
                        per_p += 1
                        if per_p >= 35 or t4_added >= 750:
                            break
                if per_p >= 35 or t4_added >= 750:
                    break
            if per_p >= 35 or t4_added >= 750:
                break
        if t4_added >= 750:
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
    t_counts = {str(t): sum(1 for r in rows if r["indices"]["template"] == t) for t in (1, 2, 3, 4)}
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
        "advs": (GEN_DIR / "adv.txt").read_text(encoding="utf-8").splitlines(),
        "adjs": (GEN_DIR / "adj.txt").read_text(encoding="utf-8").splitlines(),
        "verbs": (GEN_DIR / "verb.txt").read_text(encoding="utf-8").splitlines(),
        "verbs_intr": (GEN_DIR / "verb_intr.txt").read_text(encoding="utf-8").splitlines(),
        "nouns": (GEN_DIR / "noun.txt").read_text(encoding="utf-8").splitlines(),
    }
    fwpk = load_fwpk(GEN_DIR / "neural_tables.bin")
    cmu = load_cmudict(ROOT / "data/raw/cmudict.dict")

    all_art_words = set(lists["adjs"] + lists["nouns"])
    art = {w: indef_article(w, cmu) for w in all_art_words}

    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 4))
    print(f"Loading local offline gpt2 on {device} (threads={torch.get_num_threads()})...")
    tok = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained("gpt2", local_files_only=True).to(device)
    model.eval()

    # Step 1: Fast unigram slot priors for discovering extreme Tier 1A candidates across all 4 templates
    print("Step 1/5: Computing GPT-2 visual + fluency slot priors...")
    t1 = time.time()
    n_lim = fwpk["n_t1a"]
    u_n, _ = score_sentences_exact(model, tok, [f"A vivid illustration of {art[w]} {w}." for w in lists["nouns"][:n_lim]], device, 256)
    u_a, _ = score_sentences_exact(model, tok, [f"A vivid illustration of {art[w]} {w} box." for w in lists["adjs"][:fwpk["a_hab"]]], device, 256)
    u_v, _ = score_sentences_exact(model, tok, [f"The fox {w} the lantern." for w in lists["verbs"][:fwpk["v_hab"]]], device, 256)
    u_vi, _ = score_sentences_exact(model, tok, [f"The lantern {w}." for w in lists["verbs_intr"]], device, 256)
    u_adv, _ = score_sentences_exact(model, tok, [f"The fox {w} built the raft." for w in lists["advs"]], device, 256)
    print(f"  Slot priors ready in {time.time() - t1:.1f}s")

    def score_cohort_tuples(tuples: list[dict]) -> list[dict]:
        phrases, sents, viss = [], [], []
        for tup in tuples:
            p, s, v = format_sentence_and_visual(tup, lists, art)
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

    # Step 2: Top 1,000 Tier 1A Sentences
    print("Step 2/5: Discovering & scoring TRUE Neural Top 1,000 Tier 1A sentences (all 4 templates)...")
    t2 = time.time()
    top_cands = mine_extreme_tier1a_candidates(fwpk, lists, u_n, u_a, u_v, u_vi, u_adv, desc=True, target_cands=2500)
    top_scored = score_cohort_tuples(top_cands)
    top_scored.sort(key=lambda r: -(0.5 * r["totalLp"] + 0.5 * r["visualLp"]))
    top_1000 = pick_diverse_k(top_scored, 1000, max_word=45, max_pair=8)
    for rank, r in enumerate(top_1000, 1):
        r["rank"] = rank
    assert len(top_1000) == 1000, f"Expected 1000 top rows, got {len(top_1000)}"
    print(f"  Top 1,000 ready in {time.time() - t2:.1f}s (best logP={top_1000[0]['totalLp']:.2f}, visLogP={top_1000[0]['visualLp']:.2f})")

    # Step 3: Bottom 1,000 Tier 1A Sentences
    print("Step 3/5: Discovering & scoring TRUE Neural Bottom 1,000 Tier 1A sentences (all 4 templates)...")
    t3 = time.time()
    bot_cands = mine_extreme_tier1a_candidates(fwpk, lists, u_n, u_a, u_v, u_vi, u_adv, desc=False, target_cands=2500)
    bot_scored = score_cohort_tuples(bot_cands)
    bot_scored.sort(key=lambda r: (0.5 * r["totalLp"] + 0.5 * r["visualLp"]))
    bot_1000 = pick_diverse_k(bot_scored, 1000, max_word=45, max_pair=8)
    for rank, r in enumerate(bot_1000, 1):
        r["rank"] = rank
    assert len(bot_1000) == 1000, f"Expected 1000 bottom rows, got {len(bot_1000)}"
    print(f"  Bottom 1,000 ready in {time.time() - t3:.1f}s (worst logP={bot_1000[0]['totalLp']:.2f}, visLogP={bot_1000[0]['visualLp']:.2f})")

    # Step 4: Locked 1,000-Grid Tier 1A Control + 1,000-Grid Tier 1B Rural Control
    print("Step 4/5: Scoring locked 1,000-grid Tier 1A Populated + 1,000-grid Tier 1B Rural controls...")
    t4 = time.time()
    ctrl_data = json.loads((EVAL_DIR / "habited_control_1000.json").read_text(encoding="utf-8"))
    ctrl_t1a_tuples = [g["indices"] for g in ctrl_data["habited"]]
    ctrl_t1a_rows = score_cohort_tuples(ctrl_t1a_tuples)
    for i, r in enumerate(ctrl_t1a_rows):
        r["index"] = i
        r["gridId"] = ctrl_data["habited"][i]["gridId"]
        r["lat"] = ctrl_data["habited"][i]["lat"]
        r["lon"] = ctrl_data["habited"][i]["lon"]

    ctrl_t1b_tuples = [g["indices"] for g in ctrl_data["rural"]]
    ctrl_t1b_rows = score_cohort_tuples(ctrl_t1b_tuples)
    for i, r in enumerate(ctrl_t1b_rows):
        r["index"] = i
        r["gridId"] = ctrl_data["rural"][i]["gridId"]
        r["lat"] = ctrl_data["rural"][i]["lat"]
        r["lon"] = ctrl_data["rural"][i]["lon"]
    print(f"  Controls scored in {time.time() - t4:.1f}s")

    # Step 5: Live JS FourWordsCodec verification
    print("Step 5/5: Live-verifying all 4,000 tuples via JS FourWordsCodec...")
    v_top = verify_with_js_codec([r["indices"] for r in top_1000], expected_tier=1)
    v_ctrl = verify_with_js_codec(ctrl_t1a_tuples, expected_tier=1)
    v_rural = verify_with_js_codec(ctrl_t1b_tuples, expected_tier=2)
    v_bot = verify_with_js_codec([r["indices"] for r in bot_1000], expected_tier=1)

    ctrl_sorted = sorted(ctrl_t1a_rows, key=lambda r: r["totalLp"])
    report = {
        "version": "v0.2-habited-sentence-and-imagery-benchmark",
        "model": "gpt2",
        "createdAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsedSeconds": round(time.time() - t0, 1),
        "verification": {
            "top1000": v_top,
            "control1000": v_ctrl,
            "ruralControl1000": v_rural,
            "bottom1000": v_bot,
        },
        "summary": {
            "top1000": summarize_neural(top_1000),
            "control1000": summarize_neural(ctrl_t1a_rows),
            "ruralControl1000": summarize_neural(ctrl_t1b_rows),
            "bottom1000": summarize_neural(bot_1000),
        },
        "controlBest20": ctrl_sorted[-20:][::-1],
        "controlWorst20": ctrl_sorted[:20],
        "top1000": top_1000,
        "bottom1000": bot_1000,
        "control1000": ctrl_t1a_rows,
        "ruralControl1000": ctrl_t1b_rows,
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

    print(f"\n=== v0.2 SENTENCE-NESS & VISUAL IMAGERY BENCHMARK (GPT-2 EXACT, {time.time()-t0:.1f}s) ===")
    for label, key in [
        ("Top 1,000 (Tier 1A)", "top1000"),
        ("Control 1,000 (Tier 1A)", "control1000"),
        ("Rural Ctrl 1k (Tier 1B)", "ruralControl1000"),
        ("Bottom 1,000 (Tier 1A)", "bottom1000"),
    ]:
        s = report["summary"][key]
        print(
            f"  {label:24s} | logP={s['totalLpMean']:7.2f} (med {s['totalLpMedian']:7.2f}) | "
            f"medPPL={s['medianPpl']:7.1f} | visualLogP={s['visualLpMean']:7.2f} (visPPL={s['visualMedianPpl']:6.1f})"
        )

    print("\n--- Top 15 Tier 1A Sentences (Verified v0.2) ---")
    for r in top_1000[:15]:
        print(f"  #{r['rank']:4d} T{r['indices']['template']} lp={r['totalLp']:6.2f} vis={r['visualLp']:6.2f}  {r['phrase']}")

    print("\n--- Control 1,000 (Tier 1A Populated): Best 10 vs Worst 10 Actual 4m Squares ---")
    print("  [Best 10]")
    for r in report["controlBest20"][:10]:
        print(f"    T{r['indices']['template']} lp={r['totalLp']:6.2f} vis={r['visualLp']:6.2f}  {r['phrase']:36s} ({r['lat']:+.3f}, {r['lon']:+.3f})")
    print("  [Worst 10]")
    for r in report["controlWorst20"][:10]:
        print(f"    T{r['indices']['template']} lp={r['totalLp']:6.2f} vis={r['visualLp']:6.2f}  {r['phrase']:36s} ({r['lat']:+.3f}, {r['lon']:+.3f})")

    print("\n--- Bottom 15 Tier 1A Sentences (Verified Tier 1A Floor!) ---")
    for r in bot_1000[:15]:
        print(f"  #{r['rank']:4d} T{r['indices']['template']} lp={r['totalLp']:6.2f} vis={r['visualLp']:6.2f}  {r['phrase']}")


if __name__ == "__main__":
    main()
