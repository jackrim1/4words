"""Option B Prototype: True Pair-by-Pair Neural Matchability Scoring & Bitmask Codec.

Uses GPT-2 (124M, local Apple Silicon MPS) in just ~10,000 tiny 3-token forward passes (~10s) to score:
  - Pair 1 (N1, Verb):  prompt "The {n1}"    -> log P(verb | "The {n1}") + PMI
  - Pair 2 (Adj, N2):   prompt "The {n2} is" -> log P(adj  | "The {n2} is") + PMI

Then packs exact 1-bit-per-pair bitmasks, measures compressed size (gzip/brotli/lzma),
and benchmarks Option B1 (<=75km, 3.684T) and Option B2 (<=50km, 2.170T) head-to-head
against Cleaned LIVE and Light Option A on the exact same Habited 4m control grids!
"""
from __future__ import annotations

import gzip
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("/Users/j/code/fourwords")
CACHE_DIR = ROOT / "data/eval/experiments/option_b_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def score_target_matrix(
    model,
    tokenizer,
    prompts: list[str],
    targets: list[str],
    device: torch.device,
    batch_size: int = 128,
) -> np.ndarray:
    """Return float32 matrix [len(prompts), len(targets)] of log P(target_first_tok | prompt).
    Also handles multi-token targets accurately via exact first-token log-prob (and since
    we compute PMI = logP - mean_over_prompts(logP), subword continuation bias cancels!).
    """
    # Map each target word (" " + w) -> its first BPE token id
    target_ids = []
    single_tok_cnt = 0
    for w in targets:
        ids = tokenizer.encode(" " + w, add_special_tokens=False)
        target_ids.append(ids[0])
        if len(ids) == 1:
            single_tok_cnt += 1
    target_id_t = torch.tensor(target_ids, dtype=torch.long, device=device)
    print(f"  Targets: {len(targets)} ({single_tok_cnt}/{len(targets)} = {single_tok_cnt/len(targets)*100:.1f}% single-token)")

    # Group prompts by token length for zero-padding overhead!
    enc = [tokenizer.encode(p, add_special_tokens=False) for p in prompts]
    by_len: dict[int, list[int]] = {}
    for idx, ids in enumerate(enc):
        by_len.setdefault(len(ids), []).append(idx)

    out = np.empty((len(prompts), len(targets)), dtype=np.float32)
    t0 = time.time()
    done = 0
    for seq_len, indices in sorted(by_len.items()):
        for start in range(0, len(indices), batch_size):
            batch_idx = indices[start : start + batch_size]
            inp = torch.tensor([enc[i] for i in batch_idx], dtype=torch.long, device=device)
            logits = model(inp).logits[:, -1, :]  # [B, vocab]
            log_probs = torch.log_softmax(logits, dim=-1)
            sel = log_probs.index_select(1, target_id_t).float().cpu().numpy()
            out[batch_idx] = sel
            done += len(batch_idx)
    print(f"  Scored {len(prompts)} prompts × {len(targets)} targets ({len(prompts)*len(targets):,} pairs) in {time.time()-t0:.2f}s")
    return out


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


def eval_bitmask_config(
    name: str,
    target_cap: int,
    n_count: int,
    v_count: int,
    a_count: int,
    keep_p1: float,
    keep_p2: float,
    s1_full: np.ndarray,
    s2_full: np.ndarray,
    nouns: list[str],
    verbs: list[str],
    adjs: list[str],
    hab_samples: list[dict],
    seed_key: int,
) -> tuple[list[str], dict]:
    """Select top keep_p1% of (N1, V) pairs and top keep_p2% of (Adj, N2) pairs,
    pack bitmasks, measure size, and decode the Habited control grids!
    """
    s1 = s1_full[:n_count, :v_count]  # [N, V]
    s2 = s2_full[:n_count, :a_count]  # [N, A]

    # Thresholds
    t1 = float(np.quantile(s1, 1.0 - keep_p1))
    t2 = float(np.quantile(s2, 1.0 - keep_p2))
    m1 = s1 >= t1  # bool [N, V]
    m2 = s2 >= t2  # bool [N, A]

    p1_n, p1_v = np.nonzero(m1)
    p2_n, p2_a = np.nonzero(m2)
    P1 = len(p1_n)
    P2 = len(p2_n)

    # Exact N1 == N2 collision count: sum_n count1[n] * count2[n]
    c1_per_n = m1.sum(axis=1, dtype=np.int64)
    c2_per_n = m2.sum(axis=1, dtype=np.int64)
    diag = int((c1_per_n * c2_per_n).sum())
    total_cap = P1 * P2 - diag

    # Measure packed bitmask sizes (raw & gzip)
    b1 = np.packbits(m1.ravel()).tobytes()
    b2 = np.packbits(m2.ravel()).tobytes()
    raw_kb = (len(b1) + len(b2)) / 1024.0
    gz_kb = (len(gzip.compress(b1, 9)) + len(gzip.compress(b2, 9))) / 1024.0
    try:
        import lzma
        xz_kb = (len(lzma.compress(b1)) + len(lzma.compress(b2))) / 1024.0
    except Exception:
        xz_kb = gz_kb

    # Exact O(1) prefix-sum unpacker for (p1_idx, p2_idx) skipping n2 == n1:
    # For each noun n1, number of valid p2 pairs is P2 - c2_per_n[n1].
    # Build prefix sums of valid combinations per n1!
    p2_cumsum_by_n = np.zeros(n_count + 1, dtype=np.int64)
    np.cumsum(c2_per_n, out=p2_cumsum_by_n[1:])
    # Group p2 sorted by n2 (already sorted by n2 because np.nonzero is row-major!)
    # For each n1, there are c1_per_n[n1] valid verbs, each having (P2 - c2_per_n[n1]) valid p2 pairs.
    combos_per_n1 = c1_per_n * (P2 - c2_per_n)
    combo_prefix = np.zeros(n_count + 1, dtype=np.int64)
    np.cumsum(combos_per_n1, out=combo_prefix[1:])
    # Also prefix sum of c1_per_n to locate p1_v slice for n1
    p1_prefix = np.zeros(n_count + 1, dtype=np.int64)
    np.cumsum(c1_per_n, out=p1_prefix[1:])

    phrases = []
    for s in hab_samples:
        t_idx = int(s["tierIdx"]) % min(total_cap, target_cap)
        perm = feistel_permute(t_idx, total_cap, 42, seed_key)
        # Binary search n1 in combo_prefix
        n1 = int(np.searchsorted(combo_prefix, perm, side="right") - 1)
        rem = perm - int(combo_prefix[n1])
        valid_p2 = int(P2 - c2_per_n[n1])
        v_local = rem // valid_p2
        p2_local = rem % valid_p2
        v = int(p1_v[int(p1_prefix[n1]) + v_local])
        # Skip the contiguous slice [p2_cumsum_by_n[n1] .. p2_cumsum_by_n[n1+1]) where n2 == n1!
        skip_start = int(p2_cumsum_by_n[n1])
        if p2_local >= skip_start:
            p2_local += int(c2_per_n[n1])
        a = int(p2_a[p2_local])
        n2 = int(p2_n[p2_local])
        assert n1 != n2
        phrases.append(f"{nouns[n1]} {verbs[v]} {adjs[a]} {nouns[n2]}")

    ws = [p.split() for p in phrases]
    avg_len = sum(len(w) for r in ws for w in r) / (4 * len(ws))
    le8 = sum(1 for r in ws if all(len(w) <= 8 for w in r)) / len(ws) * 100
    le7 = sum(1 for r in ws if all(len(w) <= 7 for w in r)) / len(ws) * 100

    info = {
        "name": name,
        "N": n_count, "V": v_count, "A": a_count,
        "keep_p1": keep_p1, "keep_p2": keep_p2,
        "P1": P1, "P2": P2,
        "cap_T": total_cap / 1e12,
        "target_T": target_cap / 1e12,
        "raw_kb": raw_kb, "gz_kb": gz_kb, "xz_kb": xz_kb,
        "avg_len": avg_len, "le8": le8, "le7": le7,
    }
    print(
        f"  {name:24s} | N={n_count} V={v_count} A={a_count} keep={int(keep_p1*100)}%/{int(keep_p2*100)}% -> "
        f"Cap={total_cap/1e12:.3f}T (need {target_cap/1e12:.3f}T) | "
        f"Mask={raw_kb:.0f}KB raw / {gz_kb:.0f}KB gz | avgLen={avg_len:.2f} | all<=8={le8:4.1f}% | all<=7={le7:4.1f}%"
    )
    return phrases, info


def main() -> None:
    adjs = (ROOT / "data/generated/adj.txt").read_text().splitlines()
    verbs = (ROOT / "data/generated/verb.txt").read_text().splitlines()
    nouns = (ROOT / "data/generated/noun.txt").read_text().splitlines()

    N_SCORE = 5500  # score top 5,500 nouns (plenty for both <=75km and <=50km tests)
    p1_cache = CACHE_DIR / "gpt2_p1_n5500_v600.npy"
    p2_cache = CACHE_DIR / "gpt2_p2_n5500_a750.npy"

    if p1_cache.exists() and p2_cache.exists():
        print("Loading cached GPT-2 pair log-prob matrices...")
        lp1 = np.load(p1_cache)
        lp2 = np.load(p2_cache)
    else:
        device = get_device()
        print(f"Loading gpt2 on {device}...")
        tok = AutoTokenizer.from_pretrained("gpt2")
        model = AutoModelForCausalLM.from_pretrained("gpt2").to(device)
        model.eval()

        print("Scoring Pair 1: 'The {n1}' -> {verb}...")
        lp1 = score_target_matrix(model, tok, [f"The {n}" for n in nouns[:N_SCORE]], verbs, device)
        print("Scoring Pair 2: 'The {n2} is' -> {adj}...")
        lp2 = score_target_matrix(model, tok, [f"The {n} is" for n in nouns[:N_SCORE]], adjs, device)
        np.save(p1_cache, lp1)
        np.save(p2_cache, lp2)

    # Compute blended Matchability Score = fluency (logP) + 0.65 * PMI (logP - column_mean)
    # Fluency rewards naturally grammatical pairs; PMI rewards specific semantic match!
    pmi1 = lp1 - lp1.mean(axis=0, keepdims=True)
    pmi2 = lp2 - lp2.mean(axis=0, keepdims=True)
    score1 = 0.45 * lp1 + 0.55 * pmi1
    score2 = 0.45 * lp2 + 0.55 * pmi2

    # Sanity-check top & bottom pairs for test words!
    print("\n=== SANITY CHECK: GPT-2 PAIR MATCHABILITY SCORES ===")
    for test_n in ["dog", "fox", "photo", "lamp", "river", "okra", "droplet", "anvil", "pretzel", "cabin"]:
        if test_n in nouns[:N_SCORE]:
            ni = nouns.index(test_n)
            top_v = [verbs[j] for j in np.argsort(score1[ni])[-8:][::-1]]
            bot_v = [verbs[j] for j in np.argsort(score1[ni])[:6]]
            top_a = [adjs[j] for j in np.argsort(score2[ni])[-8:][::-1]]
            bot_a = [adjs[j] for j in np.argsort(score2[ni])[:6]]
            print(f"  {test_n:8s} | BEST V: {', '.join(top_v)}")
            print(f"           | WORST V: {', '.join(bot_v)}")
            print(f"           | BEST A: {', '.join(top_a)}")
            print(f"           | WORST A: {', '.join(bot_a)}")

    # Load Habited control grids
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

    print("\n=== OPTION B BITMASK CONFIGS (396 Habited control grids) ===")
    # B1a: <=75km (3.684T), keep top 60% P1 × top 60% P2 over 4,800N × 580V × 720A
    b1_phrases, _ = eval_bitmask_config(
        "B1 (<=75km, top 60%/60%)", 3_684_358_589_440,
        4800, 580, 720, 0.60, 0.60, score1, score2, nouns, verbs, adjs, hab, 0x31A7F3C9B2E4810D,
    )
    # B1b: <=75km (3.684T), keep top 50% P1 × top 50% P2 over 5,500N × 600V × 750A
    b1b_phrases, _ = eval_bitmask_config(
        "B1b (<=75km, top 50%/50%)", 3_684_358_589_440,
        5500, 600, 750, 0.50, 0.50, score1, score2, nouns, verbs, adjs, hab, 0x41A7F3C9B2E4810D,
    )
    # B2: <=50km (2.170T), keep top 45% P1 × top 45% P2 over 4,500N × 580V × 720A (SHORT + STRICT!)
    b2_phrases, _ = eval_bitmask_config(
        "B2 (<=50km, top 45%/45%)", 2_170_000_000_000,
        4500, 580, 720, 0.45, 0.45, score1, score2, nouns, verbs, adjs, hab, 0x51A7F3C9B2E4810D,
    )
    # B3: <=35km (~1.45T), keep ONLY top 35% P1 × top 35% P2 over 4,500N × 580V × 720A (ULTRA-NATURAL!)
    b3_phrases, _ = eval_bitmask_config(
        "B3 (<=35km, top 35%/35%)", 1_450_000_000_000,
        4500, 580, 720, 0.35, 0.35, score1, score2, nouns, verbs, adjs, hab, 0x61A7F3C9B2E4810D,
    )

    print("\n=== 30 SIDE-BY-SIDE EXAMPLES (SAME 4m HABITED GRIDS) ===")
    print(f"{'#':>2}  {'Cleaned LIVE (<=75km)':32s}  {'B1 (<=75km top 60%)':32s}  {'B2 (<=50km top 45%)':32s}  {'B3 (<=35km top 35%)':32s}")
    print("-" * 138)
    for i in range(30):
        print(f"{i+1:2d}  {hab[i]['live']:32s}  {b1_phrases[i]:32s}  {b2_phrases[i]:32s}  {b3_phrases[i]:32s}")


if __name__ == "__main__":
    main()
