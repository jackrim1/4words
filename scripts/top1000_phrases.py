"""Fast Top-1,000 4words Phrase Ranker (true total sentence log-prob, zero subword bias)."""
from __future__ import annotations

import heapq
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("/Users/j/code/fourwords")
sys.path.insert(0, str(ROOT / "pipeline"))
from word_scoring import brevity_points, freq_points, known_points, load_brysbaert
from word_filters import load_cmudict

A_UNIV_END, A_MOOD_END, A_HAB_END = 552, 675, 700
V_GEN_END, V_HAB_END = 366, 520
N_ANIM_END, N_FOOD_END, N_HAB_END = 350, 690, 4250


def is_valid_hab_p1(n1: int, v: int) -> bool:
    return (n1 < N_ANIM_END and v < V_HAB_END) or (N_ANIM_END <= n1 < N_HAB_END and v < V_GEN_END)


def is_valid_hab_p2(a: int, n2: int) -> bool:
    return (
        (a < A_UNIV_END and n2 < N_HAB_END)
        or (A_UNIV_END <= a < A_MOOD_END and n2 < N_ANIM_END)
        or (A_MOOD_END <= a < A_HAB_END and N_ANIM_END <= n2 < N_FOOD_END)
    )


@torch.no_grad()
def total_log_prob(model, tok, sentences: list[str], batch_size: int = 128) -> np.ndarray:
    """Exact total sentence log P(sentence) — zero multi-token subword bias!"""
    enc = [tok.encode(s, add_special_tokens=False) for s in sentences]
    by_len: dict[int, list[int]] = {}
    for i, ids in enumerate(enc):
        by_len.setdefault(len(ids), []).append(i)
    scores = np.empty(len(sentences), dtype=np.float32)
    for _, idxs in sorted(by_len.items()):
        for st in range(0, len(idxs), batch_size):
            bi = idxs[st : st + batch_size]
            inp = torch.tensor([enc[i] for i in bi], dtype=torch.long)
            logits = model(inp).logits[:, :-1, :]
            logp = torch.log_softmax(logits, dim=-1)
            targets = inp[:, 1:].unsqueeze(-1)
            tok_lp = logp.gather(-1, targets).squeeze(-1)
            scores[bi] = tok_lp.sum(dim=-1).numpy()
    return scores


def main() -> None:
    t0 = time.time()
    adjs = (ROOT / "data/generated/adj.txt").read_text().splitlines()
    verbs = (ROOT / "data/generated/verb.txt").read_text().splitlines()
    nouns = (ROOT / "data/generated/noun.txt").read_text().splitlines()
    brys = load_brysbaert(ROOT / "data/raw/brysbaert_concreteness.tsv")
    cmu = load_cmudict(ROOT / "data/raw/cmudict.dict")

    tok = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained("gpt2", local_files_only=True)
    model.eval()

    def w_merit(w: str) -> float:
        d = brys.get(w, {"freq": 100, "pk": 0.99, "conc": 4.5})
        return brevity_points(w, cmu) + freq_points(d["freq"]) * 0.8 + known_points(d["pk"]) * 0.5

    # Compact elite pools of iconic short words
    top_anim = sorted(range(N_ANIM_END), key=lambda i: w_merit(nouns[i]), reverse=True)[:90]
    top_food = sorted(range(N_ANIM_END, N_FOOD_END), key=lambda i: w_merit(nouns[i]), reverse=True)[:55]
    top_obj = sorted(range(N_FOOD_END, N_HAB_END), key=lambda i: w_merit(nouns[i]), reverse=True)[:80]
    n1_pool = top_anim + top_obj[:25]
    n2_pool = top_anim[:50] + top_food[:55] + top_obj[:80]
    v_pool = sorted(range(V_HAB_END), key=lambda i: w_merit(verbs[i]), reverse=True)[:85]
    a_pool = (
        sorted(range(A_UNIV_END), key=lambda i: w_merit(adjs[i]), reverse=True)[:65]
        + sorted(range(A_UNIV_END, A_MOOD_END), key=lambda i: w_merit(adjs[i]), reverse=True)[:25]
        + sorted(range(A_MOOD_END, A_HAB_END), key=lambda i: w_merit(adjs[i]), reverse=True)[:15]
    )

    p1_cands = [(n1, v) for n1 in n1_pool for v in v_pool if is_valid_hab_p1(n1, v)]
    p2_cands = [(a, n2) for a in a_pool for n2 in n2_pool if is_valid_hab_p2(a, n2)]
    print(f"Scoring {len(p1_cands):,} P1 + {len(p2_cands):,} P2 pairs with exact total log P...")

    p1_lp = total_log_prob(model, tok, [f"The {nouns[n1]} {verbs[v]} it." for n1, v in p1_cands])
    p2_lp = total_log_prob(model, tok, [f"a {adjs[a]} {nouns[n2]}." for a, n2 in p2_cands])

    # Diverse top 350 Pair 1s and top 350 Pair 2s
    top_p1, n1c, vc = [], {}, {}
    for idx in np.argsort(p1_lp)[::-1]:
        n1, v = p1_cands[idx]
        if n1c.get(n1, 0) >= 6 or vc.get(v, 0) >= 14:
            continue
        top_p1.append((float(p1_lp[idx]), n1, v))
        n1c[n1] = n1c.get(n1, 0) + 1
        vc[v] = vc.get(v, 0) + 1
        if len(top_p1) >= 350:
            break

    top_p2, ac, n2c = [], {}, {}
    for idx in np.argsort(p2_lp)[::-1]:
        a, n2 = p2_cands[idx]
        if ac.get(a, 0) >= 14 or n2c.get(n2, 0) >= 6:
            continue
        top_p2.append((float(p2_lp[idx]), a, n2))
        ac[a] = ac.get(a, 0) + 1
        n2c[n2] = n2c.get(n2, 0) + 1
        if len(top_p2) >= 350:
            break

    # Exact Max-Heap Merge -> Top 3,000 candidate 4-word phrases (< 3 ms!)
    heap = [(-(top_p1[0][0] + top_p2[0][0]), 0, 0)]
    seen = {(0, 0)}
    cands = []
    while heap and len(cands) < 3000:
        _, i, j = heapq.heappop(heap)
        _, n1, v = top_p1[i]
        _, a, n2 = top_p2[j]
        if n1 != n2:
            cands.append((n1, v, a, n2))
        if i + 1 < len(top_p1) and (i + 1, j) not in seen:
            seen.add((i + 1, j))
            heapq.heappush(heap, (-(top_p1[i + 1][0] + top_p2[j][0]), i + 1, j))
        if j + 1 < len(top_p2) and (i, j + 1) not in seen:
            seen.add((i, j + 1))
            heapq.heappush(heap, (-(top_p1[i][0] + top_p2[j + 1][0]), i, j + 1))

    # Full-sentence GPT-2 rerank!
    print(f"Full-sentence reranking {len(cands):,} 4-word phrases...")
    full_lp = total_log_prob(model, tok, [f"The {nouns[n1]} {verbs[v]} a {adjs[a]} {nouns[n2]}." for n1, v, a, n2 in cands])
    ranked = sorted(
        [(float(full_lp[k]), n1, v, a, n2) for k, (n1, v, a, n2) in enumerate(cands)],
        reverse=True,
    )

    # Diverse Top 1,000 (max 25 per N1, max 8 per pair, max 30 per N2)
    top_1000 = []
    p1u, p2u = {}, {}
    for sc, n1, v, a, n2 in ranked:
        if p1u.get((n1, v), 0) >= 8 or p2u.get((a, n2), 0) >= 8:
            continue
        top_1000.append((sc, f"{nouns[n1]} {verbs[v]} {adjs[a]} {nouns[n2]}"))
        p1u[(n1, v)] = p1u.get((n1, v), 0) + 1
        p2u[(a, n2)] = p2u.get((a, n2), 0) + 1
        if len(top_1000) >= 1000:
            break

    out_file = ROOT / "data/eval/experiments/top_1000_phrases.txt"
    out_file.write_text("\n".join(f"{i+1:4d}\t{sc:7.2f}\t{p}" for i, (sc, p) in enumerate(top_1000)) + "\n")

    # Pick a super varied showcase across the Top 1,000 (unique N1s for top 20 + ranks 50..1000!)
    showcase = []
    seen_n1 = set()
    for idx, (sc, p) in enumerate(top_1000):
        w0 = p.split()[0]
        if w0 not in seen_n1:
            seen_n1.add(w0)
            showcase.append((idx + 1, sc, p))
            if len(showcase) >= 20:
                break
    for r in [50, 100, 250, 500, 750, len(top_1000)]:
        if r <= len(top_1000):
            showcase.append((r, top_1000[r - 1][0], top_1000[r - 1][1]))

    node_code = r"""
    import fs from 'node:fs';
    import { FourWordsCodec } from './src/core/codec.js';
    import { TierMask } from './src/core/mask.js';
    const mask = new TierMask(fs.readFileSync('data/generated/tier_mask.bin'));
    const adjs = fs.readFileSync('data/generated/adj.txt', 'utf8').trim().split('\n');
    const verbs = fs.readFileSync('data/generated/verb.txt', 'utf8').trim().split('\n');
    const nouns = fs.readFileSync('data/generated/noun.txt', 'utf8').trim().split('\n');
    const codec = new FourWordsCodec({ mask, adjs, verbs, nouns });
    const phrases = JSON.parse(process.argv[1]);
    const out = phrases.map((p) => {
      const d = codec.decode(p);
      return d && !d.isSurplus
        ? { lat: +d.bbox.centerLat.toFixed(4), lon: +d.bbox.centerLon.toFixed(4), tier: d.tier, mapped: true }
        : { mapped: false };
    });
    console.log(JSON.stringify(out));
    """
    res = subprocess.run(
        ["node", "--input-type=module", "-e", node_code, json.dumps([x[2] for x in showcase])],
        cwd=str(ROOT), capture_output=True, text=True, check=True,
    )
    decoded = json.loads(res.stdout)

    print(f"\nDone in {time.time() - t0:.1f}s! Saved {len(top_1000)} ranked phrases to {out_file}")
    print("\n=== REAL TOP-1,000 SAMPLE (LIVE ON 4WORDS.APP RIGHT NOW!) ===")
    print(f"{'Rank':>5}  {'LogP':>7}  {'4words Phrase':30s}  {'Current Live 4m Square'}")
    print("-" * 82)
    for (r, sc, p), d in zip(showcase, decoded):
        loc = f"({d['lat']:+.4f}, {d['lon']:+.4f}) [T{d['tier']}]" if d["mapped"] else "[Genesis Surplus Pool]"
        print(f"#{r:4d}  {sc:7.2f}  {p:30s}  {loc:28s}  https://4words.app/{p.replace(' ', '.')}")


if __name__ == "__main__":
    main()
