"""Build Precomputed 4-Bit (0..15) Neural + Mental Imagery Pair-Score Tables (`data/generated/neural_tables.bin`, FWPK v2).

v0.3 Architecture — 4 Tiers × 5 Adverb-Free Storybook Templates:
  - Template 1 (SVO-ObjAdj)  : N1 + V + Adj + N2         (e.g. fox · found · warm · cabin)
  - Template 2 (SubjAdj-SVO) : Adj + N1 + V + N2         (e.g. golden · owl · watched · harbor)
  - Template 3 (Royal-Intr)  : Adj1 + Adj2 + N + V_intr  (e.g. warm · amber · candle · glowed)
  - Template 4 (Spatial-L)   : Adj + N1 + Prep + N2      (e.g. copper · lantern · under · bridge)
  - Template 5 (Spatial-R)   : N1 + Prep + Adj + N2      (e.g. otter · beside · mossy · pond)

6 shared pair matrices over the scored core (N_CORE=5200, V_CORE=440, A_CORE=440, VI=180, PREP=26):
  1. Q_nv  [5200 x 440]  Subject N1 -> Verb V
  2. Q_vn  [440  x 5200] Verb V -> Object N2
  3. Q_an  [440  x 5200] Adjective A -> Noun N
  4. Q_nvi [5200 x 180]  Noun N -> Intransitive Verb Vi
  5. Q_n1p [5200 x 26]   Noun N1 -> Spatial Preposition Prep
  6. Q_pn2 [26   x 5200] Spatial Preposition Prep -> Noun N2

4-Bit Tier-Gated Score Invariant (0..15 per pair, sum S = q1 + q2 + q3 in [3..45]):
  - 0      : Hard forbidden (semantic clash, stem echo, or worst GPT-2 outliers)
  - 1..2   : Tier 3 Rural-grade entries (N in [3600..5200), V in [380..440), etc.)
  - 3..5   : Tier 2 Global-Urban-grade entries (N in [2050..3600), inanimate N1+V_PHYS, V in [270..380), non-Prime Adj/Vi)
  - 6..15  : Tier 1 Ultra-Prime Storybook entries ONLY (N < 2050, N1 < 405 agents for T1/T2, V < 270, Prime Adj, Vi < 150)

Because EVERY non-Prime entry is strictly capped at <= 5, ANY tuple containing a non-Prime word
(or an inanimate verb subject!) has max sum <= 15 + 15 + 5 = 35. With t1_thresh[tmpl] >= 36,
it is MATHEMATICALLY IMPOSSIBLE for non-Prime nouns, weak verbs, clunky adjectives, adverbs,
or inanimate verb subjects to EVER appear in Tier 1 (Prime Populated, 83.3B cells)!

Exact Binary Format (`FWPK` v2, little-endian, 216-byte header + nibble-packed payload):
  - Header (216 bytes):
      magic          4s     b"FWPK"
      version        u32    2
      n_core         u32    5200
      n_total        u32    8600
      a_r1           u32    220
      a_core         u32    440
      a_total        u32    600
      v_phys         u32    100
      v_core         u32    440
      v_total        u32    600
      vi_cnt         u32    180
      prep_cnt       u32    26
      t1_thresh[5]   5x u8  (>= 36; exact Tier 1 thresholds for T1..T5)
      t2_thresh[5]   5x u8  (exact Tier 2 thresholds for T1..T5)
      t3_thresh[5]   5x u8  (exact Tier 3 thresholds for T1..T5, default 3)
      pad            1x u8
      tier_caps[4]   4x u64 (exact Tier 1, Tier 2, Tier 3, Tier 4 total phrase capacities)
      tmpl_t1_caps   5x u64 (exact Tier 1 capacity per template T1..T5)
      tmpl_t2_caps   5x u64 (exact Tier 2 capacity per template T1..T5)
      tmpl_t3_caps   5x u64 (exact Tier 3 capacity per template T1..T5)
  - Payload (2 nibbles/byte, low nibble = even idx, high nibble = odd idx):
      Q_nv, Q_vn, Q_an, Q_nvi, Q_n1p, Q_pn2
"""
from __future__ import annotations

import csv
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
    A_R1_MOOD_PRIME,
    A_R1_MOOD_T2,
    A_R1_UNIV_COUNT,
    A_R1_UNIV_PRIME,
    A_R1_UNIV_T2,
    A_R2_TASTE_COUNT,
    A_R2_TASTE_PRIME,
    A_R2_TASTE_T2,
    A_R2_UNIV_COUNT,
    A_R2_UNIV_PRIME,
    A_R2_UNIV_T2,
    A_TOTAL_COUNT,
    N_AGENT_END,
    N_ANIM_COUNT,
    N_FOOD_END,
    N_T1_PRIME,
    N_T2_URBAN,
    N_T3_RURAL,
    N_TOTAL_COUNT,
    PREP_COUNT,
    PREP_PRIME_COUNT,
    V_HAB_COUNT,
    V_PHYS_COUNT,
    V_PRIME_COUNT,
    V_TOTAL_COUNT,
    VI_COUNT,
    VI_PRIME_COUNT,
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

# Strictly culinary / eating verbs -> Food/Plant N2 [N_AGENT_END..N_FOOD_END) ONLY!
STRICT_FOOD_OBJECT_VERBS = frozenset({
    "ate", "drank", "tasted", "munched", "nibbled", "sipped", "chewed",
    "baked", "cooked", "fried", "grilled", "roasted", "stewed", "poached",
    "braised", "simmered", "boiled", "steamed", "peeled", "kneaded",
    "buttered", "salted", "spiced", "sweetened", "peppered", "sugared",
    "brewed", "grated", "whisked", "sifted", "marinated", "seasoned",
    "basted", "diced", "minced", "mashed", "pureed", "pickled", "toasted",
    "frosted", "glazed", "broiled", "sauteed", "charred", "devoured",
    "overcooked",
})

# Non-strict food-adjacent verbs that ALSO take non-food concrete objects cleanly
# (e.g. poured water/tea, smelled flower, rinsed cup, drained bucket, bottled honey, mixed paint)
FOOD_FLEXIBLE_VERBS = frozenset({
    "poured", "spilled", "mixed", "smelled", "rinsed", "drained", "bottled",
    "sprinkled", "strained", "filtered", "scooped", "dipped", "dunked",
    "churned", "sliced", "chopped", "heated", "iced", "melted", "thawed",
    "froze", "warmed", "cooled", "chilled", "stirred",
})

# Strictly animate-only transitive verbs (forces/vehicles like chopper/ship/train CANNOT wag, wear, bake, ride, hug, etc.!)
ANIMATE_ONLY_TRANS_VERBS = frozenset({
    "wagged", "wore", "ate", "drank", "nibbled", "munched", "sipped", "tasted",
    "rode", "baked", "cooked", "fried", "grilled", "roasted", "stewed", "poached",
    "braised", "simmered", "boiled", "steamed", "peeled", "kneaded", "buttered",
    "salted", "spiced", "sweetened", "peppered", "sugared", "brewed", "grated",
    "whisked", "sifted", "marinated", "seasoned", "basted", "diced", "minced",
    "mashed", "pureed", "pickled", "toasted", "frosted", "glazed", "broiled",
    "knitted", "sewed", "stitched", "wove", "braided", "wrote", "jotted", "painted",
    "sketched", "hugged", "kissed", "sniffed", "licked", "scratched", "petted",
    "cuddled", "fed", "taught", "bought", "sold", "paid", "lent", "spent", "chewed",
    "plucked", "whispered", "sang", "read", "played", "strummed", "rowed", "paddled",
    "steered", "drove", "climbed", "caught", "threw", "tossed", "flung", "grabbed",
    "snatched", "clutched", "gripped", "handed", "traded", "swapped", "shared",
    "mailed", "packed", "unpacked", "wrapped", "unwrapped", "folded", "unfolded",
    "buttoned", "zipped", "laced", "tied", "untied", "knotted", "carved", "whittled",
    "forged", "hammered", "sawed", "sanded", "mended", "patched", "ironed",
    "arranged", "sorted", "tidied", "dusted", "mopped", "swept", "scrubbed",
    "washed", "rinsed", "dried", "brushed", "combed", "shaved", "trimmed",
    "planted", "watered", "weeded", "harvested", "mowed", "raked", "dug",
    "watched", "spotted", "noticed", "admired", "searched", "explored", "visited",
    "heard", "smelled", "knew", "loved", "liked", "feared", "hosed", "seated",
    "guarded", "protected", "rescued", "helped", "befriended", "greeted",
    "tracked", "stalked", "hunted", "captured", "trapped", "tamed", "trained",
    "found", "discovered", "invented", "designed", "crafted", "built", "rebuilt",
    "created", "made", "remade", "repaired", "fixed", "tuned", "measured", "weighed",
    "counted", "checked", "inspected", "studied", "examined", "solved", "chose",
    "picked", "selected", "collected", "gathered", "hoarded", "stashed", "hid",
    "buried", "unearthed", "borrowed", "stole", "kept", "saved", "stored", "stowed",
    "owned", "juggled", "balanced", "stacked", "piled",
    "opened", "closed", "locked", "unlocked", "sealed", "unsealed", "poured",
    "scooped", "stirred", "mixed", "blended", "squeezed",
    "snapped", "tore", "ripped", "cut", "sliced", "chopped", "poked", "tapped",
    "knocked", "signed", "stamped", "labeled", "tagged",
    "glued", "taped", "pinned", "clipped", "stapled", "bolted", "nailed", "screwed",
    "welded", "clamped", "mounted", "hung", "draped", "cloaked",
    "won", "earned", "claimed", "gained", "lost", "dropped", "forgot", "remembered",
    "sent", "brought", "delivered", "fetched", "returned", "gave", "offered",
})

# Non-storybook / clinical / human-occupation nouns excluded from Tier 1 Prime (stay in T2/T3)
PRIME_NOUN_EXCLUSIONS = frozenset({
    "orifice", "wiretap", "polymer", "jugular", "gallstone", "sonogram",
    "cataract", "marijuana", "uranium", "birthmark", "pockmark", "snakebite",
    "stretcher", "refinery", "nightstick", "headstone", "gravestone", "catacomb",
    "mincemeat", "turpentine", "detergent", "kerosene", "slime", "grease",
    "biker", "lifeguard", "lieutenant", "accountant", "ballplayer", "shortstop",
    "engraver", "quilter", "mariner", "wrecker", "driller", "roaster", "harvester",
    "flypaper", "mouthwash", "manicure", "pedicure", "eyeliner", "sunscreen",
    "hosiery", "sleepwear", "sportswear", "neckwear", "undershirt", "cookware",
    "flatware", "livestock", "workplace", "workroom", "workspace", "worksheet",
    "checklist", "spreadsheet", "material", "machinery", "subsoil", "triplet",
    "antennae", "piggy", "muppet", "karaoke", "pacifier", "microchip",
    "linoleum", "cornstarch", "horseradish", "applesauce", "mayonnaise",
    "cheeseburger", "hamburger", "bratwurst", "marmalade", "sledgehammer",
    "jackhammer", "screwdriver", "lawnmower", "dishwasher", "thermostat",
    "camcorder", "loudspeaker", "flashbulb", "barricade", "mannequin",
    "synagogue", "pizzeria", "barbershop", "boardroom", "warehouse", "showroom",
    "hatchery", "fishery", "boatyard", "dockyard", "farmyard", "churchyard",
    "alleyway", "entryway", "passageway", "waterway", "crosswalk", "crossroad",
    "cloverleaf", "floorboard", "headboard", "dartboard", "scorecard", "scoreboard",
    "yardstick", "broomstick", "chopstick", "matchbook", "scrapbook", "songbook",
    "pocketbook", "schoolbook", "newsprint", "newsstand", "tollbooth", "guardrail",
    "stoplight", "floodlight", "searchlight", "lightbulb", "timepiece", "mouthpiece",
    "nameplate", "breastplate", "tabletop", "tablecloth", "placemat", "drapery",
    "shrubbery", "greenery", "acre", "film", "liner", "panel", "label", "cube",
    "sphere", "octagon", "hexagon", "rectangle", "diner", "brunch", "lapel",
    "kiosk", "bunker", "ticket", "condo", "morsel", "droplet",
})

# Strictly inanimate-object verbs (prevents "fox.folded.bear" / "owl.wore.horse")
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
    "wrote", "jotted", "paved", "fenced", "bridged", "mowed", "raked",
})

# Animate-only intransitive verbs -> Animate N [0..N_ANIM_COUNT) ONLY!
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
    "sprawled", "clung", "shivered", "flushed", "strolled", "migrated", "chanted",
    "sat", "stood", "puffed",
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
    """Fast exact-continuation pair scoring [len(prompts), len(targets)]."""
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


def blend_fluency_colpmi(mat: np.ndarray, col_pmi_weight: float = 0.15) -> np.ndarray:
    """Blend raw neural fluency + gentle column-only PMI (never boosts obscure left-hand rows!)."""
    col_pmi = mat - mat.mean(axis=0, keepdims=True)
    return (1.0 - col_pmi_weight) * mat + col_pmi_weight * col_pmi


# Non-edible woody plants/flowers inside the Food/Plant slice (block from eating/cooking verbs like "ate")
NON_EDIBLE_PLANT_NOUNS = frozenset({
    "tree", "oak", "pine", "maple", "birch", "cedar", "willow", "palm", "elm",
    "spruce", "cypress", "redwood", "sequoia", "bonsai", "bamboo", "cactus",
    "fern", "moss", "ivy", "vine", "bush", "shrub", "hedge", "clover", "weed",
    "daisy", "rose", "tulip", "lily", "orchid", "lotus", "poppy", "iris",
    "violet", "pansy", "peony", "lilac", "jasmine", "lavender", "sunflower",
    "marigold", "daffodil", "dandelion", "buttercup", "blossom", "petal",
    "leaf", "branch", "twig", "trunk", "bark", "root", "stem", "stump",
    "log", "acorn", "pinecone", "seed", "sprout", "bouquet", "wreath",
    "lawn", "meadow", "grass", "hay", "straw", "reed", "moss", "lichen",
})


def quantize_tiered_4bit(
    score_mat: np.ndarray,
    allowed_mask: np.ndarray,
    prime_mask: np.ndarray,
    t2_mask: np.ndarray,
    *,
    drop_frac_prime: float = 0.05,
    drop_frac_rest: float = 0.08,
) -> np.ndarray:
    """Quantize into strict 4-bit tiered bands [0..15]:
      - Forbidden                     -> 0
      - Prime eligible (prime_mask)   -> 8..15 (8 precision GPT-2 levels; bottom drop_frac_prime -> 0)
      - T2 eligible (t2_mask & ~prime)-> 2..3  (max sum with 2x15 = 33 -> NEVER reaches Tier 1 S >= 34!)
      - T3 Rural remainder            -> 1     (max sum with 2x15 = 31 -> NEVER reaches Tier 1!)
    """
    q = np.zeros(score_mat.shape, dtype=np.uint8)

    # 1. Prime slice -> {0} U {9..15} (7 precision GPT-2 levels; mean 3-sum = 36 -> S >= 34 strictly Prime-only!)
    pm = allowed_mask & prime_mask
    if pm.any():
        vals = score_mat[pm]
        probs = np.linspace(drop_frac_prime, 0.93, 7)
        edges = np.quantile(vals, probs)
        dig = np.digitize(score_mat[pm], edges).astype(np.uint8)  # 0..7
        mapped = np.where(dig == 0, 0, dig + 8).astype(np.uint8)  # 0 or 9..15
        q[pm] = mapped

    # 2. T2 slice (allowed & t2_mask & ~prime_mask) -> {0} U {2..3}
    m2 = allowed_mask & t2_mask & (~prime_mask)
    if m2.any():
        vals = score_mat[m2]
        edges = np.quantile(vals, [drop_frac_rest, drop_frac_rest + (1.0 - drop_frac_rest) * 0.55])
        dig = np.digitize(score_mat[m2], edges).astype(np.uint8)  # 0..2
        mapped = np.where(dig == 0, 0, dig + 1).astype(np.uint8)  # 0 or 2..3
        q[m2] = mapped

    # 3. T3 Rural remainder (allowed & ~t2_mask & ~prime_mask) -> {0} U {1}
    m3 = allowed_mask & (~t2_mask) & (~prime_mask)
    if m3.any():
        vals = score_mat[m3]
        edge = float(np.quantile(vals, drop_frac_rest))
        q[m3] = (score_mat[m3] >= edge).astype(np.uint8)

    return q


def pack_nibbles(arr: np.ndarray) -> bytes:
    flat = np.ascontiguousarray(arr.ravel(), dtype=np.uint8)
    if flat.size % 2 == 1:
        flat = np.concatenate([flat, np.zeros(1, dtype=np.uint8)])
    packed = (flat[0::2] & 0x0F) | ((flat[1::2] & 0x0F) << 4)
    return packed.tobytes()


# ---------------------------------------------------------------------------
# Exact 4-Bit (0..15) DP Score-Histogram Counters (MUST match src/core/packer.js bit-for-bit!)
# Returns exact count[S] for S in 0..45 (with all 3 pair scores > 0) for each template!
# ---------------------------------------------------------------------------
def hist_t1_svo_objadj(q_nv: np.ndarray, q_vn: np.ndarray, q_an: np.ndarray) -> np.ndarray:
    """Exact score histogram for T1: (n1, v, a, n2) with n1 != n2, q1,q2,q3 > 0."""
    N, V = q_nv.shape
    hist = np.zeros(46, dtype=np.int64)

    S_v = np.zeros((V, 16), dtype=np.int64)
    for s in range(1, 16):
        S_v[:, s] = (q_nv == s).sum(axis=0)

    A_n2 = np.zeros((N, 16), dtype=np.int64)
    for s in range(1, 16):
        A_n2[:, s] = (q_an == s).sum(axis=0)

    for v in range(V):
        s2_vec = q_vn[v]  # [N]
        nz = np.nonzero(s2_vec > 0)[0]
        if nz.size == 0:
            continue
        s2_nz = s2_vec[nz]
        s1_self = q_nv[nz, v]
        A_nz = A_n2[nz]  # [K, 16]

        # Group by s2 in 1..15 to vectorize cleanly!
        for s2 in range(1, 16):
            m = s2_nz == s2
            if not m.any():
                continue
            A_sum = A_nz[m].sum(axis=0)  # [16] total adj counts by s3
            s1_m = s1_self[m]
            A_m = A_nz[m]
            # Subtract self (n1==n2) contribution per s1!
            for s1 in range(1, 16):
                cnt_n1 = int(S_v[v, s1])
                if cnt_n1 == 0:
                    continue
                self_m = s1_m == s1
                if self_m.any():
                    eff_A = cnt_n1 * A_sum - A_m[self_m].sum(axis=0)
                else:
                    eff_A = cnt_n1 * A_sum
                hist[s1 + s2 + 1 : s1 + s2 + 16] += eff_A[1:16]
    return hist


def hist_t2_subjadj_svo(q_an: np.ndarray, q_nv: np.ndarray, q_vn: np.ndarray) -> np.ndarray:
    """Exact score histogram for T2: (a, n1, v, n2) with n1 != n2, q1=Q_an[a,n1], q2=Q_nv[n1,v], q3=Q_vn[v,n2]."""
    N, V = q_nv.shape
    hist = np.zeros(46, dtype=np.int64)

    A_n1 = np.zeros((N, 16), dtype=np.int64)
    for s in range(1, 16):
        A_n1[:, s] = (q_an == s).sum(axis=0)

    N2_v = np.zeros((V, 16), dtype=np.int64)
    for s in range(1, 16):
        N2_v[:, s] = (q_vn == s).sum(axis=1)

    for v in range(V):
        s2_vec = q_nv[:, v]  # [N]
        nz = np.nonzero(s2_vec > 0)[0]
        if nz.size == 0:
            continue
        s2_nz = s2_vec[nz]
        s3_self = q_vn[v, nz]
        A_nz = A_n1[nz]

        for s2 in range(1, 16):
            m = s2_nz == s2
            if not m.any():
                continue
            A_sum = A_nz[m].sum(axis=0)
            s3_m = s3_self[m]
            A_m = A_nz[m]
            for s3 in range(1, 16):
                cnt_n2 = int(N2_v[v, s3])
                if cnt_n2 == 0:
                    continue
                self_m = s3_m == s3
                if self_m.any():
                    eff_A = cnt_n2 * A_sum - A_m[self_m].sum(axis=0)
                else:
                    eff_A = cnt_n2 * A_sum
                hist[s2 + s3 + 1 : s2 + s3 + 16] += eff_A[1:16]
    return hist


def hist_t3_royal_intr(q_an: np.ndarray, q_nvi: np.ndarray) -> np.ndarray:
    """Exact score histogram for T3: (a1 < A_R1, A_R1 <= a2 < A_CORE, n, vi)."""
    N = q_nvi.shape[0]
    hist = np.zeros(46, dtype=np.int64)
    q1 = q_an[:A_R1_END, :]
    q2 = q_an[A_R1_END:A_HAB_COUNT, :]

    C1 = np.zeros((N, 16), dtype=np.int64)
    C2 = np.zeros((N, 16), dtype=np.int64)
    C3 = np.zeros((N, 16), dtype=np.int64)
    for s in range(1, 16):
        C1[:, s] = (q1 == s).sum(axis=0)
        C2[:, s] = (q2 == s).sum(axis=0)
        C3[:, s] = (q_nvi == s).sum(axis=1)

    for s1 in range(1, 16):
        c1 = C1[:, s1]
        if not c1.any():
            continue
        for s2 in range(1, 16):
            prod = c1 * C2[:, s2]
            if not prod.any():
                continue
            # Vectorized sum over n for all s3 in 1..15!
            hist[s1 + s2 + 1 : s1 + s2 + 16] += prod @ C3[:, 1:16]
    return hist


def hist_t4_spatial_l(q_an: np.ndarray, q_n1p: np.ndarray, q_pn2: np.ndarray) -> np.ndarray:
    """Exact score histogram for T4: (a, n1, p, n2) with n1 != n2, q1=Q_an[a,n1], q2=Q_n1p[n1,p], q3=Q_pn2[p,n2]."""
    return hist_t2_subjadj_svo(q_an, q_n1p, q_pn2)


def hist_t5_spatial_r(q_n1p: np.ndarray, q_pn2: np.ndarray, q_an: np.ndarray) -> np.ndarray:
    """Exact score histogram for T5: (n1, p, a, n2) with n1 != n2, q1=Q_n1p[n1,p], q2=Q_pn2[p,n2], q3=Q_an[a,n2]."""
    return hist_t1_svo_objadj(q_n1p, q_pn2, q_an)


def read_mask_tier_totals() -> tuple[int, int, int, int]:
    mask_path = GEN_DIR / "tier_mask.bin"
    raw = mask_path.read_bytes()
    magic, version, tile_size, n_bands, total_runs, num_tiers = struct.unpack_from("<4sIIIII", raw, 0)
    assert magic == b"FWMK" and version == 4 and num_tiers == 4, f"Expected FWMK v4 4-tier mask, got v{version}/{num_tiers}"
    cum = np.frombuffer(raw, dtype="<u8", count=(n_bands + 1) * 4, offset=24).reshape(n_bands + 1, 4)
    return int(cum[n_bands, 0]), int(cum[n_bands, 1]), int(cum[n_bands, 2]), int(cum[n_bands, 3])


def pick_uniform_threshold(hists: list[np.ndarray], target_cells: int, min_thresh: int, max_thresh: int) -> list[int]:
    """Pick highest per-template thresholds (starting uniform, then fine-tuning) so sum >= target_cells."""
    # Start with highest uniform threshold where sum >= target_cells
    best_u = min_thresh
    for th in range(max_thresh, min_thresh - 1, -1):
        tot = sum(int(h[th:].sum()) for h in hists)
        if tot >= target_cells:
            best_u = th
            break
    thresholds = [best_u] * len(hists)
    # Greedily raise individual templates (preferring biggest templates first) while staying >= target_cells
    order = sorted(range(len(hists)), key=lambda i: int(hists[i][best_u:].sum()), reverse=True)
    for i in order:
        while thresholds[i] < max_thresh:
            cand = thresholds[i] + 1
            tot = sum(int(hists[j][thresholds[j] if j != i else cand :].sum()) for j in range(len(hists)))
            if tot >= target_cells:
                thresholds[i] = cand
            else:
                break
    return thresholds


def main() -> None:
    t0 = time.time()
    preps = (GEN_DIR / "prep.txt").read_text(encoding="utf-8").splitlines()
    adjs = (GEN_DIR / "adj.txt").read_text(encoding="utf-8").splitlines()
    verbs = (GEN_DIR / "verb.txt").read_text(encoding="utf-8").splitlines()
    verbs_intr = (GEN_DIR / "verb_intr.txt").read_text(encoding="utf-8").splitlines()
    nouns = (GEN_DIR / "noun.txt").read_text(encoding="utf-8").splitlines()

    assert len(preps) == PREP_COUNT
    assert len(adjs) == A_TOTAL_COUNT
    assert len(verbs) == V_TOTAL_COUNT
    assert len(verbs_intr) == VI_COUNT
    assert len(nouns) == N_TOTAL_COUNT

    cmu = load_cmudict(ROOT / "data/raw/cmudict.dict")
    brys = load_brysbaert(ROOT / "data/raw/brysbaert_concreteness.tsv")

    n_core = nouns[:N_T3_RURAL]
    v_core = verbs[:V_HAB_COUNT]
    a_core = adjs[:A_HAB_COUNT]

    nouns_meta: dict[str, dict] = {}
    mass_nouns: set[str] = set()
    nouns_tsv = GEN_DIR / "nouns_scored.tsv"
    if nouns_tsv.exists():
        with nouns_tsv.open(encoding="utf-8") as nf:
            for row in csv.DictReader(nf, delimiter="\t"):
                nouns_meta[row["word"]] = row
                if row.get("is_mass") == "1":
                    mass_nouns.add(row["word"])

    # Exact wordlist content hash for GPT-2 raw score cache (includes mass_nouns tag set!)
    h = hashlib.sha256()
    for lst in (preps, a_core, v_core, verbs_intr, n_core):
        h.update(("\n".join(lst) + "\n").encode("utf-8"))
    h.update(("MASS:" + ",".join(sorted(mass_nouns)) + "\n").encode("utf-8"))
    cache_key = h.hexdigest()[:14]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_npz = CACHE_DIR / f"gpt2_pair_scores_v03_{cache_key}.npz"

    if cache_npz.exists():
        print(f"Loading cached v0.3 GPT-2 raw pair matrices from {cache_npz.name}...")
        z = np.load(cache_npz)
        raw_nv = z["raw_nv"]
        raw_vn = z["raw_vn"]
        raw_an = z["raw_an"]
        raw_nvi = z["raw_nvi"]
        raw_n1p = z["raw_n1p"]
        raw_pn2 = z["raw_pn2"]
    else:
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        print(f"Scoring all 6 v0.3 shared neural + visual-imagery pair matrices with GPT-2 on {device}...")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        tok = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained("gpt2", local_files_only=True).to(device).eval()

        # Dual prompts per matrix: natural storybook clause + visual scene caption!
        print("  [1/6] Q_nv  (5200 x 440): N1 -> V_tr (story + visual-caption)...")
        nv_story = score_pair_matrix_fast_exact_cont(
            model, tok, [f"The {n}" for n in n_core], v_core, "The fox", device
        )
        nv_vis = score_pair_matrix_fast_exact_cont(
            model, tok, [f"A vivid illustration of {'the' if n in mass_nouns else indef_article(n, cmu)} {n} that" for n in n_core], v_core, "A vivid illustration of a fox that", device
        )
        raw_nv = (0.55 * nv_story + 0.45 * nv_vis).astype(np.float32)

        print("  [2/6] Q_vn  (440 x 5200): V_tr -> N2...")
        vn_a = score_pair_matrix_fast_exact_cont(
            model, tok, [f"The fox {v} a" for v in v_core], n_core, "The fox found a", device
        )
        vn_the = score_pair_matrix_fast_exact_cont(
            model, tok, [f"A painting of a fox that {v} the" for v in v_core], n_core, "A painting of a fox that found the", device
        )
        # Use pure `"the"` prompt for mass nouns (`"ate the honey"`, `"splashed the water"`)!
        is_mass_vec = np.array([n in mass_nouns for n in n_core], dtype=bool)
        raw_vn = np.where(is_mass_vec[None, :], vn_the, 0.55 * vn_a + 0.45 * vn_the).astype(np.float32)

        print("  [3/6] Q_an  (480 x 5200): Adj -> N (story + visual-caption)...")
        an_a = score_pair_matrix_fast_exact_cont(
            model, tok, [f"A {a}" for a in a_core], n_core, "A golden", device
        )
        an_the = score_pair_matrix_fast_exact_cont(
            model, tok, [f"A clear picture of the {a}" for a in a_core], n_core, "A clear picture of the golden", device
        )
        raw_an = np.where(is_mass_vec[None, :], an_the, 0.50 * an_a + 0.50 * an_the).astype(np.float32)

        print("  [4/6] Q_nvi (5200 x 180): N -> V_intr (visual scene)...")
        nvi_a = score_pair_matrix_fast_exact_cont(
            model, tok, [f"The small {n}" for n in n_core], verbs_intr, "The small candle", device
        )
        nvi_vis = score_pair_matrix_fast_exact_cont(
            model, tok, [f"A bright scene where the {n}" for n in n_core], verbs_intr, "A bright scene where the candle", device
        )
        raw_nvi = (0.50 * nvi_a + 0.50 * nvi_vis).astype(np.float32)

        print("  [5/6] Q_n1p (5200 x 26): N1 -> Prep (spatial scene)...")
        raw_n1p = score_pair_matrix_fast_exact_cont(
            model, tok, [f"A painting of {'the' if n in mass_nouns else indef_article(n, cmu)} {n}" for n in n_core], preps, "A painting of a teapot", device
        ).astype(np.float32)

        print("  [6/6] Q_pn2 (26 x 5200): Prep -> N2 (spatial scene)...")
        pn2_a = score_pair_matrix_fast_exact_cont(
            model, tok, [f"A lantern {p} the" for p in preps], n_core, "A lantern under the", device
        )
        pn2_b = score_pair_matrix_fast_exact_cont(
            model, tok, [f"A fox {p} a" for p in preps], n_core, "A fox beside a", device
        )
        raw_pn2 = np.where(is_mass_vec[None, :], pn2_a, 0.55 * pn2_a + 0.45 * pn2_b).astype(np.float32)

        np.savez_compressed(
            cache_npz,
            raw_nv=raw_nv,
            raw_vn=raw_vn,
            raw_an=raw_an,
            raw_nvi=raw_nvi,
            raw_n1p=raw_n1p,
            raw_pn2=raw_pn2,
        )
        print(f"  Cached raw v0.3 GPT-2 matrices to {cache_npz.name} in {time.time() - t0:.1f}s")

    # ------------------------------------------------------------------
    # Exact GPT-2 Chain-Rule Left-Word Unigram Fluency Priors (cached, ~4s first run)
    # Fixes missing log P(n1) in Q_nv/Q_nvi/Q_n1p and missing log P(a) in Q_an!
    # ------------------------------------------------------------------
    uni_npz = CACHE_DIR / f"gpt2_unigrams_v03_{cache_key}.npz"
    if uni_npz.exists():
        uz = np.load(uni_npz)
        u_n_the = uz["u_n_the"]
        u_a_indef = uz["u_a_indef"]
        u_v_fox = uz["u_v_fox"]
        u_vi_cnd = uz["u_vi_cnd"]
    else:
        device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
        print(f"Computing exact GPT-2 chain-rule unigram fluency priors on {device}...")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        tok = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained("gpt2", local_files_only=True).to(device).eval()
        u_n_the = (
            0.5 * score_pair_matrix_fast_exact_cont(model, tok, ["The"], n_core, "The", device)[0]
            + 0.5 * score_pair_matrix_fast_exact_cont(model, tok, ["A vivid illustration of the"], n_core, "A vivid illustration of the", device)[0]
        ).astype(np.float32)
        u_a_indef = (
            0.5 * score_pair_matrix_fast_exact_cont(model, tok, ["The"], a_core, "The", device)[0]
            + 0.5 * score_pair_matrix_fast_exact_cont(model, tok, ["A clear picture of a"], a_core, "A clear picture of a", device)[0]
        ).astype(np.float32)
        u_v_fox = score_pair_matrix_fast_exact_cont(model, tok, ["The fox"], v_core, "The fox", device)[0].astype(np.float32)
        u_vi_cnd = score_pair_matrix_fast_exact_cont(model, tok, ["The small lantern"], verbs_intr, "The small lantern", device)[0].astype(np.float32)
        np.savez_compressed(uni_npz, u_n_the=u_n_the, u_a_indef=u_a_indef, u_v_fox=u_v_fox, u_vi_cnd=u_vi_cnd)
        print(f"  Cached unigram priors to {uni_npz.name}")

    # ------------------------------------------------------------------
    # Load data-driven verb & adjective norms from verbs_scored.tsv & adjs_scored.tsv
    # ------------------------------------------------------------------
    verbs_meta: dict[str, dict] = {}
    verbs_tsv = GEN_DIR / "verbs_scored.tsv"
    if verbs_tsv.exists():
        with verbs_tsv.open(encoding="utf-8") as vf:
            for row in csv.DictReader(vf, delimiter="\t"):
                verbs_meta[row["word"]] = row

    adjs_meta: dict[str, dict] = {}
    adjs_tsv = GEN_DIR / "adjs_scored.tsv"
    if adjs_tsv.exists():
        with adjs_tsv.open(encoding="utf-8") as af:
            for row in csv.DictReader(af, delimiter="\t"):
                adjs_meta[row["word"]] = row

    # Merge data-driven GPT-2 verb guardrails with curated safety anchors!
    anim_only_trans = set(ANIMATE_ONLY_TRANS_VERBS)
    strict_food_obj = set(STRICT_FOOD_OBJECT_VERBS)
    strict_inanim_obj = set(STRICT_INANIM_OBJECT_ONLY_VERBS)
    anim_only_intr = set(ANIMATE_ONLY_INTRANS_VERBS)
    plant_only_intr = set(PLANT_ONLY_INTRANS_VERBS)
    for vw, vm in verbs_meta.items():
        sc = vm.get("slot_class", "")
        if sc == "V_AGENT":
            if vm.get("anim_only_subj") == "1":
                anim_only_trans.add(vw)
            if vm.get("obj_class") == "food_only" and vw not in FOOD_FLEXIBLE_VERBS:
                strict_food_obj.add(vw)
            elif vm.get("obj_class") == "inanim_only" and vw not in {"kicked", "pushed", "dropped", "pulled", "lifted", "patted", "knocked", "found", "kept", "shared", "approached", "guarded"}:
                strict_inanim_obj.add(vw)
        elif sc == "V_INTR":
            if vm.get("anim_only_subj") == "1":
                anim_only_intr.add(vw)
            if vm.get("plant_only_subj") == "1":
                plant_only_intr.add(vw)

    # ------------------------------------------------------------------
    # Per-word Mental Imagery + Everyday Familiarity + Speech Crispness priors
    # ------------------------------------------------------------------
    def word_imagery_prior(w: str, is_verified_animal: bool = False, is_verb: bool = False, is_adj: bool = False, is_noun: bool = False) -> float:
        d = brys.get(w)
        vm = verbs_meta.get(w) if is_verb else None
        am = adjs_meta.get(w) if is_adj else None
        nm = nouns_meta.get(w) if is_noun else None
        if nm is not None:
            conc = d["conc"] if d else (float(nm["conc_m"]) if nm.get("conc_m") else 4.55)
            sd = d["conc_sd"] if d else (float(nm["conc_sd"]) if nm.get("conc_sd") else 0.70)
            pk = float(nm["prev_pk"]) if nm.get("prev_pk") else (d["pk"] if d else 0.96)
            freq = max(d["freq"] if d else 0.0, float(nm.get("kids_freq") or 0.0), 25.0)
            lanc_v = float(nm.get("lanc_vis") or 3.8)
            aoa_v = float(nm["aoa"]) if nm.get("aoa") else 7.5
            syl = syllable_count(w, cmu)
            p = (
                (conc - 4.0) * 0.65
                + (0.9 - sd) * 0.40
                + (lanc_v - 3.6) * 0.45
                + max(-0.8, min(0.8, (7.5 - aoa_v) * 0.16))
                + (pk - 0.95) * 3.0
                + math.log10(max(1.0, freq)) * 0.25
            )
            if syl <= 2:
                p += 0.35
            elif syl >= 4:
                p -= 0.70
            if len(w) <= 6:
                p += 0.25
            elif len(w) >= 10:
                p -= 0.50
            if is_spelling_tricky(w):
                p -= 0.80
            return float(p)
        if am is not None:
            conc = d["conc"] if d else (float(am["conc_m"]) if am.get("conc_m") else 3.5)
            pk = float(am["prev_pk"]) if am.get("prev_pk") else (d["pk"] if d else 0.96)
            freq = max(d["freq"] if d else 0.0, float(am.get("kids_freq") or 0.0), 20.0)
            lanc_p = float(am.get("lanc_max_p") or 3.3) if am.get("adj_class") == "R1_MOOD" else float(am.get("lanc_ext_p") or 3.5)
            aoa_v = float(am["aoa"]) if am.get("aoa") else 7.5
            syl = syllable_count(w, cmu)
            p = (
                (conc - 3.4) * 0.45
                + (lanc_p - 3.2) * 0.65
                + max(-0.8, min(0.8, (7.5 - aoa_v) * 0.16))
                + (pk - 0.95) * 3.0
                + math.log10(max(1.0, freq)) * 0.24
            )
            if syl <= 2:
                p += 0.35
            elif syl >= 4:
                p -= 0.70
            if len(w) <= 6:
                p += 0.25
            elif len(w) >= 10:
                p -= 0.50
            if is_spelling_tricky(w):
                p -= 0.80
            return float(p)
        if vm is not None:
            conc = d["conc"] if d else (float(vm["conc_m"]) if vm.get("conc_m") else 3.6)
            sd = d["conc_sd"] if d else 0.85
            pk = float(vm["prev_pk"]) if vm.get("prev_pk") else (d["pk"] if d else 0.96)
            freq = max(d["freq"] if d else 0.0, float(vm.get("kids_freq") or 0.0), 20.0)
            lanc_va = float(vm.get("lanc_vis_act") or 3.2)
            aoa_v = float(vm["aoa"]) if vm.get("aoa") else 7.5
            syl = syllable_count(w, cmu)
            p = (
                (conc - 3.6) * 0.45
                + (lanc_va - 3.0) * 0.65
                + max(-0.8, min(0.8, (7.5 - aoa_v) * 0.16))
                + (pk - 0.95) * 3.0
                + math.log10(max(1.0, freq)) * 0.24
            )
            if syl <= 2:
                p += 0.35
            elif syl >= 4:
                p -= 0.70
            if len(w) <= 6:
                p += 0.25
            elif len(w) >= 10:
                p -= 0.50
            if is_spelling_tricky(w):
                p -= 0.80
            return float(p)
        conc = d["conc"] if d else (4.75 if is_verified_animal else 4.0)
        sd = d["conc_sd"] if d else (0.55 if is_verified_animal else 0.9)
        pk = d["pk"] if d else 0.96
        freq = d["freq"] if d else (40.0 if is_verified_animal else 30.0)
        syl = syllable_count(w, cmu)
        p = (conc - 4.0) * 0.70 + (0.9 - sd) * 0.45 + (pk - 0.95) * 3.0 + math.log10(max(1.0, freq)) * 0.28
        if syl <= 2:
            p += 0.35
        elif syl >= 4:
            p -= 0.70
        if len(w) <= 6:
            p += 0.25
        elif len(w) >= 10:
            p -= 0.50
        if is_spelling_tricky(w):
            p -= 0.80
        return float(p)

    n_pri = np.array([word_imagery_prior(w, i < N_ANIM_COUNT, is_noun=(i >= N_ANIM_COUNT)) for i, w in enumerate(n_core)], dtype=np.float32)
    v_pri = np.array([word_imagery_prior(w, is_verb=True) for w in v_core], dtype=np.float32)
    a_pri = np.array([word_imagery_prior(w, is_adj=True) for w in a_core], dtype=np.float32)
    vi_pri = np.array([word_imagery_prior(w, is_verb=True) for w in verbs_intr], dtype=np.float32)

    # Exact chain-rule joint fluency + visual imagery + gentle column-only PMI!
    s_nv = blend_fluency_colpmi(raw_nv, 0.14) + 0.65 * u_n_the[:, None] + 0.22 * n_pri[:, None] + 0.18 * v_pri[None, :]
    s_vn = blend_fluency_colpmi(raw_vn, 0.14) + 0.35 * u_v_fox[:, None] + 0.18 * v_pri[:, None] + 0.24 * n_pri[None, :]
    s_an = blend_fluency_colpmi(raw_an, 0.16) + 0.72 * u_a_indef[:, None] + 0.22 * a_pri[:, None] + 0.22 * n_pri[None, :]
    s_nvi = blend_fluency_colpmi(raw_nvi, 0.14) + 0.62 * u_n_the[:, None] + 0.22 * n_pri[:, None] + 0.20 * vi_pri[None, :]
    s_n1p = blend_fluency_colpmi(raw_n1p, 0.12) + 0.68 * u_n_the[:, None] + 0.24 * n_pri[:, None]
    s_pn2 = blend_fluency_colpmi(raw_pn2, 0.12) + 0.24 * n_pri[None, :]

    # ------------------------------------------------------------------
    # Build Prime & T2 index masks (for strict 4-bit tier-gating!)
    # ------------------------------------------------------------------
    a_is_prime = np.zeros(A_HAB_COUNT, dtype=bool)
    a_is_prime[:A_R1_UNIV_PRIME] = True
    a_is_prime[A_R1_UNIV_COUNT : A_R1_UNIV_COUNT + A_R1_MOOD_PRIME] = True
    a_is_prime[A_R1_END : A_R1_END + A_R2_UNIV_PRIME] = True
    r2_taste_start = A_R1_END + A_R2_UNIV_COUNT
    a_is_prime[r2_taste_start : r2_taste_start + A_R2_TASTE_PRIME] = True

    a_is_t2 = np.zeros(A_HAB_COUNT, dtype=bool)
    a_is_t2[:A_R1_UNIV_T2] = True
    a_is_t2[A_R1_UNIV_COUNT : A_R1_UNIV_COUNT + A_R1_MOOD_T2] = True
    a_is_t2[A_R1_END : A_R1_END + A_R2_UNIV_T2] = True
    a_is_t2[r2_taste_start : r2_taste_start + A_R2_TASTE_T2] = True

    # v0.3.4: All Tier 1 Prime nouns in [0..N_T1_PRIME) are 100% 10yo-verified & physically concrete by construction!
    n_is_prime = np.arange(N_T3_RURAL) < N_T1_PRIME
    non_edible_plants = set(NON_EDIBLE_PLANT_NOUNS) | {
        nw for nw, nm in nouns_meta.items() if nm.get("non_edible_plant") == "1"
    }
    n_is_agent = np.arange(N_T3_RURAL) < N_AGENT_END
    n_is_t2 = np.arange(N_T3_RURAL) < N_T2_URBAN
    v_is_prime = np.arange(V_HAB_COUNT) < V_PRIME_COUNT
    v_is_t2 = np.arange(V_HAB_COUNT) < 380
    vi_is_prime = np.arange(VI_COUNT) < VI_PRIME_COUNT

    # ------------------------------------------------------------------
    # HARD Semantic Guardrails across all 6 matrices
    # ------------------------------------------------------------------
    # 1. Q_nv: inanimate N1 >= N_AGENT_END strictly FORBIDDEN with V_AGENT (v >= V_PHYS)
    #    AND Forces/Vehicles [N_ANIM_COUNT..N_AGENT_END) strictly FORBIDDEN with ANIMATE_ONLY_TRANS_VERBS
    #    AND inanimate N1 + V_PHYS is capped out of Prime (only allowed in T2/T3!)
    m_nv = np.ones((N_T3_RURAL, V_HAB_COUNT), dtype=bool)
    m_nv[N_AGENT_END:, V_PHYS_COUNT:] = False
    for vi, v in enumerate(v_core):
        if v in anim_only_trans:
            m_nv[N_ANIM_COUNT:N_AGENT_END, vi] = False
        stems = verb_stems(v)
        for ni, n in enumerate(n_core):
            if n in stems:
                m_nv[ni, vi] = False
    p_nv = n_is_agent[:, None] & v_is_prime[None, :]
    t2_nv = n_is_t2[:, None] & v_is_t2[None, :]

    # 2. Q_vn: strict culinary verbs -> Food/Plant ONLY; inanimate-only verbs -> non-animate ONLY
    m_vn = np.ones((V_HAB_COUNT, N_T3_RURAL), dtype=bool)
    for vi, v in enumerate(v_core):
        stems = verb_stems(v)
        if v in strict_food_obj:
            m_vn[vi, :N_AGENT_END] = False
            m_vn[vi, N_FOOD_END:] = False
            for ni in range(N_AGENT_END, N_FOOD_END):
                if n_core[ni] in non_edible_plants:
                    m_vn[vi, ni] = False
        elif v in strict_inanim_obj:
            m_vn[vi, :N_ANIM_COUNT] = False
        for ni, n in enumerate(n_core):
            if n in stems:
                m_vn[vi, ni] = False
    p_vn = v_is_prime[:, None] & n_is_prime[None, :]
    t2_vn = v_is_t2[:, None] & n_is_t2[None, :]

    # 3. Q_an: Mood adjs -> Animate ONLY; Taste adjs -> Food/Plant ONLY
    m_an = np.ones((A_HAB_COUNT, N_T3_RURAL), dtype=bool)
    m_an[A_R1_UNIV_COUNT:A_R1_END, N_ANIM_COUNT:] = False
    m_an[r2_taste_start:A_HAB_COUNT, :N_AGENT_END] = False
    m_an[r2_taste_start:A_HAB_COUNT, N_FOOD_END:] = False
    p_an = a_is_prime[:, None] & n_is_prime[None, :]
    t2_an = a_is_t2[:, None] & n_is_t2[None, :]

    # 4. Q_nvi: Animate-only intransitive -> Animate ONLY; Plant-only -> Food/Plant ONLY
    m_nvi = np.ones((N_T3_RURAL, VI_COUNT), dtype=bool)
    for vii, vi in enumerate(verbs_intr):
        stems = verb_stems(vi)
        if vi in anim_only_intr:
            m_nvi[N_ANIM_COUNT:, vii] = False
        elif vi in plant_only_intr:
            m_nvi[:N_AGENT_END, vii] = False
            m_nvi[N_FOOD_END:, vii] = False
        for ni, n in enumerate(n_core):
            if n in stems:
                m_nvi[ni, vii] = False
    p_nvi = n_is_prime[:, None] & vi_is_prime[None, :]
    t2_nvi = n_is_t2[:, None] & np.ones((1, VI_COUNT), dtype=bool)

    # 5 & 6. Q_n1p & Q_pn2 — strictly exclude plural-only preps (amid/among/between) from Tier 1 Prime!
    p_is_prime = np.arange(PREP_COUNT) < PREP_PRIME_COUNT
    m_n1p = np.ones((N_T3_RURAL, PREP_COUNT), dtype=bool)
    p_n1p = n_is_prime[:, None] & p_is_prime[None, :]
    t2_n1p = n_is_t2[:, None] & np.ones((1, PREP_COUNT), dtype=bool)

    m_pn2 = np.ones((PREP_COUNT, N_T3_RURAL), dtype=bool)
    p_pn2 = p_is_prime[:, None] & n_is_prime[None, :]
    t2_pn2 = np.ones((PREP_COUNT, 1), dtype=bool) & n_is_t2[None, :]

    # Quantize all 6 matrices into 4-bit tier-gated [0..15] (strict 12-16% pruning on Tier 1 Prime; light 4% tail pruning for Tier 3 Rural capacity!)
    Q_nv = quantize_tiered_4bit(s_nv, m_nv, p_nv, t2_nv, drop_frac_prime=0.12, drop_frac_rest=0.04)
    Q_vn = quantize_tiered_4bit(s_vn, m_vn, p_vn, t2_vn, drop_frac_prime=0.16, drop_frac_rest=0.04)
    Q_an = quantize_tiered_4bit(s_an, m_an, p_an, t2_an, drop_frac_prime=0.16, drop_frac_rest=0.04)
    Q_nvi = quantize_tiered_4bit(s_nvi, m_nvi, p_nvi, t2_nvi, drop_frac_prime=0.12, drop_frac_rest=0.06)
    Q_n1p = quantize_tiered_4bit(s_n1p, m_n1p, p_n1p, t2_n1p, drop_frac_prime=0.12, drop_frac_rest=0.04)
    Q_pn2 = quantize_tiered_4bit(s_pn2, m_pn2, p_pn2, t2_pn2, drop_frac_prime=0.12, drop_frac_rest=0.04)

    # ------------------------------------------------------------------
    # Exact DP Score Histograms for ALL 5 Templates!
    # ------------------------------------------------------------------
    print("\nComputing exact 4-bit DP score histograms for all 5 templates...")
    h1 = hist_t1_svo_objadj(Q_nv, Q_vn, Q_an)
    h2 = hist_t2_subjadj_svo(Q_an, Q_nv, Q_vn)
    h3 = hist_t3_royal_intr(Q_an, Q_nvi)
    h4 = hist_t4_spatial_l(Q_an, Q_n1p, Q_pn2)
    h5 = hist_t5_spatial_r(Q_n1p, Q_pn2, Q_an)
    hists = [h1, h2, h3, h4, h5]
    tnames = ["T1 SVO-ObjAdj ", "T2 SubjAdj-SVO", "T3 Royal-Intr ", "T4 Spatial-L  ", "T5 Spatial-R  "]

    m_t1, m_t2, m_t3, m_t4 = read_mask_tier_totals()
    print(f"  Mask 4-tier targets: T1={m_t1/1e9:.2f}B, T2={m_t2/1e9:.2f}B, T3={m_t3/1e9:.2f}B, T4={m_t4/1e9:.2f}B")
    print("  Total Prime-only (S>=34) available per template:")
    for nm, hh in zip(tnames, hists):
        print(f"    {nm}: S>=34 = {int(hh[34:].sum())/1e9:>7.2f}B | S>=26 = {int(hh[26:].sum())/1e9:>7.2f}B | S>=3 = {int(hh[3:].sum())/1e9:>8.2f}B")

    # 1. Pick Tier 1 thresholds strictly >= 34 (guarantees 100% pure storybook Prime slice, 0 leaks!)
    target_t1 = int(m_t1 * 1.04)  # 4% crisp headroom above 83.29B
    t1_thresh = pick_uniform_threshold(hists, target_t1, min_thresh=34, max_thresh=43)
    tmpl_t1_caps = [int(hists[i][t1_thresh[i] :].sum()) for i in range(5)]
    cap_t1 = sum(tmpl_t1_caps)
    assert cap_t1 >= m_t1, f"Tier 1 Prime (S>=34) capacity {cap_t1:,} < mask T1 {m_t1:,}!"

    # 2. Pick Tier 2 thresholds (< t1_thresh) covering mask T2 (572.4B) with 5% headroom
    hists_below_t1 = [hists[i].copy() for i in range(5)]
    for i in range(5):
        hists_below_t1[i][t1_thresh[i] :] = 0
    target_t2 = int(m_t2 * 1.05)
    t2_thresh = pick_uniform_threshold(hists_below_t1, target_t2, min_thresh=6, max_thresh=33)
    # Ensure t2_thresh[i] < t1_thresh[i]
    for i in range(5):
        t2_thresh[i] = min(t2_thresh[i], t1_thresh[i] - 1)
    tmpl_t2_caps = [int(hists[i][t2_thresh[i] : t1_thresh[i]].sum()) for i in range(5)]
    cap_t2 = sum(tmpl_t2_caps)
    assert cap_t2 >= m_t2, f"Tier 2 capacity {cap_t2:,} < mask T2 {m_t2:,}!"

    # 3. Tier 3 = all remaining valid core tuples [3 .. t2_thresh)
    t3_thresh = [3, 3, 3, 3, 3]
    tmpl_t3_caps = [int(hists[i][3 : t2_thresh[i]].sum()) for i in range(5)]
    cap_t3 = sum(tmpl_t3_caps)
    assert cap_t3 >= m_t3, f"Tier 3 capacity {cap_t3:,} < mask T3 {m_t3:,}!"

    # 4. Tier 4 = exact disjoint complement across ALL 5 templates!
    #    Total 5-template universe:
    total_t1_u = N_TOTAL_COUNT * V_TOTAL_COUNT * A_TOTAL_COUNT * (N_TOTAL_COUNT - 1)
    total_t2_u = A_TOTAL_COUNT * N_TOTAL_COUNT * V_TOTAL_COUNT * (N_TOTAL_COUNT - 1)
    total_t3_u = A_R1_END * (A_HAB_COUNT - A_R1_END) * N_TOTAL_COUNT * VI_COUNT
    total_t4_u = A_TOTAL_COUNT * N_TOTAL_COUNT * PREP_COUNT * (N_TOTAL_COUNT - 1)
    total_t5_u = N_TOTAL_COUNT * PREP_COUNT * A_TOTAL_COUNT * (N_TOTAL_COUNT - 1)
    total_universe = total_t1_u + total_t2_u + total_t3_u + total_t4_u + total_t5_u
    cap_t4 = total_universe - cap_t1 - cap_t2 - cap_t3
    assert cap_t4 >= m_t4, f"Tier 4 capacity {cap_t4:,} < mask T4 {m_t4:,}!"

    print("\n=== v0.3 4-TIER × 5-TEMPLATE NEURAL + IMAGERY DP CAPACITIES ===")
    for i, nm in enumerate(tnames):
        print(
            f"  {nm} | T1(S>={t1_thresh[i]:2d})={tmpl_t1_caps[i]/1e9:>6.2f}B | "
            f"T2({t2_thresh[i]:2d}..{t1_thresh[i]-1:2d})={tmpl_t2_caps[i]/1e9:>7.2f}B | "
            f"T3(3..{t2_thresh[i]-1:2d})={tmpl_t3_caps[i]/1e9:>8.2f}B"
        )
    print(f"  ----------------------------------------------------------------------------")
    print(f"  Tier 1 (Prime Populated)      : {cap_t1:>18,} phrases  (need {m_t1:>16,}, {cap_t1/m_t1:.2f}x)")
    print(f"  Tier 2 (Global Urban & Towns) : {cap_t2:>18,} phrases  (need {m_t2:>16,}, {cap_t2/m_t2:.2f}x)")
    print(f"  Tier 3 (Rural Habited)        : {cap_t3:>18,} phrases  (need {m_t3:>16,}, {cap_t3/m_t3:.2f}x)")
    print(f"  Tier 4 (Wilderness & Oceans)  : {cap_t4:>18,} phrases  (need {m_t4:>16,}, {cap_t4/m_t4:.2f}x)")
    print(f"  Total 5-Template Universe     : {total_universe:>18,} phrases")

    # Pack FWPK v2 binary (216-byte header + 6 nibble-packed matrices)
    header = struct.pack(
        "<4sIIIIIIIIIII5B5B5BB4Q5Q5Q5Q",
        b"FWPK",
        2,
        N_T3_RURAL,
        N_TOTAL_COUNT,
        A_R1_END,
        A_HAB_COUNT,
        A_TOTAL_COUNT,
        V_PHYS_COUNT,
        V_HAB_COUNT,
        V_TOTAL_COUNT,
        VI_COUNT,
        PREP_COUNT,
        *t1_thresh,
        *t2_thresh,
        *t3_thresh,
        0,
        cap_t1,
        cap_t2,
        cap_t3,
        cap_t4,
        *tmpl_t1_caps,
        *tmpl_t2_caps,
        *tmpl_t3_caps,
    )
    assert len(header) == 216, f"Header size mismatch: {len(header)}"

    payload = b"".join([
        pack_nibbles(Q_nv),
        pack_nibbles(Q_vn),
        pack_nibbles(Q_an),
        pack_nibbles(Q_nvi),
        pack_nibbles(Q_n1p),
        pack_nibbles(Q_pn2),
    ])
    blob = header + payload
    OUT_BIN.write_bytes(blob)

    gz_mb = len(gzip.compress(blob, compresslevel=6)) / (1024 * 1024)
    print(f"\nWrote {OUT_BIN.name}: {len(blob) / (1024 * 1024):.2f} MB raw / {gz_mb:.2f} MB gzip in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
