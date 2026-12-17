"""Build clean, strictly transitive, familiar regular -ed verbs (data/generated/verb.txt, 600 words)."""

from __future__ import annotations

import csv
import random
from pathlib import Path

from word_filters import CLEAN_IRREGULAR_PAST_VERBS, deduplicate_phonetic, is_valid_verb, load_cmudict
from word_scoring import (
    BANNED_POOR_VERBS,
    HIGH_VERSATILITY_VERBS,
    brevity_points,
    freq_points,
    known_points,
    load_brysbaert,
    verb_brys_lookup,
)
from semantic_classes import (
    V_GEN_COUNT,
    V_HAB_COUNT,
    V_MENTAL_SENTIENT_ONLY,
    V_SENT_COUNT,
)

ROOT = Path(__file__).resolve().parent.parent
BRYSBAERT = ROOT / "data/raw/brysbaert_concreteness.tsv"
CMU = ROOT / "data/raw/cmudict.dict"
ADJ_FILE = ROOT / "data/generated/adj.txt"
OUT = ROOT / "data/generated/verb.txt"

# 700+ strictly G-rated, familiar, TRANSITIVE regular past-tense (-ed) verbs
# Zero irregulars (no threw/blew/read/ate/won), zero UK/US -lled/-led divergences,
# zero intransitive verbs (no slept/breathed/hopped/yellowed/arrived/waited/existed).
TRANSITIVE_ED_VERBS = [
    # Core physical, visual, craft, kitchen, nature & adventure actions (pinned front)
    "balanced", "polished", "juggled", "measured", "sketched", "roasted",
    "folded", "painted", "carved", "stacked", "sorted", "wrapped",
    "peeled", "stirred", "whisked", "poured", "flipped", "tossed",
    "carried", "lifted", "moved", "placed", "packed", "unpacked",
    "unrolled", "untied", "knotted", "braided", "stitched", "mended",
    "patched", "glued", "taped", "clipped", "pinned", "framed",
    "sanded", "shaped", "sculpted", "tuned", "strummed", "dusted",
    "mopped", "rinsed", "washed", "dried", "ironed", "pressed",
    "aired", "warmed", "cooled", "chilled", "iced", "glazed",
    "frosted", "sifted", "kneaded", "rolled", "baked", "toasted",
    "grilled", "steamed", "brewed", "grated", "planted", "potted",
    "pruned", "watered", "raked", "seeded", "harvested", "gathered",
    "picked", "spotted", "traced", "mapped", "charted", "plotted",
    "studied", "viewed", "inspected", "scanned", "stamped", "sealed",
    "mailed", "fetched", "hauled", "towed", "pushed", "pulled",
    "hoisted", "cranked", "turned", "twirled", "tilted", "tipped",
    "propped", "anchored", "docked", "rowed", "paddled", "sailed",
    "steered", "piloted", "guided", "herded", "tended", "guarded",
    "watched", "minded", "saved", "stored", "filed", "listed",
    "counted", "weighed", "tested", "checked", "fixed", "oiled",
    "waxed", "buffed", "cleaned", "tidied", "arranged", "aligned",
    "spaced", "paired", "matched", "grouped", "linked", "joined",
    "welded", "bolted", "clamped", "braced", "crafted", "forged",
    "quilted", "tinted", "shaded", "etched", "engraved", "threaded",
    "laced", "buckled", "buttoned", "zipped", "locked", "unlocked",
    "opened", "closed", "lowered", "raised", "dropped", "parked",
    "loaded", "unloaded", "boarded", "crossed", "bridged", "paved",
    "fenced", "scooped", "drained", "filtered", "strained", "bottled",
    "covered", "draped", "screened", "fanned", "dimmed", "mirrored",
    "copied", "printed", "scrolled", "displayed", "offered", "shared",
    "traded", "swapped", "priced", "tagged", "marked", "branded",
    "scored", "brushed", "sponged", "sprayed", "sprinkled", "salted",
    "buttered", "seasoned", "melted", "fried", "served", "tasted",
    "sampled", "sipped", "added", "adjusted", "admired", "rescued",
    # Broad familiar transitive regular -ed verbs
    "accepted", "achieved", "acquired", "adapted", "addressed", "adopted",
    "adorned", "advanced", "advised", "affixed", "allowed", "altered",
    "amassed", "amused", "analyzed", "announced", "answered", "applied",
    "appraised", "approved", "arched", "archived", "arranged", "assembled",
    "assessed", "assigned", "assisted", "assumed", "assured", "attached",
    "attained", "attended", "attracted", "audited", "augmented", "avoided",
    "awaited", "awarded", "backed", "badged", "bagged", "bailed",
    "banded", "banked", "bartered", "batched", "bathed", "beamed",
    "beckoned", "belted", "benched", "bestowed", "billed", "blanketed",
    "bleached", "blended", "blessed", "blocked", "blotted", "blurred",
    "bolstered", "bonded", "booked", "boosted", "booted", "bordered",
    "borrowed", "bounced", "bounded", "boxed", "bracketed", "braved",
    "breaded", "bricked", "brightened", "brined", "browsed", "budgeted",
    "buffered", "bundled", "buoyed", "buried", "cabled", "cached",
    "called", "calmed", "canned", "captured", "carded", "carpeted",
    "carted", "cased", "cataloged", "catered", "caused", "celebrated",
    "cemented", "centered", "certified", "chaired", "chalked", "challenged",
    "championed", "changed", "chanted", "charged", "charmed", "chased",
    "cheered", "cherished", "chipped", "churned", "circled", "circulated",
    "cited", "claimed", "clapped", "clarified", "clasped", "classed",
    "cleared", "clicked", "climbed", "cloaked", "clocked", "cloned",
    "clothed", "clouded", "clustered", "clutched", "coached", "coated",
    "coaxed", "cobbled", "coded", "coiled", "coined", "collared",
    "collected", "combed", "combined", "comforted", "commanded", "commenced",
    "commended", "commented", "committed", "compacted", "compared", "compiled",
    "completed", "composed", "composted", "compounded", "compressed", "computed",
    "concealed", "conceded", "conceived", "concerned", "concluded", "concocted",
    "condensed", "conducted", "confirmed", "connected", "conserved", "considered",
    "consoled", "consulted", "consumed", "contacted", "contained", "contested",
    "continued", "contracted", "contrasted", "controlled", "convened", "converted",
    "conveyed", "convinced", "cooked", "copied", "corded", "corked",
    "cornered", "corrected", "costumed", "countered", "coupled", "courted",
    "cradled", "craned", "created", "credited", "crested", "crinkled",
    "crisped", "crocheted", "crooned", "cropped", "crowded", "crowned",
    "crumbled", "crumpled", "crunched", "crusted", "cultivated", "cupped",
    "curated", "curbed", "cured", "curled", "curved", "cushioned",
    "customized", "dabbed", "damaged", "dampened", "dangled", "dared",
    "darkened", "darned", "dated", "daubed", "dazzled", "debated",
    "debugged", "decanted", "decided", "deciphered", "decked", "declared",
    "declined", "decoded", "decorated", "decoyed", "dedicated", "deduced",
    "deducted", "deemed", "deepened", "defended", "deferred", "defined",
    "deflected", "defogged", "defrosted", "delighted", "delivered", "demanded",
    "demoed", "denoted", "dented", "depicted", "deployed", "deposited",
    "derived", "described", "deserved", "designed", "desired", "detached",
    "detailed", "detected", "deterred", "developed", "devised", "devoted",
    "dictated", "diffused", "digested", "digitized", "diluted", "dimpled",
    "dipped", "directed", "disbanded", "discerned", "disclosed", "discovered",
    "discussed", "dished", "dismantled", "dismissed", "dispatched", "dispelled",
    "dispensed", "dispersed", "displaced", "disposed", "disputed", "dissolved",
    "distanced", "distilled", "ditched", "divided", "dodged", "donated",
    "donned", "doodled", "dotted", "doubled", "doused", "downloaded",
    "drafted", "dragged", "dredged", "drenched", "dressed", "dribbled",
    "dripped", "drizzled", "drummed", "dubbed", "ducked", "dulled",
    "dunked", "duplicated", "earmarked", "earned", "eased", "echoed",
    "eclipsed", "edged", "edited", "educated", "elected", "elevated",
    "elongated", "eluded", "embarked", "embedded", "embossed", "embraced",
    "embroidered", "emitted", "empowered", "emptied", "emulated", "enabled",
    "enacted", "enchanted", "encircled", "enclosed", "encoded", "encouraged",
    "encrypted", "ended", "endorsed", "endowed", "endured", "energized",
    "enfolded", "engaged", "engineered", "enhanced", "enjoyed", "enlarged",
    "enlightened", "enlisted", "enriched", "enrolled", "ensured", "entered",
    "entertained", "enticed", "entitled", "entrusted", "enveloped", "envisioned",
    "equipped", "erased", "eroded", "escalated", "escaped", "escorted",
    "estimated", "evaded", "evaluated", "evaporated", "examined", "excavated",
    "exceeded", "excelled", "exchanged", "excited", "exclaimed", "excluded",
    "excused", "executed", "exercised", "exerted", "exhausted", "exhibited",
    "expanded", "expected", "expedited", "expended", "explained", "explored",
    "exported", "exposed", "expressed", "extended", "extracted", "eyed",
    "fabricated", "faced", "factored", "faded", "farmed", "fascinated",
    "fashioned", "fastened", "fathomed", "featured", "fended", "fermented",
    "ferried", "fertilized", "fiddled", "fielded", "figured", "filled",
    "filmed", "finalized", "financed", "finished", "furled", "furnished",
    "furthered", "fused", "gained", "gardened", "garlanded", "garnered",
    "garnished", "gauged", "geared", "generated", "gifted", "gilded",
    "glazed", "gleaned", "glimpsed", "glossed", "governed", "grabbed",
    "graced", "graded", "grafted", "granted", "graphed", "grappled",
    "grasped", "grazed", "greeted", "gridded", "gripped", "groomed",
    "grooved", "grounded", "guessed", "hailed", "halved", "hammered",
    "hampered", "handed", "handled", "hardened", "harmonized", "harnessed",
    "hatched", "headed", "healed", "heaped", "heated", "heaved",
    "hedged", "heeded", "hefted", "heightened", "helmed", "helped",
    "heralded", "highlighted", "hiked", "hinged", "hinted", "hired",
    "hitched", "hoarded", "hollowed", "homed", "honed", "hooded",
    "hooked", "hooped", "hosted", "housed", "hugged", "hulled",
    "hummed", "humbled", "hurdled", "hurried", "hushed", "husked",
    "hydrated", "identified", "ignited", "illuminated", "imagined", "imitated",
    "immersed", "impacted", "imparted", "implied", "imported", "impressed",
    "imprinted", "improved", "improvised", "inclined", "included", "increased",
    "incubated", "indented", "indicated", "indulged", "inferred", "inflated",
    "influenced", "informed", "inhabited", "inherited", "initiated", "inked",
    "inscribed", "inserted", "inspired", "installed", "instructed", "insulated",
    "insured", "integrated", "intended", "intercepted", "interlaced", "invented",
    "inverted", "invested", "invited", "involved", "irrigated", "isolated",
    "issued", "itemized", "jacketed", "jarred", "jotted", "jumbled",
    "justified", "kindled", "knitted", "landed", "lapped", "latched",
    "launched", "laundered", "layered", "leaped", "learned", "leased",
    "lectured", "lengthened", "lessened", "leveraged", "licensed", "lightened",
    "liked", "limited", "lined", "loaded", "loaned", "located",
    "lodged", "logged", "looped", "loosened", "loved", "lugged",
    "lulled", "lured", "magnified", "maintained", "managed", "manifested",
    "marinated", "marketed", "married", "mashed", "masked", "mastered",
    "matured", "maximized", "meant", "mediated", "mellowed", "memorized",
    "mentioned", "mentored", "merged", "meshed", "messaged", "milled",
    "mimicked", "minimized", "mined", "minted", "missed", "misted",
    "mixed", "mobilized", "moderated", "modernized", "modified", "monitored",
    "moored", "motivated", "mowed", "muffled", "multiplied", "munched",
    "muttered", "named", "narrated", "narrowed", "navigated", "neared",
    "needed", "negotiated", "nested", "nestled", "netted", "nibbled",
    "nicked", "nodded", "nominated", "normalized", "notched", "noted",
    "noticed", "notified", "nourished", "nudged", "numbered", "nurtured",
    "nuzzled", "obeyed", "observed", "obtained", "occupied", "operated",
    "opposed", "opted", "optimized", "orbited", "ordered", "organized",
    "oriented", "originated", "ornamented", "outfitted", "outlasted", "outlined",
    "outpaced", "outshined", "overhauled", "overlapped", "overlooked", "overturned",
    "owed", "owned", "paced", "padded", "paged", "palmed",
    "pampered", "panned", "paraded", "pardoned", "pared", "parted",
    "partnered", "passed", "pasted", "patted", "paved", "peeled",
    "pegged", "penned", "peppered", "perceived", "perched", "perfected",
    "performed", "perfumed", "perked", "permitted", "persuaded", "perused",
    "phased", "phoned", "phrased", "pickled", "pictured", "pieced",
    "piled", "pioneered", "pitched", "pivoted", "placated", "planned",
    "plastered", "plated", "played", "pleased", "pleated", "pledged",
    "plugged", "plumbed", "plumped", "plunged", "pocketed", "pointed",
    "poised", "polled", "pondered", "pooled", "popped", "populated",
    "ported", "portrayed", "posed", "positioned", "possessed", "posted",
    "postponed", "powdered", "powered", "practiced", "praised", "preceded",
    "predicted", "preferred", "preheated", "prepared", "prescribed", "presented",
    "preserved", "presided", "presumed", "pretended", "prevented", "previewed",
    "primed", "processed", "proclaimed", "procured", "prodded", "produced",
    "professed", "profiled", "profited", "projected", "prolonged", "promised",
    "promoted", "prompted", "pronounced", "proofed", "propelled", "proposed",
    "protected", "proved", "provided", "published", "puckered", "puffed",
    "pulsed", "punted", "purchased", "purified", "pursued", "puzzled",
    "qualified", "quantified", "quartered", "quelled", "quenched", "queried",
    "questioned", "queued", "quickened", "quieted", "quizzed", "quoted",
    "raced", "racked", "radiated", "rafted", "rallied", "ramped",
    "ranged", "ranked", "rapped", "rattled", "reached", "realized",
    "reaped", "reared", "rebounded", "recalled", "recapped", "received",
    "recharged", "recited", "reckoned", "reclaimed", "recognized", "recorded",
    "recounted", "recovered", "recreated", "recruited", "recycled", "redeemed",
    "redefined", "redesigned", "redirected", "reduced", "reeled", "referred",
    "refilled", "refined", "reflected", "refocused", "reformed", "refreshed",
    "refunded", "refused", "refuted", "regained", "regarded", "registered",
    "regulated", "rehearsed", "reined", "reinforced", "rejoined", "rekindled",
    "related", "relaxed", "relayed", "released", "relieved", "relished",
    "relived", "reloaded", "relocated", "remarked", "remedied", "remembered",
    "reminded", "removed", "renamed", "rendered", "renewed", "renovated",
    "rented", "reopened", "reordered", "repacked", "repaired", "repealed",
    "repeated", "repelled", "replaced", "replayed", "replied", "reported",
    "reprinted", "reproduced", "requested", "required", "resembled", "reserved",
    "reshaped", "resisted", "resolved", "resonated", "respected", "responded",
    "restated", "restocked", "restored", "restrained", "restricted", "resumed",
    "retailed", "retained", "retold", "retraced", "retracted", "retrained",
    "retrieved", "returned", "reunited", "reused", "revamped", "revealed",
    "revered", "reversed", "reverted", "reviewed", "revised", "revisited",
    "revived", "revoked", "revolved", "revved", "rewarded", "rewired",
    "rhymed", "ribbed", "riddled", "ridged", "rigged", "righted",
    "rippled", "riveted", "roamed", "rocked", "roofed", "rooted",
    "roped", "rotated", "rounded", "roused", "routed", "ruffled",
    "ruled", "rummaged", "rushed", "rustled", "saddled", "salvaged",
    "sandwiched", "satisfied", "saturated", "scaled", "scattered", "scavenged",
    "scented", "scheduled", "schooled", "scooted", "scoped", "scoured",
    "scouted", "scrambled", "scraped", "scrawled", "scribbled", "scripted",
    "scrubbed", "scrunched", "scuffed", "sculled", "searched", "seated",
    "secluded", "seconded", "sectioned", "secured", "selected", "sensed",
    "separated", "sequenced", "serenaded", "settled", "sewed", "shadowed",
    "shampooed", "sheared", "sheathed", "shelled", "sheltered", "shelved",
    "shepherded", "shielded", "shifted", "shingled", "shipped", "shored",
    "shortened", "shouldered", "shoved", "showered", "shucked", "shuffled",
    "shunted", "shushed", "shuttled", "sided", "sighted", "signed",
    "silenced", "simmered", "simplified", "simulated", "singled", "situated",
    "skated", "skimmed", "skipped", "skirted", "slanted", "slated",
    "sleeked", "sliced", "slipped", "sloped", "slotted", "slowed",
    "smoothed", "snagged", "snapped", "snipped", "snuggled", "soaked",
    "soaped", "softened", "soldered", "solicited", "solidified", "solved",
    "soothed", "sourced", "sowed", "spaded", "spanned", "spared",
    "sparked", "speckled", "spiced", "spilled", "splashed", "splayed",
    "spliced", "sponsored", "spooled", "spooned", "sported", "spouted",
    "spruced", "spurred", "squared", "stabilized", "stained", "stalled",
    "stapled", "starched", "starred", "started", "stashed", "stated",
    "stationed", "staved", "steadied", "steeped", "stemmed", "stepped",
    "stewed", "stilled", "stimulated", "stippled", "stipulated", "stocked",
    "stockpiled", "stoked", "stopped", "stoppered", "stowed", "straddled",
    "strapped", "streaked", "streamed", "stretched", "strewed", "striped",
    "structured", "studded", "stuffed", "styled", "stylized", "subdivided",
    "subdued", "submerged", "submitted", "subscribed", "subsidized", "subtracted",
    "sugared", "suggested", "suited", "summed", "summarized", "summoned",
    "sunned", "supervised", "supplanted", "supplied", "supported", "supposed",
    "suppressed", "surfaced", "surfed", "surmised", "surmounted", "surpassed",
    "surprised", "surrounded", "surveyed", "survived", "suspended", "sustained",
    "swabbed", "swaddled", "swamped", "swarmed", "swathed", "swatted",
    "swayed", "sweetened", "swelled", "swerved", "swiped", "swished",
    "switched", "symbolized", "synced", "synthesized", "syruped", "tabled",
    "tabulated", "tacked", "tackled", "tailed", "tailored", "tallied",
    "tamed", "tamped", "tangled", "tanked", "tanned", "tapped",
    "tapered", "targeted", "tarnished", "tarred", "tasked", "taxed",
    "teamed", "telecast", "televised", "tempered", "tensed", "tented",
    "termed", "terraced", "tethered", "texted", "thanked", "thatched",
    "thawed", "thickened", "thinned", "threaded", "thrilled", "thrummed",
    "thumbed", "thumped", "ticketed", "tiered", "tightened", "tiled",
    "tilled", "timed", "tingled", "tinkered", "tinned", "titled",
    "tolerated", "tolled", "toned", "tooled", "topped", "toppled",
    "toted", "touched", "toughened", "toured", "touted", "tracked",
    "trailed", "trained", "transacted", "translated", "transposed", "traversed",
    "treasured", "treated", "trekked", "trenched", "trilled", "trimmed",
    "tripled", "trussed", "trusted", "tried", "tubed", "tucked",
    "tufted", "tumbled", "turfed", "tutored", "twanged", "tweaked",
    "twiddled", "twined", "twisted", "typed", "unbolted", "unboxed",
    "unbuckled", "unbundled", "unbuttoned", "uncapped", "unclasped", "unclipped",
    "unclogged", "uncoiled", "uncorked", "uncovered", "uncurled", "underlined",
    "unearthed", "unfastened", "unfolded", "unfurled", "unhinged", "unhitched",
    "unhooked", "unified", "united", "unjammed", "unknotted", "unlaced",
    "unlatched", "unmasked", "unpeeled", "unpinned", "unplugged", "unreeled",
    "unsealed", "unseated", "unsnapped", "unspooled", "unstacked", "unstitched",
    "unstrapped", "untangled", "untaped", "unthreaded", "untwisted", "unveiled",
    "unwrapped", "unzipped", "updated", "upgraded", "uplifted", "uploaded",
    "uprooted", "upscaled", "upsized", "upstaged", "upturned", "urged",
    "ushered", "used", "utilized", "uttered", "vacuumed", "validated",
    "valued", "varnished", "varied", "vaulted", "veered", "veiled",
    "vended", "veneered", "vented", "ventilated", "ventured", "verified",
    "vested", "vetted", "vibrated", "visited", "visualized", "voiced",
    "voided", "volleyed", "voted", "vouched", "vowed", "wafted",
    "wagged", "waged", "wagered", "waggled", "waived", "wakened",
    "walked", "walled", "waltzed", "wanted", "warbled", "warded",
    "warned", "warped", "warranted", "waved", "weathered", "wedged",
    "weeded", "welcomed", "wheeled", "whetted", "whiffed", "whirled",
    "whispered", "whistled", "whitened", "whittled", "widened", "wielded",
    "wiggled", "willed", "winched", "windowed", "winged", "wiped",
    "wired", "wished", "witnessed", "wobbled", "worded", "worked",
    "wreathed", "wrenched", "wriggled", "wrinkled", "yanked", "yielded",
    "yodeled", "yoked", "zeroed", "zested", "zigzagged", "zippered",
    "zoned", "zoomed",
]

EXTRA_VERB_BLOCKLIST = {
    "damaged", "spliced", "sliced", "shucked", "puffed", "humped", "hugged",
    "muttered", "telecast", "meant", "outshined", "unboxed", "replied",
    "occurred", "happened", "existed", "arrived", "departed", "paused",
    "waited", "rested", "slept", "breathed", "hopped", "yellowed",
    "classed", "bailed", "shored", "tailed", "bonded", "cabled",
}


def stem_familiarity(v_ed: str, brys: dict[str, tuple[float, int]]) -> tuple[float, int]:
    cands = [v_ed]
    if v_ed.endswith("ied"):
        cands.append(v_ed[:-3] + "y")
    elif v_ed.endswith("ed"):
        base = v_ed[:-2]
        cands.extend([base, base + "e"])
        if len(base) >= 2 and base[-1] == base[-2]:
            cands.append(base[:-1])
    best = (0.0, 0)
    for c in cands:
        if c in brys and brys[c] > best:
            best = brys[c]
    return best


def main() -> None:
    cmu = load_cmudict(CMU)
    adj_set = set(ADJ_FILE.read_text(encoding="utf-8").splitlines())
    brys = load_brysbaert(BRYSBAERT)

    banned = EXTRA_VERB_BLOCKLIST | BANNED_POOR_VERBS
    cands: set[str] = set()
    for w in list(TRANSITIVE_ED_VERBS) + list(HIGH_VERSATILITY_VERBS) + list(CLEAN_IRREGULAR_PAST_VERBS):
        if w not in banned and w not in adj_set and is_valid_verb(w):
            cands.add(w)

    scored: list[tuple[float, str]] = []
    for w in cands:
        is_irreg = w in CLEAN_IRREGULAR_PAST_VERBS
        eff_freq, pk, is_true_v = verb_brys_lookup(w, brys)
        if not is_irreg and pk < 0.88:
            continue
        fp = freq_points(eff_freq)
        kp = known_points(pk if pk > 0 else 0.99)
        bp = brevity_points(w, cmu)
        pos_pts = 10.0 if (is_true_v or is_irreg) else -10.0
        gen_pts = 10.0 if (w in HIGH_VERSATILITY_VERBS or is_irreg) else 0.0
        if w.startswith("un") and len(w) >= 8:
            gen_pts -= 5.0
        scored.append((fp + kp + bp + pos_pts + gen_pts, w))

    scored.sort(key=lambda x: (-x[0], x[1]))
    kept, dropped = deduplicate_phonetic([w for _, w in scored], cmu)
    if len(kept) < 600:
        raise RuntimeError(f"Only {len(kept)} merit-scored transitive verbs; need 600")

    # Partition top 520 Habited verbs into exact Light Option A semantic blocks:
    # [0..365] General physical/spatial/visual verbs, [366..519] Animate-only sentient verbs, [520..599] T2 tail
    hab_520 = kept[:V_HAB_COUNT]
    tail_80 = kept[V_HAB_COUNT:600]
    v_sent = [w for w in hab_520 if w in V_MENTAL_SENTIENT_ONLY]
    v_gen = [w for w in hab_520 if w not in V_MENTAL_SENTIENT_ONLY]
    assert len(v_gen) == V_GEN_COUNT, f"Expected {V_GEN_COUNT} general verbs, got {len(v_gen)}"
    assert len(v_sent) == V_SENT_COUNT, f"Expected {V_SENT_COUNT} sentient verbs, got {len(v_sent)}"
    assert len(tail_80) == 600 - V_HAB_COUNT

    final_600 = v_gen + v_sent + tail_80
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(final_600) + "\n", encoding="utf-8")

    irreg_ct = sum(1 for w in final_600 if w in CLEAN_IRREGULAR_PAST_VERBS)
    print(f"Wrote {len(final_600)} typed merit-scored transitive verbs (Gen={len(v_gen)}, Sent={len(v_sent)}, T2={len(tail_80)}, irregulars={irreg_ct}, homophones dropped={len(dropped)})")
    print(f"Top 15 Gen: {v_gen[:15]}")
    print(f"Top 15 Sent: {v_sent[:15]}")


if __name__ == "__main__":
    main()
