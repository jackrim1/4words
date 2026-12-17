"""Unit tests for pipeline/word_filters.py (step 1b-i)."""

import unittest
from pathlib import Path

from word_filters import (
    deduplicate_phonetic,
    is_safe,
    is_uk_us_divergent,
    is_valid_adj,
    is_valid_noun,
    is_valid_verb,
    load_cmudict,
)

CMU_PATH = Path(__file__).resolve().parent.parent / "data/raw/cmudict.dict"


class TestWordFilters(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cmu = load_cmudict(CMU_PATH)

    def test_valid_spec_examples_pass(self):
        for adj in ["sleepy", "copper", "tiny", "velvet", "rusty", "golden", "bright", "smooth"]:
            self.assertTrue(is_valid_adj(adj), f"Expected valid adj: {adj}")
        for noun in ["otter", "badger", "walrus", "puffin", "gecko", "teapot", "trombone", "anvil", "kayak", "compass", "sextant", "moraine", "binnacle", "feldspar", "astrolabe"]:
            self.assertTrue(is_valid_noun(noun), f"Expected valid noun: {noun}")
        for verb in ["balanced", "polished", "juggled", "measured", "sketched", "roasted", "rescued"]:
            self.assertTrue(is_valid_verb(verb), f"Expected valid verb: {verb}")

    def test_safety_bans_rejected(self):
        banned_samples = [
            # Humans / protected roles
            "child", "vicar", "nurse", "judge", "king", "queen", "farmer", "clown",
            # Body parts & bodily actions
            "finger", "stomach", "spitting", "biting", "licking", "sniffing",
            # Weapons & violence
            "rifle", "dagger", "bomb", "axe", "stabbing", "shooting", "choking", "coffin", "poison",
            # Sexual / innuendo
            "moist", "stiff", "juicy", "horny", "naughty", "banging", "rubbing", "stroking",
            "beaver", "knob", "sausage", "shaft", "hose", "pipe", "nut", "melon", "wood", "booby", "tit",
            # Medical / derogatory
            "crazy", "mad", "blind", "deaf", "fat", "ugly", "dumb", "sick", "lame", "broken",
        ]
        for w in banned_samples:
            self.assertFalse(is_safe(w), f"Expected safety ban for: {w}")

    def test_uk_us_parity_rejected(self):
        for w in ["colour", "color", "grey", "gray", "tyre", "tire", "plough", "plow", "doughnut", "donut", "aluminium", "aluminum", "harbour", "harbor", "mould", "mold"]:
            self.assertTrue(is_uk_us_divergent(w), f"Expected UK/US divergence caught for: {w}")

    def test_grammatical_invariants(self):
        # No comparatives/superlatives, -ed, -ing, or -s in adjectives
        self.assertFalse(is_valid_adj("bigger"))
        self.assertFalse(is_valid_adj("tallest"))
        self.assertFalse(is_valid_adj("glowing"))
        self.assertFalse(is_valid_adj("striped"))
        # No gerunds, -ed, or plurals in nouns, while unambiguous walrus/compass pass
        self.assertFalse(is_valid_noun("building"))
        self.assertFalse(is_valid_noun("painting"))
        self.assertFalse(is_valid_noun("apples"))
        self.assertTrue(is_valid_noun("walrus"))
        self.assertTrue(is_valid_noun("compass"))
        # Verbs must be regular -ed or whitelisted short unambiguous irregular past tense
        self.assertFalse(is_valid_verb("polish"))
        self.assertFalse(is_valid_verb("polishing"))
        self.assertTrue(is_valid_verb("threw"))
        self.assertFalse(is_valid_verb("read"))
        self.assertFalse(is_valid_verb("travelled"))
        self.assertFalse(is_valid_verb("traveled"))

    def test_phonetic_homophone_deduplication(self):
        candidates = ["pear", "pair", "flower", "flour", "deer", "dear", "hare", "hair", "boar", "bore", "floor", "flaw", "otter"]
        kept, dropped = deduplicate_phonetic(candidates, self.cmu)
        dropped_words = {w for w, _ in dropped}
        self.assertIn("pair", dropped_words)
        self.assertIn("flour", dropped_words)
        self.assertIn("dear", dropped_words)
        self.assertIn("hair", dropped_words)
        self.assertIn("bore", dropped_words)
        self.assertIn("flaw", dropped_words)
        self.assertIn("otter", kept)


if __name__ == "__main__":
    unittest.main(verbosity=2)
