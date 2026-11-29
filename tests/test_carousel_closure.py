import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import bot  # noqa: E402
import openrouter_captions as orc  # noqa: E402


class CarouselClosureTest(unittest.TestCase):
    def test_deterministic_slide_five_is_a_closure(self):
        with patch.object(orc, "configured", return_value=False), \
             patch.object(bot, "_generate_text_ai_horde", return_value=""):
            narrative = bot._build_carousel_narrative("Focus", "Why notifications fragment attention", style="dark")
        slides = narrative["slides"]
        self.assertEqual(len(slides), 5)
        self.assertFalse(slides[4].lower().startswith(("pick", "start", "try", "save")))
        self.assertNotEqual(slides[3], slides[4])

    def test_guard_rejects_second_instruction(self):
        bad = {
            "slides": ["A sharp hook", "Some context here", "A quiet reframe",
                       "Pick one thing today and let the rest wait",
                       "Pick one input and start this week"],
            "post_caption": "A complete editorial caption with a real question at the end?",
        }
        self.assertFalse(bot._carousel_narrative_ok(bad))

    def test_guard_rejects_near_duplicate(self):
        bad = {
            "slides": ["A sharp hook", "Some context here", "A quiet reframe",
                       "Turn off every notification that is not a person",
                       "Turn off all notifications that are not people"],
            "post_caption": "A complete editorial caption with a real question at the end?",
        }
        self.assertFalse(bot._carousel_narrative_ok(bad))

    def test_guard_accepts_callback_closure(self):
        good = {
            "slides": ["A sharp hook", "Some context here", "A quiet reframe",
                       "Pick one thing today and let the rest wait",
                       "The cost was never the minutes. It was the attention"],
            "post_caption": "A complete editorial caption with a real question at the end?",
        }
        self.assertTrue(bot._carousel_narrative_ok(good))

    def test_openrouter_prompt_asks_for_closure(self):
        self.assertIn("5. CLOSURE", orc.CAROUSEL_SYSTEM)
        self.assertNotIn("5. CTA", orc.CAROUSEL_SYSTEM)


if __name__ == "__main__":
    unittest.main(verbosity=2)
