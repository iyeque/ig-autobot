import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import bot  # noqa: E402
import agent_orchestrator as ao  # noqa: E402
import generate_hyperframes_reel as hf  # noqa: E402
import brand_guardian as bg  # noqa: E402


class PromptSanitizingTest(unittest.TestCase):
    def test_strips_think_reasoning(self):
        raw = "<think>\nThinking Process:\n1. analyze request\n</think>A weathered stone path at dawn."
        self.assertEqual(bot.sanitize_image_prompt(raw), "A weathered stone path at dawn.")

    def test_caps_at_cloudflare_limit(self):
        self.assertEqual(len(bot.sanitize_image_prompt("x" * 5000)), 2048)

    def test_plain_prompt_unchanged(self):
        self.assertEqual(bot.sanitize_image_prompt("  a quiet room  "), "a quiet room")


class ReflectionGateTest(unittest.TestCase):
    def test_short_llm_answer_is_expanded_past_gate(self):
        with patch.object(ao, "llm_call", return_value="Too short."):
            reflection = ao.generate_master_reflection(
                {"title": "A Quiet Choice", "topic": "small decisions"},
                {"persona": "writer", "name": "The Nine Stitches", "book_title": "The Nine Stitches"},
            )
        self.assertGreaterEqual(len(reflection), 100)
        self.assertNotIn("<think>", reflection.lower())
        self.assertIn("A Quiet Choice", reflection)

    def test_empty_llm_uses_prose_fallback(self):
        with patch.object(ao, "llm_call", return_value=""):
            reflection = ao.generate_master_reflection(
                {"title": "Winter Light", "topic": "fallow seasons"},
                {"persona": "writer", "name": "The Nine Stitches", "book_title": "The Nine Stitches"},
            )
        self.assertGreaterEqual(len(reflection), 100)
        self.assertTrue(reflection.startswith("I keep returning to"))

    def test_clean_llm_answer_preserved(self):
        good = (
            "I used to think more was the answer — more effort, more polish, "
            "more proof that I had earned the right to be heard. But the quiet "
            "choice keeps winning, the one I make without an audience, and it "
            "outlasts every performance I could have staged."
        )
        with patch.object(ao, "llm_call", return_value=f"<think>reasoning</think>{good}"):
            reflection = ao.generate_master_reflection(
                {"title": "T", "topic": "A"},
                {"persona": "writer", "name": "N", "book_title": "B"},
            )
        self.assertEqual(reflection, good)


class CaptionLeakTest(unittest.TestCase):
    def test_fenced_json_returns_only_human_caption(self):
        raw = (
            '```json\n{"instagrampost": {"visualconcept": "split screen reel", '
            '"caption": "Motion is loud. Progress is quiet. What would you change?", '
            '"ctastrategy": "Ask a question"}}\n```'
        )
        cleaned = ao._clean_caption_text(raw, "instagram")
        self.assertIn("Motion is loud", cleaned)
        self.assertNotIn("visualconcept", cleaned)
        self.assertNotIn("```", cleaned)
        self.assertNotIn("ctastrategy", cleaned)

    def test_option_menu_returns_only_first_option(self):
        raw = (
            "Here are three options based on your guidelines:\n\n"
            "Option 1 (Most Direct): Busy is not progress.\n"
            "Option 2 (Playful): We love a good calendar.\n"
        )
        cleaned = ao._clean_caption_text(raw, "bluesky")
        self.assertEqual(cleaned, "Busy is not progress.")
        self.assertNotIn("Option 2", cleaned)

    def test_truncated_json_still_recovers_caption(self):
        raw = (
            '```json\n{"instagrampost": {"visualconcept": "split screen", '
            '"caption": "Busy is loud. Progress is quiet. Where is your attention?", '
            '"ctastrategy": "Ask a question"}}\n```'
        )
        # Deliberately cut off mid-object, as bundle 372's stored caption was.
        raw = raw[:-40]
        cleaned = ao._clean_caption_text(raw, "instagram")
        self.assertIn("Busy is loud", cleaned)
        self.assertNotIn("visualconcept", cleaned)

    def test_reel_generator_sanitizes_stored_json(self):
        raw = (
            '```json\n{"instagrampost": {"visualconcept": "chaotic montage", '
            '"caption": "We wear busy like a badge of honor but motion is not progress."}}\n```'
        )
        cleaned = hf.clean_reel_caption(raw)
        self.assertNotIn("visualconcept", cleaned)
        self.assertNotIn("```", cleaned)
        self.assertIn("busy like a badge", cleaned)

    def test_brand_guardian_flags_fenced_json(self):
        hits = bg.has_agent_leak('```json\n{"visualconcept": "x"}', bg.AGENT_LEAK_PATTERNS)
        self.assertTrue(hits)


if __name__ == "__main__":
    unittest.main(verbosity=2)
