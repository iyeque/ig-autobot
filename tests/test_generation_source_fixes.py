import json
import sys
import tempfile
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
import generate_carousel_from_bundle as gcfb  # noqa: E402
import prepare_assets  # noqa: E402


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

    def test_persona_header_does_not_reject_clean_reflection(self):
        reflection = (
            "**(Professional Failure Expert - WP WIGMAN)**\n\n"
            "I used to think more was the answer — more effort, more polish, "
            "more proof that I had earned the right to be heard. But the quiet "
            "choice keeps winning, the one I make without an audience, and it "
            "outlasts every performance I could have staged."
        )
        ok, reason = bg.judge_source(reflection, use_llm=False)
        self.assertTrue(ok, reason)

    def test_persona_header_plus_leak_still_rejected(self):
        reflection = (
            "**(Professional Failure Expert - WP WIGMAN)**\n\n"
            "Here are three options based on your guidelines:\n\n"
            "Option 1: Busy is not progress.\n"
            "Option 2: Play is productive.\n"
        )
        ok, reason = bg.judge_source(reflection, use_llm=False)
        self.assertFalse(ok)
        self.assertIn("contaminated", reason)


class CarouselManifestGuardTest(unittest.TestCase):
    def _write_slide(self, root: Path) -> None:
        slide_dir = root / "carousel"
        slide_dir.mkdir(exist_ok=True)
        (slide_dir / "slide_1.jpg").write_bytes(b"x")

    def test_accepts_matching_dict_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._write_slide(root)
            manifest = {
                "post_id": "380",
                "style": "dark",
                "post_caption": "caption",
                "slides": [{"path": "carousel/slide_1.jpg"}],
            }
            (root / "carousel.json").write_text(json.dumps(manifest), encoding="utf-8")
            self.assertEqual(
                prepare_assets._load_usable_carousel_manifest(root, {"post_id": "380"}),
                ["carousel/slide_1.jpg"],
            )

    def test_rejects_legacy_list_format_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._write_slide(root)
            (root / "carousel.json").write_text(
                json.dumps(["carousel/slide_1.jpg"]), encoding="utf-8"
            )
            self.assertEqual(
                prepare_assets._load_usable_carousel_manifest(root, {"post_id": "380"}),
                [],
            )
            self.assertFalse((root / "carousel.json").exists())

    def test_rejects_manifest_for_another_post(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._write_slide(root)
            manifest = {
                "post_id": "379",
                "style": "dark",
                "post_caption": "caption",
                "slides": [{"path": "carousel/slide_1.jpg"}],
            }
            (root / "carousel.json").write_text(json.dumps(manifest), encoding="utf-8")
            self.assertEqual(
                prepare_assets._load_usable_carousel_manifest(root, {"post_id": "380"}),
                [],
            )
            self.assertFalse((root / "carousel.json").exists())

    def test_accepts_string_state_dir(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._write_slide(root)
            manifest = {
                "post_id": "380",
                "style": "dark",
                "post_caption": "caption",
                "slides": [{"path": "carousel/slide_1.jpg"}],
            }
            (root / "carousel.json").write_text(json.dumps(manifest), encoding="utf-8")
            self.assertEqual(
                prepare_assets._load_usable_carousel_manifest(str(root), {"post_id": "380"}),
                ["carousel/slide_1.jpg"],
            )

    def test_used_ids_round_trip(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.assertEqual(gcfb._load_used_ids(root), set())
            gcfb._mark_used(root, "379")
            gcfb._mark_used(root, "380")
            self.assertEqual(gcfb._load_used_ids(root), {"379", "380"})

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


class CarouselFallbackTest(unittest.TestCase):
    def test_skips_when_latest_post_already_caroused(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            state = {
                "posted_bundle_content": {
                    "379": {
                        "post_id": "379",
                        "topic": "Old topic",
                        "pillar": "General",
                        "master_reflection": "Some reflection.",
                        "captions": {},
                    }
                }
            }
            (root / "state.json").write_text(json.dumps(state), encoding="utf-8")
            gcfb._mark_used(root, "379")

            old_argv = sys.argv
            sys.argv = [
                "generate_carousel_from_bundle.py",
                "--state_path",
                str(root / "state.json"),
            ]
            try:
                with (
                    patch.object(
                        gcfb,
                        "generate_carousel",
                        side_effect=AssertionError("should not generate a carousel"),
                    ),
                    patch.object(
                        gcfb,
                        "generate_wilma_carousel",
                        side_effect=AssertionError("should not generate a carousel"),
                    ),
                    patch.object(
                        gcfb,
                        "_build_carousel_narrative",
                        side_effect=AssertionError("should not build a narrative"),
                    ),
                ):
                    with self.assertRaises(SystemExit) as cm:
                        gcfb.main()
            finally:
                sys.argv = old_argv

        self.assertEqual(cm.exception.code, 0)
        self.assertFalse((root / "carousel.json").exists())


    def test_latest_post_selector_uses_leading_id_not_suffix(self):
        self.assertEqual(gcfb._post_number("382-15s"), 382)
        self.assertEqual(gcfb._post_number("404"), 404)
        posted = {
            "382-15s": {"post_id": "382-15s", "topic": "old"},
            "404": {"post_id": "404", "topic": "new"},
        }
        self.assertEqual(max(posted, key=gcfb._post_number), "404")

    def test_latest_unused_skips_used_suffix(self):
        state = {
            "posted_bundle_content": {
                "382-15s": {"post_id": "382-15s", "topic": "old"},
                "404": {"post_id": "404", "topic": "used"},
                "403": {"post_id": "403", "topic": "new"},
            }
        }
        key, latest = gcfb._latest_unused_post(state, {"404"})
        self.assertEqual(key, "403")
        self.assertEqual(latest["topic"], "new")


class PortraitEditorialTest(unittest.TestCase):
    BEATS = [
        "THE PURSUIT OF PERFECTION",
        "IS OFTEN AN ILLUSION",
        "DESIGNED TO KEEP US",
        "FROM SEEING WHAT'S BENEATH",
        "THEY PREACH FLAWLESSNESS",
        "THE BEAUTY IS IN THE CRACKS",
    ]

    def test_six_beats_lay_out_top_and_bottom(self):
        data = hf._prepare_portrait_editorial(
            "382-15s",
            "bundle-382-15s.jpg",
            "caption",
            "Topic",
            15,
            "THE NINE STITCHES",
            "@theninestitches",
            "bundle-382-15s.mp3",
            beats=self.BEATS,
        )
        self.assertEqual(data["duration_s"], 15)
        self.assertEqual([slide["headline"] for slide in data["slides"]], self.BEATS)
        self.assertEqual(data["slides"][0]["layout"], "top")
        self.assertTrue(all(slide["layout"] == "bottom" for slide in data["slides"][1:]))
        self.assertEqual(len(data["slide_timeline"]), 6)
        self.assertEqual(data["slide_timeline"][0]["start"], 0.8)
        self.assertEqual(data["slide_timeline"][-1]["end"], 12.8)
        self.assertEqual(data["end_start"], 12.8)
        self.assertEqual(data["end_eyebrow"], "A REFLECTION")

    def test_template_is_full_bleed_without_veil(self):
        template = (
            Path(__file__).resolve().parent.parent
            / "hyperframes/compositions/templates/portrait-editorial.html"
        )
        self.assertTrue(template.exists())
        css = template.read_text(encoding="utf-8")
        self.assertIn("flex-direction: column", css)
        self.assertIn("justify-content: flex-end", css)
        self.assertNotIn("bg-veil", css)
        self.assertIn("saturate(1.08)", css)


class TemplateDefaultTest(unittest.TestCase):
    def test_author_voice_defaults_to_portrait_15(self):
        self.assertEqual(
            hf.resolve_template_and_duration("author_voice", None, None),
            ("portrait-editorial", 15),
        )
        self.assertEqual(
            hf.resolve_template_and_duration("author_voice", 9, None),
            ("portrait-editorial", 9),
        )

    def test_other_pillars_keep_nine_seconds(self):
        self.assertEqual(
            hf.resolve_template_and_duration("personalgrowth", None, None),
            ("bold-bright", 9),
        )
        self.assertEqual(
            hf.resolve_template_and_duration("systems_psychology", None, None),
            ("educational-save", 9),
        )

class EditorialSplitTest(unittest.TestCase):
    def test_strips_emojis_hashtags_and_cta(self):
        text = (
            "✨ The pursuit of perfection is an illusion. ✨\n\n"
            "TELL ME BELOW 👇 #THENINESTITCHES #UNCRAFTEDPROCESS"
        )
        beats = hf._split_editorial_beats(text, max_beats=6)
        joined = " ".join(beats)
        self.assertNotIn("✨", joined)
        self.assertNotIn("#", joined)
        self.assertNotIn("TELL ME BELOW", joined.upper())
        self.assertIn("THE PURSUIT OF PERFECTION IS AN ILLUSION", joined)

    def test_long_sentence_keeps_final_chunk(self):
        text = (
            "THIS IS A LONG SENTENCE THAT GOES ON PAST EIGHT WORDS "
            "AND FINISHES THE THING"
        )
        beats = hf._split_editorial_beats(text, max_beats=6)
        self.assertEqual(len(beats), 2)
        self.assertIn("FINISHES THE THING", beats[-1])
        self.assertTrue(" ".join(beats).endswith("THE THING"))

    def test_final_stopword_is_trimmed(self):
        text = (
            "THIS FIRST SENTENCE IS LONG ENOUGH TO BE CHUNKED INTO TWO BEATS "
            "AND THEN THE NEXT ONE STOPS FROM THE"
        )
        beats = hf._split_editorial_beats(text, max_beats=6)
        self.assertNotIn(beats[-1].split()[-1], {"THE", "FROM", "TO", "AND", "OF", "A", "AN"})
        self.assertIn("STOPS", " ".join(beats))

    def test_more_than_six_beats_keep_resolution(self):
        text = " ".join(
            f"SENTENCE NUMBER {i} IS SHORT ENOUGH." for i in range(1, 9)
        )
        beats = hf._split_editorial_beats(text, max_beats=6)
        self.assertEqual(len(beats), 6)
        self.assertEqual(beats[0], "SENTENCE NUMBER 1 IS SHORT ENOUGH")
        self.assertEqual(beats[-1], "SENTENCE NUMBER 8 IS SHORT ENOUGH")

    def test_four_beats_keep_resolution(self):
        text = " ".join(
            f"SENTENCE NUMBER {i} IS SHORT ENOUGH." for i in range(1, 9)
        )
        beats = hf._split_editorial_beats(text, max_beats=4)
        self.assertEqual(len(beats), 4)
        self.assertEqual(beats[0], "SENTENCE NUMBER 1 IS SHORT ENOUGH")
        self.assertEqual(beats[-1], "SENTENCE NUMBER 8 IS SHORT ENOUGH")

    def test_four_beats_keep_long_final_sentence(self):
        text = (
            "FIRST HOOK SENTENCE THAT IS LONG ENOUGH TO BE CHUNKED. "
            "SECOND BODY SENTENCE THAT ALSO SPANS SOME WORDS. "
            "THIRD BODY SENTENCE WITH A BIT MORE DETAIL HERE. "
            "SOMETIMES THE MOST RADICAL THING YOU CAN DO IS STOP STITCHING "
            "YOUR IDENTITY TO YOUR TO-DO LIST. "
            "HAVE YOU EXPERIENCED THIS?"
        )
        beats = hf._split_editorial_beats(text, max_beats=4)
        self.assertEqual(len(beats), 4)
        self.assertIn("TO-DO LIST", beats[2])
        self.assertEqual(beats[3], "HAVE YOU EXPERIENCED THIS")
        self.assertNotEqual(beats[2].split()[0], "IS")


class EducationalSaveSplitTest(unittest.TestCase):
    def test_four_frames_keep_first_and_last(self):
        text = " ".join(
            f"POINT NUMBER {i} IS SHORT." for i in range(1, 9)
        )
        data = hf._prepare_educational_save(
            "383-test",
            "bundle-383.jpg",
            text,
            "Workplace Attention",
            "systems_psychology",
            9,
            "THE NINE STITCHES",
            "@theninestitches",
            "bundle-383.mp3",
        )
        headlines = [frame["headline"] for frame in data["frames"]]
        self.assertEqual(len(headlines), 4)
        self.assertEqual(headlines[0], "POINT NUMBER 1 IS SHORT")
        self.assertEqual(headlines[-1], "POINT NUMBER 8 IS SHORT")


if __name__ == "__main__":
    unittest.main(verbosity=2)
