import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "forwilma"))

import wilma_bot as wb  # noqa: E402
import wilma_carousel_slides as wcs  # noqa: E402
import cloudflare_image_utils as cfutils  # noqa: E402
import openrouter_captions as orc  # noqa: E402


class WilmaCloudflareHeroTest(unittest.TestCase):
    def _env(self):
        return {
            "CLOUDFLARE_ACCOUNT_ID": "acct",
            "CLOUDFLARE_API_TOKEN": "tok",
        }

    def test_cloudflare_hero_is_primary_and_ledged(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            used = Path(tmp) / "used.json"
            out = Path(tmp) / "hero.jpg"
            img = Image.new("RGB", (640, 800), (210, 225, 240))
            with patch.dict(os.environ, self._env(), clear=False), \
                 patch.object(cfutils, "cf_background", return_value=img) as bg, \
                 patch.object(wb, "CLOUDFLARE_USED_IMAGES", used):
                path, source = wb._generate_wilma_hero_image(
                    "a calm kitchen", "Morning phone rules", "day_9", str(out)
                )
            self.assertEqual(source, "cloudflare")
            self.assertTrue(Path(path).exists())
            self.assertTrue(used.exists())
            data = json.loads(used.read_text(encoding="utf-8"))
            self.assertEqual(data["used"][0]["post_id"], "day_9")
            self.assertEqual(data["used"][0]["topic"], "Morning phone rules")
            bg.assert_called_once()

    def test_cloudflare_failure_falls_back_to_ai_horde(self):
        with tempfile.TemporaryDirectory() as tmp:
            used = Path(tmp) / "used.json"
            out = Path(tmp) / "hero.jpg"
            with patch.dict(os.environ, self._env(), clear=False), \
                 patch.object(cfutils, "cf_background", side_effect=RuntimeError("400")), \
                 patch.object(wb, "CLOUDFLARE_USED_IMAGES", used), \
                 patch.object(wb, "generate_image", return_value="ai_horde.jpg") as gen:
                path, source = wb._generate_wilma_hero_image(
                    "a calm kitchen", "Morning phone rules", "day_10", str(out)
                )
            self.assertEqual(source, "ai_horde")
            self.assertEqual(path, "ai_horde.jpg")
            gen.assert_called_once()
            self.assertFalse(used.exists())

    def test_unconfigured_cloudflare_uses_ai_horde(self):
        with patch.dict(
            os.environ,
            {"CLOUDFLARE_ACCOUNT_ID": "", "CLOUDFLARE_API_TOKEN": ""},
            clear=False,
        ), patch.object(wb, "generate_image", return_value="ai_horde.jpg") as gen:
            path, source = wb._generate_wilma_hero_image(
                "a calm kitchen", "Morning phone rules", "day_11", ""
            )
        self.assertEqual(source, "ai_horde")
        self.assertEqual(path, "ai_horde.jpg")
        gen.assert_called_once()

    def test_repeated_topic_adds_atmosphere_variant(self):
        with tempfile.TemporaryDirectory() as tmp:
            used = Path(tmp) / "used.json"
            with patch.object(wb, "CLOUDFLARE_USED_IMAGES", used):
                wb._record_cloudflare_hero("base", "a.jpg", "Same topic", "day_1")
                wb._record_cloudflare_hero("base", "b.jpg", "Same topic", "day_2")
                prompt = wb._cloudflare_hero_prompt("base", "Same topic")
            self.assertNotEqual(prompt, "base")
            self.assertIn(prompt.rsplit(", ", 1)[-1], wb.CLOUDFLARE_HERO_VARIANTS)


class WilmaCaptionDerivationTest(unittest.TestCase):
    def test_reflection_drives_five_unique_slides(self):
        reflection = (
            "A message last week looked like it was from a courier. "
            "It knew the street, the window, and the exact fee it wanted. "
            "That specificity was the trick. I stopped and checked the app. "
            "Nothing was taken. What is the last urgent message you checked before you tapped?"
        )
        slides = wcs._wilma_carousel_slides_from_reflection(
            reflection, "A delivery text", "Safety"
        )
        self.assertEqual(len(slides), 5)
        self.assertEqual(len({s.lower() for s in slides}), 5)
        self.assertIn("courier", slides[0].lower())
        self.assertTrue(slides[-1].endswith("?"))

    def test_thin_reflection_returns_none_for_narrative_fallback(self):
        # The carousel generator falls back to the LLM narrative, not the old
        # keyword slides, when the master reflection is too thin.
        self.assertIsNone(
            wcs._wilma_carousel_slides_from_reflection(
                "too short", "Morning phone rules", "Reset"
            )
        )

    def test_reflection_pool_has_distinct_angles(self):
        self.assertEqual(len(wb._WILMA_REFLECTION_BODIES), 10)
        bodies = list(wb._WILMA_REFLECTION_BODIES)
        self.assertEqual(len(set(bodies)), 10)
        self.assertTrue(all(len(b) > 300 for b in bodies))

    def test_theme_ledger_counts_repeats(self):
        with tempfile.TemporaryDirectory() as tmp:
            used = Path(tmp) / "used_themes.json"
            with patch.object(wb, "USED_THEMES_FILE", used):
                wb._record_used_theme("day_1", "Morning phone rule")
                wb._record_used_theme("day_2", "Another morning routine")
                self.assertEqual(
                    wb._theme_repeat_count("Morning charger rule"), 2
                )

    def test_updated_schedule_and_reflection_driven_carousel(self):
        schedule = json.loads(
            (ROOT / "forwilma" / "schedule.json").read_text(encoding="utf-8")
        )
        by_day = {entry["day"]: entry["topic"] for entry in schedule}
        self.assertIn("delivery fee", by_day[15].lower())
        self.assertIn("one text rule", by_day[29].lower())
        self.assertIn("kitchen", by_day[9].lower())
        self.assertIn("charger", by_day[37].lower())
        topic = by_day[30]
        reflection = (
            "The morning scramble started because the kitchen had no clear landing point. "
            "One charging station by the counter changed where the phone slept overnight. "
            "The first week was messy; the second week the kids followed the routine. "
            "The rule worked because it was small, visible, and tied to an existing habit. "
            "What one small kitchen rule would you try for a week?"
        )
        slides = wcs._wilma_carousel_slides_from_reflection(reflection, topic, "Reset")
        self.assertEqual(len(slides), 5)
        self.assertEqual(len({s.lower() for s in slides}), 5)
        self.assertIn("morning", topic.lower())

    def test_generate_all_cloudflare_primary_regular_post_handoff(self):
        from PIL import Image

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp = Path(tmp)
            (tmp / "images").mkdir()
            raw = tmp / "images" / "raw.jpg"
            Image.new("RGB", (1080, 1350), (220, 230, 240)).save(raw)
            schedule_path = tmp / "schedule.json"
            schedule_path.write_text(json.dumps([{
                "day": 1,
                "pillar": "Reset",
                "type": "MOFU",
                "audience": "Family",
                "cta": "Comment",
                "topic": "The 10-minute kitchen rule that replaced our morning scramble",
                "graphics": "Kitchen table",
            }]), encoding="utf-8")
            state_path = tmp / "state.json"
            state_path.write_text(json.dumps({
                "current_day_index": 0,
                "history": [],
                "content_queue": [],
            }), encoding="utf-8")
            used_path = tmp / "used_themes.json"
            reflection = (
                "A message last week looked like it was from a courier. "
                "It knew the street, the window, and the exact fee it wanted. "
                "That specificity was the trick. I stopped and checked the app. "
                "Nothing was taken. What is the last urgent message you checked before you tapped?"
            )
            caption = (
                "A message last week looked like it was from a courier. "
                "It knew the street, the window, and the exact fee it wanted. "
                "That specificity was the trick. I stopped, opened the app, "
                "and checked the order there. Nothing arrived, but nothing "
                "was taken either. The lesson was to separate the story from "
                "the request. A specific detail can make a fake message feel "
                "real; the safe move is to verify the request in the app, "
                "not in the message. What is the last urgent message you "
                "checked before you tapped?"
            )
            seen = {}

            def fake_hero(image_prompt, topic="", post_id="", output_path=""):
                seen["prompt"] = image_prompt
                seen["topic"] = topic
                seen["post_id"] = post_id
                return str(raw), "cloudflare"

            def fake_reflection(post_data):
                return reflection

            def fake_caption(source, platform, max_c):
                return caption

            with patch.object(wb, "FORWILMA_DIR", tmp), \
                 patch.object(wb, "STATE_FILE", state_path), \
                 patch.object(wb, "SCHEDULE_FILE", schedule_path), \
                 patch.object(wb, "USED_THEMES_FILE", used_path), \
                 patch.object(wb, "_generate_wilma_hero_image", side_effect=fake_hero), \
                 patch.object(wb, "_generate_wilma_reflection", side_effect=fake_reflection), \
                 patch.object(wb, "_ai_verify_caption", side_effect=fake_caption), \
                 patch.object(orc, "configured", return_value=False), \
                 patch.object(orc, "tailor", return_value=None), \
                 patch.object(orc, "finish_or_shorten", return_value=None), \
                 patch.object(wb, "apply_logo_watermark", return_value=None), \
                 patch.object(wb, "add_static_text_overlay", return_value=None), \
                 patch.object(sys, "argv", ["wilma_bot.py", "--mode", "generate_all"]):
                wb.main()

            self.assertEqual(seen["post_id"], "day_1")
            self.assertIn("kitchen", seen["prompt"].lower())
            state = json.loads(state_path.read_text(encoding="utf-8"))
            bundle = state["content_queue"][0]
            self.assertEqual(bundle["master_reflection"], reflection)
            # The regular path must not generate a carousel; the carousel
            # workflow owns that and derives it from the handoff file.
            self.assertEqual(bundle["carousel"], [])
            self.assertTrue(bundle["image"].startswith("images/"))
            handoff = json.loads((tmp / "last_regular_post.json").read_text(encoding="utf-8"))
            self.assertEqual(handoff["post_id"], "day_1")
            self.assertEqual(handoff["master_reflection"], reflection)
            # The handoff carries the generated captions, not the test stub.
            self.assertEqual(handoff["captions"]["linkedin"], bundle["captions"]["linkedin"])
            self.assertIn("generated_at", handoff)
            self.assertTrue(handoff["generated_at"].endswith("Z"))
            themes = json.loads(used_path.read_text(encoding="utf-8"))["used"]
            self.assertEqual(themes[0]["post_id"], "day_1")
            self.assertEqual(themes[0]["theme"], "morning")


if __name__ == "__main__":
    unittest.main(verbosity=2)