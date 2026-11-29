import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import bot  # noqa: E402
import openrouter_captions as orc  # noqa: E402
import generate_carousel_from_bundle as gcb  # noqa: E402
import publish_linkedin as pl  # noqa: E402
from scripts.brand_guardian import has_agent_leak, AGENT_LEAK_PATTERNS  # noqa: E402


class LeakGateTest(unittest.TestCase):
    def test_agent_brief_leaks_are_blocked(self):
        bad = (
            'Enough Is a Decision, Not an Amount\nMaster reflection: We treat "enough"... '
            '🔄 Your Workflow Process\n\nPhase 1: Audience, Goal & Voice Audit'
        )
        self.assertTrue(has_agent_leak(bad, AGENT_LEAK_PATTERNS))

    def test_linkedin_workflow_passes_cloudflare_secrets(self):
        wf = (ROOT / ".github" / "workflows" / "master_linkedin_carousel.yml").read_text(encoding="utf-8")
        self.assertIn("CLOUDFLARE_ACCOUNT_ID", wf)
        self.assertIn("CLOUDFLARE_API_TOKEN", wf)


class LinkedInCarouselPayloadTest(unittest.TestCase):
    def test_multiimage_uses_id_not_image(self):
        with patch.object(pl, "upload_images_batch", return_value=[f"urn:li:image:{i}" for i in range(5)]), \
             patch.object(pl.requests, "post") as post:
            post.return_value.status_code = 201
            post.return_value.json.return_value = {"id": "post"}
            pl.publish_carousel_linkedin(["a.jpg"] * 5, "caption", "urn:li:author:x", "tok")
        payload = post.call_args.kwargs["json"]
        images = payload["content"]["multiImage"]["images"]
        self.assertEqual(len(images), 5)
        self.assertEqual(images[0]["id"], "urn:li:image:0")
        self.assertNotIn("image", images[0])


class CarouselManifestTest(unittest.TestCase):
    def test_stale_manifest_with_missing_slides_is_not_reusable(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            manifest = base / "carousel.json"
            manifest.write_text('["carousel/slide_1.jpg", "carousel/slide_2.jpg", "carousel/slide_3.jpg", "carousel/slide_4.jpg", "carousel/slide_5.jpg"]')
            self.assertFalse(gcb._carousel_manifest_usable(manifest, base, "375"))

    def test_current_manifest_with_existing_slides_is_reusable(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "carousel").mkdir()
            paths = []
            for i in range(1, 6):
                p = base / "carousel" / f"slide_{i}.jpg"
                p.write_bytes(b"slide")
                paths.append({"path": f"carousel/slide_{i}.jpg", "caption": "line"})
            manifest = base / "carousel.json"
            manifest.write_text(__import__("json").dumps({"post_id": "375", "slides": paths}))
            self.assertTrue(gcb._carousel_manifest_usable(manifest, base, "375"))
            self.assertFalse(gcb._carousel_manifest_usable(manifest, base, "376"))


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
