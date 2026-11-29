import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "forwilma"))

import wilma_bot as wb  # noqa: E402
import cloudflare_image_utils as cfutils  # noqa: E402
import generate_carousel_cloudflare_wilma as cfw  # noqa: E402


class WilmaDepthTest(unittest.TestCase):
    def test_reflection_contract_requires_concrete_detail(self):
        self.assertIn("concrete scene", wb.WILMA_REFLECTION_SYSTEM)
        self.assertIn("mechanism", wb.WILMA_REFLECTION_SYSTEM)
        self.assertIn("tonight", wb.WILMA_REFLECTION_SYSTEM)

    def test_linkedin_gets_site_cta_and_tags(self):
        body = "We moved the charger out of the bedroom. The evenings got quieter. What would your family try?"
        out = wb._wilma_finish_linkedin(body, "Reset", "One phone-free dinner rule")
        self.assertIn("digitalguardianwellness.org/screen-time", out)
        self.assertTrue(out.endswith("#DigitalGuardian #DigitalParenting #DigitalSafety #ParentingTips"))
        self.assertLessEqual(len(out), 2000)

    def test_builder_and_focus_ctas_mention_extension_and_desktop(self):
        for pillar in ("Builder", "Focus"):
            cta = wb._wilma_site_cta(pillar, "A quiet evening at home")
            self.assertIn("extension", cta)
            self.assertIn("desktop app", cta)

    def test_safety_cta_points_to_family_agreements(self):
        cta = wb._wilma_site_cta("Safety", "3 quick scam checks for teens")
        self.assertIn("family-agreements", cta)

    def test_generic_body_gets_concrete_action(self):
        out = wb._wilma_finish_linkedin(
            "We should all be more mindful online.", "Safety", "5 red flags in app permissions"
        )
        self.assertIn("pause, check the sender", out)

    def test_long_body_is_trimmed_without_mid_sentence_cut(self):
        body = ("This is a complete sentence. " * 90).strip()
        out = wb._wilma_finish_linkedin(body, "Reset", "One phone-free dinner rule")
        self.assertLessEqual(len(out), 2000)
        self.assertTrue(out.endswith("#ParentingTips"))


class CloudflareRetryTest(unittest.TestCase):
    def test_retries_once_before_success(self):
        good = MagicMock(status_code=200, headers={"content-type": "image/png"})
        good.content = (
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01"
            b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        bad = MagicMock(status_code=400, text="bad request")
        with patch.object(cfutils.requests, "post", side_effect=[bad, good]) as post, \
             patch.object(cfutils.time, "sleep"):
            image = cfutils.cf_background("a calm room", "acct", "tok")
        self.assertEqual(post.call_count, 2)
        self.assertEqual(image.size, (1, 1))

    def test_one_bad_slide_does_not_discard_the_deck(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = os.getcwd()
            os.chdir(tmp)
            try:
                calls = {"n": 0}

                def fake_bg(_prompt, _account, _token):
                    calls["n"] += 1
                    if calls["n"] == 4:
                        raise RuntimeError("simulated 400")
                    from PIL import Image
                    return Image.new("RGB", (1080, 1350), (245, 242, 235))

                with patch.dict(os.environ, {
                    "CLOUDFLARE_ACCOUNT_ID": "acct", "CLOUDFLARE_API_TOKEN": "tok"
                }, clear=False), patch.object(cfw, "_cf_background", side_effect=fake_bg):
                    paths = cfw.generate_carousel_cloudflare_wilma(
                        "A calm evening", "DIGITAL GUARDIAN | WILMA", "test",
                        ["one", "two", "three", "four", "five"],
                    )
                self.assertIsNotNone(paths)
                self.assertEqual(len(paths), 5)
                self.assertTrue(all(Path(p).exists() for p in paths))
            finally:
                os.chdir(old)


if __name__ == "__main__":
    unittest.main(verbosity=2)
