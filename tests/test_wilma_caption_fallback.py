import sys
from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "forwilma"))

import openrouter_captions as orc  # noqa: E402
import wilma_bot as wb  # noqa: E402


POST = {
    "topic": "The 10-minute kitchen rule that replaced our morning scramble",
    "pillar": "Reset",
}

LONG_COMPLETE = (
    "A message last week looked like it was from a courier. It knew the street, "
    "the window, and the exact fee it wanted. That specificity was the trick. "
    "I stopped, opened the app, and checked the order there. Nothing arrived, "
    "but nothing was taken. The lesson was to separate the story from the "
    "request. A specific detail can make a fake message feel real. "
    "What is the last urgent message you checked before you tapped?"
)


class CaptionCompletenessTest(unittest.TestCase):
    def test_trailing_cta_and_hashtags_do_not_make_a_caption_incomplete(self):
        caption = (
            "A message last week looked like it was from a courier. "
            "It knew the street, the window, and the exact fee it wanted.\n\n"
            "Want to read more?... check out my LinkedIn\n\n"
            "#DigitalGuardian #DigitalParenting"
        )
        self.assertTrue(wb._wilma_caption_complete(caption))

    def test_mid_sentence_caption_is_incomplete(self):
        self.assertFalse(wb._wilma_caption_complete("This caption stops mid-sentence"))


class CaptionFallbackTest(unittest.TestCase):
    def test_incomplete_draft_is_rejected_before_cta_masking(self):
        final, source, problem = wb._wilma_try_candidate(
            "This caption stops mid-sentence", "ai", "linkedin", POST, 2000
        )
        self.assertEqual(source, "ai")
        self.assertEqual(problem, "truncated/incomplete")
        self.assertEqual(final, "This caption stops mid-sentence")

    def test_complete_draft_is_accepted(self):
        final, source, problem = wb._wilma_try_candidate(
            LONG_COMPLETE, "ai", "linkedin", POST, 2000
        )
        self.assertIsNone(problem)
        self.assertEqual(source, "ai")
        self.assertIn("#DigitalGuardian", final)

    def test_choose_caption_uses_second_chance_when_ai_draft_is_incomplete(self):
        calls = []

        def get_ai():
            calls.append("ai")
            return "This caption stops mid-sentence"

        def get_second():
            calls.append("second")
            return LONG_COMPLETE

        def get_local():
            calls.append("local")
            return LONG_COMPLETE

        final, source = wb._wilma_choose_caption(
            "linkedin",
            POST,
            2000,
            make_template=lambda: "Template caption.",
            get_ai=get_ai,
            get_second_chance=get_second,
            get_local_editor=get_local,
        )
        self.assertEqual(source, "second-chance")
        self.assertEqual(calls, ["ai", "second"])
        self.assertIn("#DigitalGuardian", final)

    def test_choose_caption_uses_local_editor_when_second_chance_fails(self):
        def get_ai():
            return "This caption stops mid-sentence"

        def get_second():
            return None

        def get_local():
            return LONG_COMPLETE

        final, source = wb._wilma_choose_caption(
            "linkedin",
            POST,
            2000,
            make_template=lambda: "Template caption.",
            get_ai=get_ai,
            get_second_chance=get_second,
            get_local_editor=get_local,
        )
        self.assertEqual(source, "local-editor")
        self.assertIn("#DigitalGuardian", final)

    def test_choose_caption_uses_template_only_as_last_resort(self):
        final, source = wb._wilma_choose_caption(
            "linkedin",
            POST,
            2000,
            make_template=lambda: "Template caption.",
            get_ai=lambda: None,
            get_second_chance=lambda: None,
            get_local_editor=lambda: None,
        )
        self.assertEqual(source, "last-resort")
        self.assertEqual(final, "Template caption.")

    def test_last_resort_prefers_master_reflection_content(self):
        final = wb._wilma_template_caption(POST, "linkedin", 2000, LONG_COMPLETE)
        self.assertIn("courier", final)
        self.assertTrue(wb._wilma_caption_complete(final))

    def test_template_caption_is_complete_and_on_platform(self):
        final = wb._wilma_template_caption(POST, "linkedin", 2000)
        self.assertTrue(wb._wilma_caption_complete(final))
        self.assertGreaterEqual(len(final), 400)
        self.assertIn("#DigitalGuardian", final)


class FakeOrc:
    def __init__(self, tailored=None, second=None, configured=True):
        self.tailored = tailored
        self.second = second
        self._configured = configured
        self.calls = []
        self.last_source = None
        self.last_draft = None

    def configured(self):
        return self._configured

    def tailor(self, reflection, p, max_c, brand=None, voice=None):
        self.calls.append(("tailor", brand, voice))
        return self.tailored

    def finish_or_shorten(self, source, p, max_c, brand=None, voice=None, draft=False):
        self.calls.append(("finish", draft))
        self.last_source = source
        self.last_draft = draft
        return self.second


class CaptionWiringTest(unittest.TestCase):
    def test_second_chance_receives_incomplete_ai_draft(self):
        orc = FakeOrc(tailored="This stops mid-sentence", second=LONG_COMPLETE)
        final, source = wb._wilma_select_caption(
            "A master reflection.", "linkedin", 1800, POST, 2000,
            orc, lambda *args, **kwargs: LONG_COMPLETE,
        )
        self.assertEqual(source, "second-chance")
        self.assertEqual(orc.last_source, "This stops mid-sentence")
        self.assertTrue(orc.last_draft)
        self.assertIn("#DigitalGuardian", final)

    def test_second_chance_receives_reflection_when_ai_returns_none(self):
        orc = FakeOrc(tailored=None, second=LONG_COMPLETE)
        final, source = wb._wilma_select_caption(
            "A master reflection.", "linkedin", 1800, POST, 2000,
            orc, lambda *args, **kwargs: LONG_COMPLETE,
        )
        self.assertEqual(source, "second-chance")
        self.assertEqual(orc.last_source, "A master reflection.")
        self.assertFalse(orc.last_draft)

    def test_complete_ai_caption_skips_second_chance(self):
        orc = FakeOrc(tailored=LONG_COMPLETE, second="SHOULD NOT BE USED")
        final, source = wb._wilma_select_caption(
            "A master reflection.", "linkedin", 1800, POST, 2000,
            orc, lambda *args, **kwargs: LONG_COMPLETE,
        )
        self.assertEqual(source, "ai")
        self.assertEqual(orc.calls, [("tailor", wb._WILMA_BRAND, wb._WILMA_VOICE)])

    def test_unconfigured_orc_uses_local_editor(self):
        orc = FakeOrc(tailored=None, second=None, configured=False)
        final, source = wb._wilma_select_caption(
            "A master reflection.", "linkedin", 1800, POST, 2000,
            orc, lambda *args, **kwargs: LONG_COMPLETE,
        )
        self.assertEqual(source, "local-editor")
        self.assertIn("#DigitalGuardian", final)


class FinishOrShortenTest(unittest.TestCase):
    def _fake_response(self, content):
        resp = MagicMock()
        resp.status_code = 200
        resp.raise_for_status.return_value = None
        resp.json.return_value = {
            "choices": [{
                "message": {"content": content},
                "finish_reason": "stop",
            }]
        }
        return resp

    def test_second_chance_uses_text_model_and_draft_prompt(self):
        seen = {}

        def fake_post(url, headers=None, json=None, timeout=None, **kwargs):
            seen["model"] = json["model"]
            seen["system"] = json["messages"][0]["content"]
            return self._fake_response("A complete second-chance caption.")

        with patch.object(orc.requests, "post", side_effect=fake_post), \
             patch.object(orc, "configured", return_value=True):
            result = orc.finish_or_shorten(
                "This draft stops mid-sentence",
                "linkedin",
                1800,
                draft=True,
            )
        self.assertEqual(result, "A complete second-chance caption.")
        self.assertEqual(seen["model"], "nvidia/nemotron-3-super-120b-a12b:free")
        self.assertIn("draft caption", seen["system"])

    def test_second_chance_reflection_mode_uses_reflection_prompt(self):
        seen = {}

        def fake_post(url, headers=None, json=None, timeout=None, **kwargs):
            seen["system"] = json["messages"][0]["content"]
            return self._fake_response("A complete caption from the reflection.")

        with patch.object(orc.requests, "post", side_effect=fake_post), \
             patch.object(orc, "configured", return_value=True):
            result = orc.finish_or_shorten(
                "A master reflection about a courier message.",
                "linkedin",
                1800,
                draft=False,
            )
        self.assertEqual(result, "A complete caption from the reflection.")
        self.assertIn("source reflection", seen["system"])


if __name__ == "__main__":
    unittest.main()