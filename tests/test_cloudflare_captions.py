import os
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import cloudflare_captions as cc  # noqa: E402


def _response(text: str, finish: str = "stop"):
    resp = MagicMock()
    resp.status_code = 200
    resp.raise_for_status.return_value = None
    resp.json.return_value = {
        "choices": [{"message": {"content": text}, "finish_reason": finish}]
    }
    return resp


class CloudflareProviderTest(unittest.TestCase):
    def test_model_chain_is_cloudflare_free_models(self):
        self.assertEqual(cc.MODEL_CHAIN[0], "@cf/zai-org/glm-4.7-flash")
        self.assertIn("@cf/qwen/qwen3-30b-a3b-fp8", cc.MODEL_CHAIN)
        self.assertIn("@cf/meta/llama-3.1-8b-instruct-fp8-fast", cc.MODEL_CHAIN)
        self.assertTrue(all(model.startswith("@cf/") for model in cc.MODEL_CHAIN))

    def test_configured_requires_account_and_token(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(cc.configured())
        with patch.dict(
            os.environ,
            {"CLOUDFLARE_ACCOUNT_ID": "acct", "CLOUDFLARE_API_TOKEN": "tok"},
            clear=False,
        ):
            self.assertTrue(cc.configured())

    def test_tailor_posts_to_cloudflare_endpoint(self):
        seen = {}

        def fake_post(url, headers=None, json=None, timeout=None, **kwargs):
            seen["url"] = url
            seen["auth"] = headers.get("Authorization")
            seen["model"] = json["model"]
            seen["system"] = json["messages"][0]["content"]
            return _response("A tailored caption.")

        with patch.object(cc.requests, "post", side_effect=fake_post), \
             patch.dict(
                 os.environ,
                 {"CLOUDFLARE_ACCOUNT_ID": "acct", "CLOUDFLARE_API_TOKEN": "tok"},
                 clear=False,
             ), \
             patch.object(cc, "configured", return_value=True):
            result = cc.tailor(
                "A master reflection about feedback loops.",
                "linkedin",
                lens="Name the loop, incentive or feedback pattern",
            )
        self.assertEqual(result, "A tailored caption.")
        self.assertEqual(
            seen["url"],
            "https://api.cloudflare.com/client/v4/accounts/acct/ai/v1/chat/completions",
        )
        self.assertEqual(seen["auth"], "Bearer tok")
        self.assertEqual(seen["model"], "@cf/zai-org/glm-4.7-flash")
        self.assertIn("Name the loop", seen["system"])

    def test_finish_or_shorten_second_chance_uses_first_model(self):
        seen = {}

        def fake_post(url, headers=None, json=None, timeout=None, **kwargs):
            seen["model"] = json["model"]
            seen["system"] = json["messages"][0]["content"]
            return _response("A complete second-chance caption.")

        with patch.object(cc.requests, "post", side_effect=fake_post), \
             patch.dict(
                 os.environ,
                 {"CLOUDFLARE_ACCOUNT_ID": "acct", "CLOUDFLARE_API_TOKEN": "tok"},
                 clear=False,
             ), \
             patch.object(cc, "configured", return_value=True):
            result = cc.finish_or_shorten(
                "This draft stops mid-sentence",
                "linkedin",
                1800,
                draft=True,
            )
        self.assertEqual(result, "A complete second-chance caption.")
        self.assertEqual(seen["model"], cc.MODEL_CHAIN[0])
        self.assertIn("draft caption", seen["system"])

    def test_brand_guardian_judge_chain_is_cloudflare(self):
        import brand_guardian as bg

        self.assertEqual(bg.JUDGE_MODEL_CHAIN[0], "@cf/zai-org/glm-4.7-flash")
        self.assertIn("@cf/qwen/qwen3-30b-a3b-fp8", bg.JUDGE_MODEL_CHAIN)
        self.assertTrue(all(model.startswith("@cf/") for model in bg.JUDGE_MODEL_CHAIN))

    def test_generate_text_posts_to_cloudflare(self):
        seen = {}

        def fake_post(url, headers=None, json=None, timeout=None, **kwargs):
            seen["model"] = json["model"]
            seen["messages"] = json["messages"]
            return _response("A free-form Cloudflare answer.")

        with patch.object(cc.requests, "post", side_effect=fake_post), \
             patch.dict(
                 os.environ,
                 {"CLOUDFLARE_ACCOUNT_ID": "acct", "CLOUDFLARE_API_TOKEN": "tok"},
                 clear=False,
             ), \
             patch.object(cc, "configured", return_value=True):
            result = cc.generate_text("hello", system_prompt="Be terse.", max_tokens=64)
        self.assertEqual(result, "A free-form Cloudflare answer.")
        self.assertEqual(seen["model"], cc.MODEL_CHAIN[0])
        self.assertEqual(seen["messages"][0]["role"], "system")
        self.assertEqual(seen["messages"][1]["content"], "hello")


if __name__ == "__main__":
    unittest.main(verbosity=2)