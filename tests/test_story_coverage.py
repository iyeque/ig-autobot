import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import shared_utils  # noqa: E402
import publish  # noqa: E402
import agent_publisher  # noqa: E402
import publish_instagram_quotes as quotes  # noqa: E402


class StoryCoverageTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        (self.base / "images").mkdir()
        self.post = self.base / "images" / "post_99.jpg"
        self.post.write_bytes(b"post")

    def test_missing_bundle_story_falls_back_to_post_image(self):
        active = {
            "post_id": 99,
            "image": "images/post_99.jpg",
            "story": "images/story_20261128_000000.jpg",
        }
        media = shared_utils.resolve_bundle_media(active, state_dir=str(self.base))
        self.assertTrue(media["story"].endswith("/images/post_99.jpg"), media["story"])
        self.assertEqual(media["story"], media["image"])

    def test_prepared_story_takes_priority(self):
        (self.base / "story.jpg").write_bytes(b"story")
        active = {
            "post_id": 99,
            "image": "images/post_99.jpg",
            "story": "images/story_20261128_000000.jpg",
        }
        media = shared_utils.resolve_bundle_media(active, state_dir=str(self.base))
        self.assertTrue(media["story"].endswith("/images/story.jpg"), media["story"])

    def test_story_candidates_fall_back_to_post_image(self):
        media = {
            "story": "https://iyeque.github.io/ig-autobot/images/story_missing.jpg",
        }
        urls = publish.story_candidates(
            media,
            "https://iyeque.github.io/ig-autobot/",
            ["https://iyeque.github.io/ig-autobot/images/post_99.jpg"],
        )
        self.assertEqual(len(urls), 2)
        self.assertIn("story_missing.jpg", urls[0])
        self.assertIn("post_99.jpg", urls[1])

    def test_story_candidates_dedupe_same_url(self):
        url = "https://iyeque.github.io/ig-autobot/images/post_99.jpg"
        urls = publish.story_candidates({"story": url}, "https://x/", [url])
        self.assertEqual(urls, [url])

    def test_facebook_story_prefers_quote_image_for_quotes(self):
        self.assertEqual(
            agent_publisher.fb_story_image_candidates("quote")[0],
            "images/quote_post.jpg",
        )
        self.assertEqual(
            agent_publisher.fb_story_image_candidates("standard")[0], "story.jpg"
        )

    def test_quote_publisher_posts_a_story_after_the_quote(self):
        source = (ROOT / "scripts" / "publish_instagram_quotes.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("publish_story(", source)
        self.assertIn("publish_story_local(", source)

    def test_publish_story_local_uses_binary_upload(self):
        fake_response = MagicMock()
        fake_response.json.return_value = {"id": "story_container"}
        with patch.object(publish.requests, "post", return_value=fake_response) as post, \
             patch.object(publish, "wait_for_media", return_value=True), \
             patch.object(publish, "publish_container", return_value=True):
            ok = publish.publish_story_local("ig_user", str(self.post), "tok")
        self.assertTrue(ok)
        self.assertTrue(post.called)
        self.assertTrue(post.call_args.kwargs.get("files"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
