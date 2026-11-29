import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import generate_hyperframes_reel as hf  # noqa: E402


class ReelImageAudioTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        (self.base / "images").mkdir()

    def test_clean_sibling_is_preferred(self):
        post = self.base / "images" / "post_123.jpg"
        clean = self.base / "images" / "post_123_clean.jpg"
        post.write_bytes(b"with text")
        clean.write_bytes(b"clean photo")
        picked = hf.choose_clean_image("images/post_123.jpg", base=self.base)
        self.assertEqual(picked, "images/post_123_clean.jpg")

    def test_missing_clean_sibling_keeps_original(self):
        (self.base / "images" / "post_124.jpg").write_bytes(b"post")
        picked = hf.choose_clean_image("images/post_124.jpg", base=self.base)
        self.assertEqual(picked, "images/post_124.jpg")

    def test_audio_resolves_from_repo_audio_dir(self):
        picked = hf.resolve_audio_path(None, post_id=375)
        self.assertIsNotNone(picked)
        self.assertTrue(Path(picked).exists(), picked)
        self.assertTrue(picked.lower().endswith(".mp3"))

    def test_all_pillar_templates_embed_audio(self):
        templates = ROOT / "hyperframes" / "compositions" / "templates"
        for name in ("hook-machine.html", "bold-bright.html", "educational-save.html"):
            source = (templates / name).read_text(encoding="utf-8")
            self.assertIn('<audio id="bg-audio"', source, name)
            self.assertIn('src="{{ audio_path }}"', source, name)
            self.assertIn('data-track-index="2"', source, name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
