import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import openrouter_captions as orc  # noqa: E402


class CaptionModelChainTest(unittest.TestCase):
    def test_caption_chain_has_no_vision_language_model(self):
        self.assertNotIn("nvidia/nemotron-3.5-super-vl:free", orc.MODEL_CHAIN)
        self.assertFalse(any("super-vl" in model for model in orc.MODEL_CHAIN))

    def test_text_only_nemotron_is_primary(self):
        self.assertEqual(
            orc.MODEL_CHAIN[0],
            "nvidia/nemotron-3-super-120b-a12b:free",
        )

    def test_fast_2_6b_model_remains_as_fallback(self):
        self.assertIn("liquid/lfm-2.5-2.6b:free", orc.MODEL_CHAIN)
        self.assertGreater(len(orc.MODEL_CHAIN), 1)


if __name__ == "__main__":
    unittest.main()