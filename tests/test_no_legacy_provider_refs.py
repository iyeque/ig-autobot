import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class NoLegacyProviderTest(unittest.TestCase):
    def test_no_legacy_provider_in_production(self):
        roots = [
            ROOT / "bot.py",
            ROOT / "forwilma",
            ROOT / "scripts",
            ROOT / ".github" / "workflows",
        ]
        legacy = "open" + "router"
        hits = []
        for root in roots:
            paths = [root] if root.is_file() else root.rglob("*")
            for path in paths:
                if not path.is_file():
                    continue
                if path.suffix not in {".py", ".yml", ".yaml"}:
                    continue
                text = path.read_text(encoding="utf-8", errors="ignore")
                if legacy in text.lower():
                    hits.append(str(path.relative_to(ROOT)))
        self.assertEqual(hits, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)