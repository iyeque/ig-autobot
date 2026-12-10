"""Ownership and A/B tests for the Wilma regular-post vs carousel split.

The daily generator owns the hero/reflection/captions and writes
last_regular_post.json. The Fri/Sun carousel workflow owns the carousel,
derives it from that handoff, and uses variant a (Fri) / b (Sun). The daily
generator must not generate a carousel; the carousel generator must not
mutate or consume the daily queue.
"""

import json
import os
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "forwilma"))

import generate_carousel_from_bundle as g  # noqa: E402
import publish_wilma_carousel as pc  # noqa: E402
import wilma_bot as wb  # noqa: E402
from scripts.generate_carousel_cloudflare_wilma import (  # noqa: E402
    _bg_prompts_for_variant,
    generate_carousel_cloudflare_wilma,
)


REFLECTION = (
    "A message last week looked like it was from a courier. "
    "It knew the street, the window, and the exact fee it wanted. "
    "That specificity was the trick. I stopped and checked the app. "
    "Nothing was taken. What is the last urgent message you checked before you tapped?"
)
CAPTION = "A courier text tried to rush me. I checked the app instead. What would you do?"


def _regular(post_id="day_1", generated_at=None, reflection=REFLECTION):
    return {
        "post_id": post_id,
        "topic": "The 10-minute kitchen rule that replaced our morning scramble",
        "pillar": "Reset",
        "master_reflection": reflection,
        "captions": {"linkedin": CAPTION},
        "generated_at": generated_at or datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
    }


def _state(active="old_active", queue=None):
    return {
        "current_day_index": 3,
        "active_bundle": {"post_id": active},
        "content_queue": queue or [{"post_id": "q1"}],
        "posted_bundle_content": {},
    }


def _fake_slides(tmp: Path):
    tmp.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(1, 6):
        p = tmp / "images" / f"slide_{i}.jpg"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"fake")
        paths.append(str(p))
    return paths


class RegularPostHandoffTest(unittest.TestCase):
    def test_write_last_regular_post_has_reflection_and_captions(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp = Path(tmp)
            bundle = {
                "post_id": "day_1",
                "timestamp": "2026-12-10T11:30:00",
                "image": "images/day_1.jpg",
                "master_reflection": REFLECTION,
                "captions": {"linkedin": CAPTION, "bluesky": "short"},
                "topic": "Kitchen rule",
                "pillar": "Reset",
                "type": "MOFU",
                "audience": "Family",
                "platforms_posted": [],
            }
            with patch.object(wb, "FORWILMA_DIR", tmp):
                wb._write_last_regular_post(bundle)
            data = json.loads((tmp / "last_regular_post.json").read_text(encoding="utf-8"))
            self.assertEqual(data["post_id"], "day_1")
            self.assertEqual(data["master_reflection"], REFLECTION)
            self.assertEqual(data["captions"]["linkedin"], CAPTION)
            self.assertTrue(data["generated_at"].endswith("Z"))


class CarouselGeneratorOwnershipTest(unittest.TestCase):
    def _run(self, tmp: Path, argv_extra, state_before):
        state_path = tmp / "state.json"
        state_path.write_text(json.dumps(state_before), encoding="utf-8")
        old_argv = sys.argv
        sys.argv = [
            "generate_carousel_from_bundle.py",
            "--state_path", str(state_path),
            "--wilma",
            "--regular_post", str(tmp / "last_regular_post.json"),
            "--footer", "DIGITAL GUARDIAN | WILMA",
            *argv_extra,
        ]
        try:
            g.main()
        finally:
            sys.argv = old_argv
        return json.loads(state_path.read_text(encoding="utf-8"))

    def test_reflection_drives_slides_and_does_not_mutate_state(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp = Path(tmp)
            slides = _fake_slides(tmp / "images")
            (tmp / "last_regular_post.json").write_text(json.dumps(_regular()), encoding="utf-8")
            before = _state()
            with patch(
                "scripts.generate_carousel_cloudflare_wilma.generate_carousel_cloudflare_wilma",
                return_value=slides,
            ):
                state_after = self._run(tmp, ["--variant", "a"], before)

            self.assertEqual(state_after, before, "generator must not consume/mutate the daily queue")
            manifest = json.loads((tmp / "carousel.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["post_id"], "day_1")
            self.assertEqual(manifest["regular_post_id"], "day_1")
            self.assertEqual(manifest["variant"], "a")
            self.assertEqual(manifest["image_source"], "cloudflare")
            self.assertEqual(manifest["slide_source"], "reflection")
            self.assertEqual(manifest["post_caption"], CAPTION)
            self.assertEqual(len(manifest["slides"]), 5)
            self.assertIn("courier", manifest["slides"][0]["caption"].lower())

            ledger = json.loads((tmp / "carousel_ab_ledger.json").read_text(encoding="utf-8"))
            self.assertEqual(ledger["day_1:a"]["status"], "generated")
            self.assertEqual(ledger["day_1:a"]["image_source"], "cloudflare")

    def test_stale_regular_post_skips_without_fallback(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp = Path(tmp)
            _fake_slides(tmp / "images")
            stale = _regular(generated_at="2020-01-01T00:00:00Z")
            (tmp / "last_regular_post.json").write_text(json.dumps(stale), encoding="utf-8")
            before = _state()
            state_path = tmp / "state.json"
            state_path.write_text(json.dumps(before), encoding="utf-8")
            old_argv = sys.argv
            sys.argv = [
                "generate_carousel_from_bundle.py",
                "--state_path", str(state_path),
                "--wilma",
                "--regular_post", str(tmp / "last_regular_post.json"),
                "--variant", "a",
            ]
            try:
                with self.assertRaises(SystemExit) as ctx:
                    g.main()
            finally:
                sys.argv = old_argv
            self.assertEqual(ctx.exception.code, 1)
            self.assertFalse((tmp / "carousel.json").exists())
            self.assertFalse((tmp / "carousel_ab_ledger.json").exists())
            self.assertEqual(json.loads(state_path.read_text(encoding="utf-8")), before)

    def test_posted_variant_skips_even_when_manifest_was_cleared(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp = Path(tmp)
            _fake_slides(tmp / "images")
            (tmp / "last_regular_post.json").write_text(json.dumps(_regular()), encoding="utf-8")
            # The workflow clears carousel.json before every run. A prior
            # successful post must still block regeneration/re-posting.
            ledger = {"day_1:a": {"status": "posted", "post_id": "day_1", "variant": "a"}}
            (tmp / "carousel_ab_ledger.json").write_text(json.dumps(ledger), encoding="utf-8")
            before = _state()
            state_path = tmp / "state.json"
            state_path.write_text(json.dumps(before), encoding="utf-8")
            old_argv = sys.argv
            sys.argv = [
                "generate_carousel_from_bundle.py",
                "--state_path", str(state_path),
                "--wilma",
                "--regular_post", str(tmp / "last_regular_post.json"),
                "--variant", "a",
            ]
            try:
                with self.assertRaises(SystemExit) as ctx:
                    g.main()
            finally:
                sys.argv = old_argv
            self.assertEqual(ctx.exception.code, 0)
            self.assertFalse((tmp / "carousel.json").exists())
            self.assertEqual(
                json.loads((tmp / "carousel_ab_ledger.json").read_text(encoding="utf-8")),
                ledger,
            )
            self.assertEqual(json.loads(state_path.read_text(encoding="utf-8")), before)

    def test_allow_fallback_uses_active_without_mutating(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp = Path(tmp)
            slides = _fake_slides(tmp / "images")
            stale = _regular(generated_at="2020-01-01T00:00:00Z")
            (tmp / "last_regular_post.json").write_text(json.dumps(stale), encoding="utf-8")
            before = _state(active="old_active", queue=[{"post_id": "q1"}])
            before["active_bundle"] = _regular("old_active")
            with patch(
                "scripts.generate_carousel_cloudflare_wilma.generate_carousel_cloudflare_wilma",
                return_value=slides,
            ):
                state_after = self._run(tmp, ["--variant", "b", "--allow-fallback"], before)
            self.assertEqual(state_after, before)
            manifest = json.loads((tmp / "carousel.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["post_id"], "old_active")
            self.assertEqual(manifest["variant"], "b")
            self.assertEqual(manifest["source"], "fallback")

    def test_manifest_is_variant_scoped(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            manifest = tmp / "carousel.json"
            manifest.write_text(json.dumps({
                "post_id": "day_1",
                "variant": "a",
                "slides": [{"path": "x"}] * 5,
            }), encoding="utf-8")
            (tmp / "x").write_text("x", encoding="utf-8")
            self.assertTrue(g._carousel_manifest_usable(manifest, tmp, "day_1", "a"))
            self.assertFalse(g._carousel_manifest_usable(manifest, tmp, "day_1", "b"))
            self.assertFalse(g._carousel_manifest_usable(manifest, tmp, "day_2", "a"))


class CloudflareVariantTest(unittest.TestCase):
    def test_variant_b_uses_the_b_prompt_set(self):
        from PIL import Image

        prompts = []
        with tempfile.TemporaryDirectory() as tmp:
            old_cwd = os.getcwd()
            os.chdir(tmp)
            try:
                with patch.dict(os.environ, {
                    "CLOUDFLARE_ACCOUNT_ID": "acct",
                    "CLOUDFLARE_API_TOKEN": "tok",
                }), patch(
                    "scripts.generate_carousel_cloudflare_wilma.cf_background",
                    side_effect=lambda prompt, _account, _token: (
                        prompts.append(prompt) or Image.new("RGB", (1080, 1350), (240, 240, 240))
                    ),
                ):
                    a = generate_carousel_cloudflare_wilma(
                        "topic", "footer", "ts", [f"slide {i}" for i in range(5)], variant="a"
                    )
                    self.assertEqual(len(a), 5)
                    b = generate_carousel_cloudflare_wilma(
                        "topic", "footer", "ts2", [f"slide {i}" for i in range(5)], variant="b"
                    )
                    self.assertEqual(len(b), 5)
                self.assertEqual(len(prompts), 10)
                self.assertEqual(prompts[:5], _bg_prompts_for_variant("a"))
                self.assertEqual(prompts[5:], _bg_prompts_for_variant("b"))
                self.assertNotEqual(prompts[:5], prompts[5:])
            finally:
                os.chdir(old_cwd)


class CarouselPublisherTest(unittest.TestCase):
    def test_publisher_marks_ledger_posted_and_deletes_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            slides = _fake_slides(tmp / "images")
            manifest = {
                "post_id": "day_1",
                "regular_post_id": "day_1",
                "variant": "a",
                "post_caption": CAPTION,
                "ledger_key": "day_1:a",
                "image_source": "cloudflare",
                "slide_source": "reflection",
                "slides": [{"path": p} for p in slides],
            }
            (tmp / "carousel.json").write_text(json.dumps(manifest), encoding="utf-8")
            ledger = {
                "day_1:a": {
                    "status": "generated",
                    "post_id": "day_1",
                    "variant": "a",
                    "image_source": "cloudflare",
                    "slide_source": "reflection",
                }
            }
            (tmp / "carousel_ab_ledger.json").write_text(json.dumps(ledger), encoding="utf-8")

            with patch.object(pc, "MANIFEST_PATH", tmp / "carousel.json"), \
                 patch.object(pc, "LEDGER_PATH", tmp / "carousel_ab_ledger.json"), \
                 patch.object(pc, "get_fresh_linkedin_token", return_value="tok"), \
                 patch.object(pc, "LINKEDIN_URN", "urn:li:organization:test"), \
                 patch.object(pc, "publish_carousel_linkedin", return_value={"id": "urn:li:post:1"}) as publish:
                rc = pc.main()

            self.assertEqual(rc, 0)
            publish.assert_called_once()
            self.assertFalse((tmp / "carousel.json").exists())
            updated = json.loads((tmp / "carousel_ab_ledger.json").read_text(encoding="utf-8"))
            self.assertEqual(updated["day_1:a"]["status"], "posted")
            self.assertEqual(updated["day_1:a"]["linkedin_id"], "urn:li:post:1")
            self.assertEqual(updated["day_1:a"]["variant"], "a")


if __name__ == "__main__":
    unittest.main(verbosity=2)