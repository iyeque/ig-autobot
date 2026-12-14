#!/usr/bin/env python3
"""Publish a Wilma carousel manifest to LinkedIn without touching the daily queue.

The regular post (hero image + captions) is owned by wilma_bot.py / the daily
publisher. The carousel is a separate content item owned by
wilma_carousel.yml -> generate_carousel_from_bundle.py --wilma -> this script.
This script posts carousel.json, records the A/B ledger entry, and deletes the
manifest. It deliberately does not call update_state_after_post() so the
regular bundle remains unposted for the 16:30 daily publisher.
"""

import json
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forwilma.publish_wilma_linkedin import (  # noqa: E402
    FORWILMA_DIR,
    LINKEDIN_URN,
    get_fresh_linkedin_token,
    publish_carousel_linkedin,
)

LEDGER_PATH = FORWILMA_DIR / "carousel_ab_ledger.json"
MANIFEST_PATH = FORWILMA_DIR / "carousel.json"


def _load_ledger() -> dict:
    try:
        data = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_ledger(ledger: dict) -> None:
    tmp = LEDGER_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(ledger, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, LEDGER_PATH)


def _manifest_slides(data) -> list[str]:
    if isinstance(data, dict):
        raw = data.get("slides") or []
    elif isinstance(data, list):
        raw = data
    else:
        return []
    paths = []
    for slide in raw:
        if isinstance(slide, dict):
            path = slide.get("path") or slide.get("image") or ""
        else:
            path = str(slide)
        if path:
            paths.append(path)
    return paths


def main() -> int:
    if not MANIFEST_PATH.exists():
        print(f"⏭ No {MANIFEST_PATH.name} — nothing to publish.")
        return 0

    try:
        data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"❌ Could not read carousel manifest: {exc}")
        return 1

    if isinstance(data, dict):
        caption = str(data.get("post_caption") or "").strip()
        post_id = str(data.get("post_id") or "carousel")
        variant = str(data.get("variant") or "a")
        ledger_key = str(data.get("ledger_key") or f"{post_id}:{variant}")
        image_source = str(data.get("image_source") or "unknown")
        slide_source = str(data.get("slide_source") or "unknown")
        regular_post_id = str(data.get("regular_post_id") or post_id)
    else:
        caption = ""
        post_id = "carousel"
        variant = "a"
        ledger_key = f"{post_id}:{variant}"
        image_source = "unknown"
        slide_source = "unknown"
        regular_post_id = post_id

    if not caption and Path("caption.txt").exists():
        caption = Path("caption.txt").read_text(encoding="utf-8").strip()

    slides = _manifest_slides(data)
    if not slides:
        print("❌ Carousel manifest has no slides.")
        return 1
    missing = [p for p in slides if not Path(p).exists()]
    if missing:
        print(f"❌ Missing slide files: {missing[:3]}")
        return 1

    token = get_fresh_linkedin_token()
    if not token or not LINKEDIN_URN:
        print("❌ Unable to obtain Wilma LinkedIn access token or WILMA_LINKEDIN_URN missing.")
        return 1

    author_urn = LINKEDIN_URN.strip()
    if author_urn.endswith("JI") and "OXbkdK1uiJI" in author_urn:
        author_urn = author_urn[:-1]

    print(f"Publishing carousel for {post_id} (variant {variant}, {len(slides)} slides, source={image_source}).")
    try:
        result = publish_carousel_linkedin(slides, caption, author_urn, token)
    except Exception as exc:
        print(f"❌ LinkedIn carousel publish failed: {exc}")
        return 1

    response = result if isinstance(result, dict) else {}
    linkedin_id = response.get("id") or response.get("urn")
    linkedin_url = response.get("url") or response.get("permalink") or ""
    ledger = _load_ledger()
    entry = ledger.get(ledger_key) or {}
    entry.update(
        {
            "status": "posted",
            "posted_at": datetime.now().isoformat(),
            "post_id": post_id,
            "regular_post_id": regular_post_id,
            "variant": variant,
            "image_source": image_source,
            "slide_source": slide_source,
            "linkedin_id": linkedin_id,
            "linkedin_url": linkedin_url,
            "linkedin_response": response,
        }
    )
    ledger[ledger_key] = entry
    _save_ledger(ledger)

    try:
        MANIFEST_PATH.unlink()
        print("✓ carousel.json consumed — the daily run will not re-post it.")
    except OSError:
        pass

    print(f"✅ Wilma carousel posted: {post_id}:{variant}")
    if linkedin_id:
        print(f"   LinkedIn id: {linkedin_id}")
    else:
        print("   ⚠ No LinkedIn id/urn in the response; the post may be created but unverified.")
    if linkedin_url:
        print(f"   URL: {linkedin_url}")
    print(f"   Ledger: {LEDGER_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
