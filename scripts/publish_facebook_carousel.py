#!/usr/bin/env python3
"""Publish a generated carousel to a Facebook Page as a multi-photo post.

Facebook's feed endpoint does not accept a carousel JSON directly. The two-step
Graph flow is: upload each slide to /{page-id}/photos with published=false,
collect the media ids, then POST /{page-id}/feed with attached_media.
"""
import json
import os
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).parent.parent))
from publish_facebook import _mark_facebook_posted  # noqa: E402

GRAPH = "https://graph.facebook.com/v19.0"
CAROUSEL = Path("carousel.json")
STATE = Path("state.json")
LEDGER = Path("carousel_fb_posted.json")


def _load_carousel() -> dict:
    if not CAROUSEL.exists():
        print("❌ carousel.json missing; nothing to publish.")
        sys.exit(1)
    try:
        data = json.loads(CAROUSEL.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"❌ Could not read carousel.json: {exc}")
        sys.exit(1)
    if isinstance(data, list):
        # Older manifests were list-format; recover post_id from state if possible.
        return {"slides": data, "post_caption": ""}
    return data


def _slide_paths(carousel: dict) -> list[str]:
    slides = carousel.get("slides") or []
    paths = []
    for slide in slides:
        if isinstance(slide, dict):
            paths.append(str(slide.get("path") or ""))
        else:
            paths.append(str(slide))
    return [p for p in paths if p]


def _caption_from_slides(carousel: dict) -> str:
    parts = []
    for slide in carousel.get("slides") or []:
        caption = slide.get("caption") if isinstance(slide, dict) else ""
        if caption:
            parts.append(str(caption))
    return "\n\n".join(parts)


def _upload_photo(page_id: str, token: str, path: str) -> str:
    url = f"{GRAPH}/{page_id}/photos"
    is_url = path.startswith("http")
    if is_url:
        payload = {"access_token": token, "published": "false", "url": path}
        response = requests.post(url, data=payload, timeout=60)
    else:
        if not Path(path).exists():
            raise FileNotFoundError(path)
        with open(path, "rb") as handle:
            files = {"source": handle}
            payload = {"access_token": token, "published": "false"}
            response = requests.post(url, data=payload, files=files, timeout=120)
    if response.status_code != 200:
        raise RuntimeError(f"photo upload {response.status_code}: {response.text[:400]}")
    data = response.json()
    media_id = data.get("id") or data.get("media_fbid") or data.get("post_id")
    if not media_id:
        raise RuntimeError(f"photo upload returned no id: {data}")
    return str(media_id)


def main() -> None:
    page_id = os.environ.get("FB_PAGE_ID")
    token = os.environ.get("FB_PAGE_ACCESS_TOKEN") or os.environ.get("IG_ACCESS_TOKEN")
    if not page_id or not token:
        print("❌ FB_PAGE_ID and FB_PAGE_ACCESS_TOKEN (or IG_ACCESS_TOKEN) must be set.")
        sys.exit(1)

    carousel = _load_carousel()
    bundle_id = str(carousel.get("post_id") or "")
    caption = str(carousel.get("post_caption") or "").strip()
    if not caption and Path("caption.txt").exists():
        caption = Path("caption.txt").read_text(encoding="utf-8").strip()
    if not caption:
        caption = _caption_from_slides(carousel)
    if not caption:
        print("❌ carousel.json has no post_caption and no slide captions.")
        sys.exit(1)
    if not bundle_id:
        print("❌ carousel.json has no post_id; cannot record the Facebook post.")
        sys.exit(1)

    try:
        state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}
    except Exception:
        state = {}
    try:
        ledger = json.loads(LEDGER.read_text(encoding="utf-8")) if LEDGER.exists() else []
    except Exception:
        ledger = []
    if not isinstance(ledger, list):
        ledger = []
    if bundle_id in {str(x) for x in ledger}:
        print(f"⏭️ Facebook carousel for {bundle_id} already posted; skipping.")
        return

    paths = _slide_paths(carousel)
    if len(paths) != 5:
        print(f"❌ Expected 5 slides, found {len(paths)}.")
        sys.exit(1)

    media_ids = []
    for path in paths:
        print(f"⏫ Uploading {path}...")
        media_ids.append(_upload_photo(page_id, token, path))

    feed_payload = {
        "message": caption,
        "attached_media": json.dumps([{"media_fbid": media_id} for media_id in media_ids]),
        "access_token": token,
    }
    print("📤 Publishing Facebook carousel feed...")
    response = requests.post(f"{GRAPH}/{page_id}/feed", data=feed_payload, timeout=120)
    if response.status_code != 200:
        print(f"❌ Facebook feed error {response.status_code}: {response.text[:800]}")
        sys.exit(1)
    data = response.json()
    post_id = data.get("id")
    if not post_id:
        print(f"❌ Facebook feed returned no post id: {data}")
        sys.exit(1)
    print(f"✅ Successfully posted Facebook carousel! Post ID: {post_id}")

    # Record the source bundle, not the feed id, so the normal dedupe logic skips it.
    _mark_facebook_posted(bundle_id)
    ledger.append(bundle_id)
    LEDGER.write_text(json.dumps(sorted({str(x) for x in ledger}), indent=2) + "\n", encoding="utf-8")
    print(f"Recorded Facebook carousel for {bundle_id} in {LEDGER.name}.")


if __name__ == "__main__":
    main()
