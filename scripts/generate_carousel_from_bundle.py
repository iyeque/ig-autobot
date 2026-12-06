#!/usr/bin/env python3
"""
Generate deterministic carousel slides from the active bundle's topic.
Writes carousel.json so the publisher picks it up on carousel days.
"""
import os
import sys
import json
import argparse
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from bot import generate_carousel, generate_wilma_carousel, _build_carousel_narrative


def _carousel_manifest_usable(path: Path, state_dir: Path, post_id: str) -> bool:
    """A cached manifest is reusable only if it belongs to this post and its
    slide files still exist. Publishers delete carousel/ after posting, so a
    stale list-format manifest otherwise makes later runs fall back to a
    single image with missing slides."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if isinstance(data, dict):
        if str(data.get("post_id", "")) != str(post_id):
            return False
        raw_slides = data.get("slides") or []
        slides = [s.get("path", "") if isinstance(s, dict) else str(s) for s in raw_slides]
    elif isinstance(data, list):
        slides = [str(s) for s in data]
    else:
        return False
    if len(slides) != 5 or not all(slides):
        return False
    for src in slides:
        candidates = [Path(src)] if os.path.isabs(src) else [state_dir / src]
        if not any(c.exists() for c in candidates):
            return False
    return True


def _post_number(value: str) -> int:
    digits = "".join(ch for ch in str(value) if ch.isdigit())
    return int(digits) if digits else 0


def _load_used_ids(state_dir: Path) -> set[str]:
    path = state_dir / "carousel_used_post_ids.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return set()
    if isinstance(data, list):
        return {str(x) for x in data if str(x).strip()}
    return set()


def _mark_used(state_dir: Path, post_id: str) -> None:
    key = str(post_id)
    used = _load_used_ids(state_dir)
    if key in used:
        return
    used.add(key)
    try:
        (state_dir / "carousel_used_post_ids.json").write_text(
            json.dumps(sorted(used, key=lambda v: (_post_number(v), v)), indent=2) + "\n",
            encoding="utf-8",
        )
    except Exception as e:
        print(f"⚠ Could not record carousel post id {key}: {e}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--state_path", default="state.json")
    parser.add_argument("--footer", default="M.W.E. WIGMAN | THE NINE STITCHES")
    parser.add_argument("--wilma", action="store_true", help="Use Wilma carousel style")
    args = parser.parse_args()

    state_path = Path(args.state_path)
    if not state_path.exists():
        print(f"❌ State not found: {state_path}")
        sys.exit(1)

    state = json.loads(state_path.read_text(encoding="utf-8"))
    state_dir = state_path.parent if state_path.parent != Path(".") else Path(".")
    active = state.get("active_bundle")
    if not active:
        queue = state.get("content_queue", [])
        if not queue:
            # Fallback: most recently posted bundle, but only if it has not
            # already been used for a carousel. Rehashing the latest post is
            # how a carousel run produces "same slides, new caption" repeats.
            pbc = state.get("posted_bundle_content") or {}
            if pbc:
                latest_key = max(pbc.keys(), key=_post_number)
                latest = pbc[latest_key] or {}
                latest_id = str(latest.get("post_id") or latest_key)
                if latest_id in _load_used_ids(state_dir):
                    print(f"⏭ Most recent post {latest_key} was already used for a carousel; not rehashing it.")
                    print("   No new carousel source — the carousel run will skip.")
                    # Remove any manifest so the publisher cannot fall back to it.
                    carousel_json = state_dir / "carousel.json"
                    if carousel_json.exists():
                        try:
                            carousel_json.unlink()
                        except OSError:
                            pass
                    sys.exit(0)
                active = {
                    "post_id": latest_id,
                    "topic": latest.get("topic") or "",
                    "pillar": latest.get("pillar") or "General",
                    "master_reflection": latest.get("master_reflection") or "",
                    "captions": latest.get("captions") or {},
                }
                print(f"↩ Queue empty — building carousel from most recent post {latest_key}: {str(active['topic'])[:50]}")
            else:
                print("❌ No active bundle, queue, or posted content.")
                sys.exit(0)
        else:
            active = queue[0]
            state["active_bundle"] = active
            state["content_queue"] = queue[1:]
            state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    post_id = active.get("post_id", "unknown")

    # Guard: skip only if carousel.json is current AND its slide files exist.
    carousel_json = state_dir / "carousel.json"
    if carousel_json.exists() and _carousel_manifest_usable(carousel_json, state_dir, post_id):
        _mark_used(state_dir, post_id)
        print(f"⏭️ carousel.json already exists for {post_id}. Skipping generation.")
        sys.exit(0)
    if carousel_json.exists():
        print("♻️ Stale carousel manifest (wrong post or missing slides) — regenerating.")

    # Derive topic from the bundle's caption text if topic/caption_prompt
    # fields are missing — this ensures slides match the actual post content.
    topic = active.get("topic") or active.get("caption_prompt")
    caption_text = active.get("captions", {}).get("linkedin") or active.get("caption", "")
    if not topic and caption_text:
        # Use the first meaningful line of the caption as the topic
        first_lines = []
        for line in caption_text.splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                first_lines.append(line)
            if first_lines:
                break
        topic = " ".join(first_lines[:2]) if first_lines else "Content"
    if not topic:
        topic = "Content"
    pillar = active.get("pillar") or active.get("type") or "General"
    topic_clean = topic.strip().rstrip(".")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print(f"Generating carousel for {post_id}: {topic_clean[:60]}")

    # Build the narrative ONCE. generate_carousel / generate_wilma_carousel
    # each call _build_carousel_narrative internally, and calling it again
    # here produced two separate LLM outputs — the rendered slides and the
    # carousel.json captions disagreed (slide 1 said one thing, the caption
    # said another). One narrative, passed in, drives both.
    style = "wilma" if args.wilma else "dark"
    narrative = _build_carousel_narrative(pillar, topic_clean, style=style)
    slide_texts = list(narrative.get("slides") or [])

    if args.wilma:
        # Primary: Cloudflare backgrounds with Wilma's cream/serif overlay.
        # Returns None when unconfigured/failed -> her existing PIL renderer.
        slides = None
        try:
            from scripts.generate_carousel_cloudflare_wilma import generate_carousel_cloudflare_wilma
            slides = generate_carousel_cloudflare_wilma(
                topic_clean, args.footer, timestamp, slide_texts
            )
        except Exception as _cf_e:
            print(f"  ⚠ Cloudflare Wilma carousel import failed ({_cf_e}) — using PIL fallback.")
        if not slides:
            slides = generate_wilma_carousel(
                pillar, topic_clean, timestamp,
                footer_text=args.footer,
                slides=slide_texts,
            )
    else:
        # Primary: Cloudflare Workers AI backgrounds with an editorial overlay.
        # Returns None when unconfigured/failed, in which case the existing PIL
        # dark quote-card renderer is used unchanged (fallback).
        slides = None
        try:
            from scripts.generate_carousel_cloudflare import generate_carousel_cloudflare
            slides = generate_carousel_cloudflare(
                topic_clean, args.footer, timestamp, slide_texts
            )
        except Exception as _cf_e:
            print(f"  ⚠ Cloudflare carousel import failed ({_cf_e}) — using PIL fallback.")
        if not slides:
            slides = generate_carousel(
                pillar, topic_clean, timestamp,
                footer_text=args.footer,
                slides=slide_texts,
            )

    if not slides:
        print("⚠ Carousel generation returned no slides.")
        sys.exit(0)

    state_dir = state_path.parent if state_path.parent != Path(".") else Path(".")

    # Build structured carousel data: paths + per-slide captions + post caption
    # Store slide paths relative to the state file's OWN directory. carousel.json
    # lives next to state.json and prepare_assets resolves its entries against
    # that directory — storing CWD-relative paths let one brand's slides be
    # picked up for the other (the main brand's ./carousel/ leaked into Wilma).
    rel_paths = [os.path.relpath(p, state_dir) for p in slides]
    per_slide = [
        {"path": p, "caption": slide_texts[i] if i < len(slide_texts) else ""}
        for i, p in enumerate(rel_paths)
    ]
    carousel_data = {
        "post_id": post_id,
        "style": style,
        "post_caption": narrative.get("post_caption", ""),
        "slides": per_slide,
    }
    carousel_json = state_dir / "carousel.json"
    carousel_json.write_text(json.dumps(carousel_data, indent=2), encoding="utf-8")
    _mark_used(state_dir, post_id)
    print(f"✓ Wrote {len(slides)} slides to {carousel_json}")
    print("Slides:", [s["path"] for s in per_slide])

if __name__ == "__main__":
    main()
