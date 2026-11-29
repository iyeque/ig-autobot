#!/usr/bin/env python3
"""
LinkedIn image branding step.
Uses bot.py's actual add_static_text_overlay + apply_logo_watermark.
Reads active bundle image, applies branding, writes output.jpg.
"""
import os
import sys
import json
import shutil

# Prevent .env double-load noise
os.environ.pop('LOADED_ENV', None)

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
state_path = os.path.join(project_root, 'state.json')

with open(state_path) as f:
    state = json.load(f)


def _latest_bundle(s: dict) -> dict:
    """Resolve a bundle when the standard publisher consumed active_bundle.

    Carousel runs reuse the most recent posted bundle; the main publisher
    deliberately leaves active_bundle empty after consumption, so requiring
    it here made every manual LinkedIn carousel run fail with brand_failed.
    """
    active = s.get("active_bundle") or {}
    if active:
        return active
    queue = s.get("content_queue") or []
    if queue:
        return queue[-1]
    posted = s.get("posted_bundle_content") or {}
    if posted:
        keys = [k for k in posted if str(k).isdigit()]
        if keys:
            return posted[max(keys, key=lambda k: int(k))] or {}
    return {}


active = _latest_bundle(state)
if not active:
    sys.exit("No active or posted bundle in state.json")

# Resolve source image: prefer clean, but also check disk for clean fallback
image_rel = active.get("image_clean") or active.get("image")
if not image_rel:
    sys.exit("No image or image_clean in active_bundle")

# If we fell back to the branded image, check if a clean version exists on disk
if not active.get("image_clean"):
    clean_candidate = image_rel.replace(".jpg", "_clean.jpg")
    for c in [clean_candidate, os.path.join(project_root, clean_candidate)]:
        if os.path.exists(c):
            image_rel = c
            print(f"↩️ Using clean file from disk: {c}")
            break

src = None
for c in [image_rel, os.path.join(project_root, image_rel)]:
    if os.path.exists(c):
        src = c
        break
if not src:
    sys.exit(f"Source not found: {image_rel}")

print(f"Source: {src} ({os.path.getsize(src)} bytes)")

# Overlay text: prefer actual caption hook, NOT generic series title.
# Priority: captions.linkedin → master_reflection → post title (last resort)
text = ""

# 1. LinkedIn caption — first meaningful line (>10 chars, not just hashtags)
caps = active.get("captions") or {}
li_caption = caps.get("linkedin", "") or ""
for line in li_caption.split("\n"):
    line = line.strip()
    if line and len(line) > 10 and not line.startswith("#"):
        # Use first meaningful segment (~80 chars max for overlay fit)
        text = line[:80].rsplit(" ", 1)[0]  # break at word boundary
        break

# 2. Master reflection — first meaningful line
if not text:
    refl = (active.get("master_reflection") or "").strip()
    for line in refl.split("\n"):
        line = line.strip()
        if line and len(line) > 10:
            # Same truncation: first ~80 chars at word boundary
            text = line[:80].rsplit(" ", 1)[0]
            break

# 3. Post title (last resort only — generic series title is wrong for overlay)
if not text:
    post_id = active.get("post_id")
    if post_id:
        pp = os.path.join(project_root, "posts.json")
        if os.path.exists(pp):
            with open(pp) as f:
                for p in json.load(f).get("posts", []):
                    if p.get("id") == post_id and p.get("title"):
                        text = p["title"]
                        break
print(f"Overlay text: {text or '(none)'}")

# --- Import bot.py functions (won't trigger main()) ---
sys.path.insert(0, project_root)
import importlib.util
spec = importlib.util.spec_from_file_location('bot', os.path.join(project_root, 'bot.py'))
assert spec is not None and spec.loader is not None
bot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bot)

add_static_text_overlay = bot.add_static_text_overlay
apply_logo_watermark = bot.apply_logo_watermark

# --- Copy source to output.jpg, then brand the copy ---
out_path = os.path.join(project_root, "output.jpg")
shutil.copy(src, out_path)
print(f"Copied source to output.jpg ({os.path.getsize(out_path)} bytes)")

# Apply branding to output.jpg (bot.py functions modify in-place)
add_static_text_overlay(out_path, text)
print(f"✓ Text overlay applied: '{text}' (bot.py)")

apply_logo_watermark(out_path)
print("✓ Logo watermark applied (bot.py)")

size = os.path.getsize(out_path)
print(f"✓ output.jpg final: {size} bytes")
print("Done.")
