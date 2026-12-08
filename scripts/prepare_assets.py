#!/usr/bin/env python3
import os
import json
import sys
import argparse
import shutil
import subprocess
import requests
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from shared_utils import load_state, save_state, is_platform_posted, required_platforms, clean_caption_formatting, is_bundle_consumed_for_platform


def upload_to_catbox(local_path: str) -> str | None:
    """Upload an image to catbox.moe and return the public URL."""
    try:
        with open(local_path, "rb") as f:
            r = requests.post(
                "https://catbox.moe/user/api.php",
                data={"reqtype": "fileupload"},
                files={"fileToUpload": (os.path.basename(local_path), f, "image/jpeg")},
                # NOTE: do NOT spoof browser User-Agent/Referer/Origin here.
                # Catbox's bot protection returns an EMPTY response for those
                # headers (upload silently fails); a plain requests UA works.
                timeout=60,
            )
        r.raise_for_status()
        url = r.text.strip()
        if url.startswith("http"):
            print(f"Uploaded {os.path.basename(local_path)} -> {url}")
            return url
        print(f"Unexpected catbox response for {local_path}: {url}")
    except Exception as exc:
        print(f"Warning: catbox upload failed for {local_path}: {exc}")
    return None


def _bundle_consumed_for_platform(bundle: dict, platform: str, state: dict, state_path: str) -> bool:
    if not isinstance(bundle, dict):
        return False

    if is_bundle_consumed_for_platform(bundle, platform, state_path, state):
        return True

    post_id = bundle.get("post_id")
    bundle_posted = platform in (bundle.get("platforms_posted") or [])
    if bundle_posted:
        return True

    platform_history = state.get("platform_posted_bundles", {})
    if post_id and post_id in platform_history.get(platform, []):
        return True

    required = required_platforms(state_path)
    posted = bundle.get("platforms_posted", [])
    if not required:
        return False

    return all(
        p in posted or (post_id and post_id in platform_history.get(p, []))
        for p in required
    )


def _select_next_bundle_for_platform(state: dict, platform: str, state_path: str):
    active = state.get("active_bundle")
    if isinstance(active, dict) and not _bundle_consumed_for_platform(active, platform, state, state_path):
        return active, list(state.get("content_queue", []))

    queue = list(state.get("content_queue", []))
    chosen_index = None
    for index, candidate in enumerate(queue):
        if not _bundle_consumed_for_platform(candidate, platform, state, state_path):
            chosen_index = index
            break

    if chosen_index is not None:
        chosen = queue.pop(chosen_index)
        return chosen, queue

    return None, queue


def _carousel_slide_exists(src: str, state_dir: Path) -> bool:
    if os.path.isabs(src):
        return Path(src).exists()
    candidates = [state_dir / src, Path(src)]
    if state_dir not in (Path("."), Path("")):
        candidates.append(state_dir / Path(src).name)
    return any(c.exists() for c in candidates)


def _load_usable_carousel_manifest(state_dir: Path, active: dict) -> list[str]:
    """Return slide paths only from a dict manifest for THIS post.

    The carousel generator writes a dict with post_id. Legacy list-format
    manifests and manifests for another post are stale: loading them
    republished last week's slides under today's caption. Remove them so
    the next run regenerates instead of silently repeating.
    """
    state_dir = Path(state_dir)
    carousel_json = state_dir / "carousel.json"
    if not carousel_json.exists():
        return []
    try:
        raw = json.loads(carousel_json.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"⚠ Could not read carousel.json: {e} — removing it")
        try:
            carousel_json.unlink()
        except OSError:
            pass
        return []

    if not isinstance(raw, dict):
        print("⚠ Removing legacy list-format carousel.json (no post_id); regenerate a carousel.")
        try:
            carousel_json.unlink()
        except OSError:
            pass
        return []

    manifest_post_id = str(raw.get("post_id") or "")
    active_post_id = str(active.get("post_id") or "")
    if manifest_post_id != active_post_id:
        print(
            f"Removing carousel.json for post {manifest_post_id or 'unknown'} — "
            f"active bundle is post {active_post_id or 'unknown'}"
        )
        try:
            carousel_json.unlink()
        except OSError:
            pass
        return []

    slides = raw.get("slides") or []
    paths = [s.get("path", "") if isinstance(s, dict) else str(s) for s in slides]
    paths = [p for p in paths if p]
    if not paths:
        print("⚠ carousel.json has no usable slides — removing it")
        try:
            carousel_json.unlink()
        except OSError:
            pass
        return []

    missing = [p for p in paths if not _carousel_slide_exists(p, state_dir)]
    if missing:
        print(f"⚠ {len(missing)} carousel slide(s) missing — removing carousel.json")
        try:
            carousel_json.unlink()
        except OSError:
            pass
        return []

    return paths


def _platform_policy(platform: str) -> dict:
    """Return asset prep policy for a given platform."""
    platform = platform.lower()
    # Standard platforms: static image + optional reel
    if platform in {"instagram", "threads", "bluesky", "linkedin", "youtube"}:
        return {
            "use_static_image": True,
            "use_reel": platform in {"instagram", "youtube", "threads"},
            "caption_style": "short" if platform in {"threads", "bluesky", "youtube"} else "long",
            "cta_mode": "linkedin" if platform == "bluesky" else "none",
        }
    # Pinterest: static image only
    if platform == "pinterest":
        return {
            "use_static_image": True,
            "use_reel": False,
            "caption_style": "short",
            "cta_mode": "none",
        }
    # Fallback for unknown platforms
    return {
        "use_static_image": True,
        "use_reel": False,
        "caption_style": "long",
        "cta_mode": "none",
    }


def _apply_platform_tailoring(caption: str, platform: str) -> str:
    platform = platform.lower()
    text = (caption or "").strip()
    if not text:
        return text

    if platform == "instagram":
        if len(text) > 2200:
            text = text[:2197].rstrip() + "..."
        return text

    if platform == "threads":
        if len(text) > 420:
            text = text[:417].rstrip() + "..."
        return text

    if platform == "bluesky":
        suffix = "\n\nWant to read more?... check out my LinkedIn"
        if suffix not in text:
            text = text.rstrip() + suffix
        if len(text) > 280:
            text = text[:277].rstrip() + "..."
        return text

    if platform == "youtube":
        if len(text) > 400:
            text = text[:397].rstrip() + "..."
        return text

    if platform == "linkedin":
        if len(text) > 1800:
            text = text[:1797].rstrip() + "..."
        return text

    return text


def _instagram_format_for_weekday(weekday: int) -> str:
    weekday = int(weekday) % 7
    # Reel every day for the DAILY publisher. Carousels are a separate content
    # item posted by the dedicated master_carousel.yml (Mon/Wed/Fri) under the
    # instagram_carousel dedupe key, so both a reel and a carousel can publish
    # on the same day without colliding. Sunday used to be a static image; it
    # is now a reel too. An explicit carousel override (env flag / bundle
    # marked carousel) still wins for the dedicated workflow.
    return "reel"


def prepare():
    parser = argparse.ArgumentParser()
    parser.add_argument("--platform", required=True)
    parser.add_argument("--bundle", help="Legacy support (ignored in queue mode)")
    parser.add_argument("--state_path", default="state.json", help="Path to state.json")
    args = parser.parse_args()
    platform = args.platform.lower()
    state_path = args.state_path
    state_dir = os.path.dirname(state_path) or "."

    if not os.path.exists(state_path):
        print(f"Error: {state_path} not found.")
        sys.exit(1)

    # Normalize any Windows-style backslashes in paths to forward slashes.
    # This prevents stale GitHub Actions states from failing on Linux runners.
    _fixed_paths = False
    def _normalize_paths(obj):
        global _fixed_paths
        if isinstance(obj, dict):
            for k, v in list(obj.items()):
                if isinstance(v, str) and chr(92) in v:
                    obj[k] = v.replace(chr(92), "/")
                    _fixed_paths = True
                else:
                    _normalize_paths(v)
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                if isinstance(v, str) and chr(92) in v:
                    obj[i] = v.replace(chr(92), "/")
                    _fixed_paths = True
                else:
                    _normalize_paths(v)
    _normalize_paths(state := load_state(state_path))
    if _fixed_paths:
        save_state(state, state_path)

    # Ensure we are operating on the freshest remote state to avoid stale skips.
    if os.environ.get("GITHUB_ACTIONS") == "true":
        try:
            # Stash any unstaged changes first
            subprocess.run(["git", "stash", "--include-untracked"], check=False, capture_output=True, text=True)
            result = subprocess.run(
                ["git", "fetch", "origin"], check=False, capture_output=True, text=True,
            )
            result = subprocess.run(
                ["git", "reset", "--hard", "origin/master"], check=False, capture_output=True, text=True,
            )
            print(result.stdout)
            if result.returncode != 0:
                print(f"Git reset failed with code {result.returncode}")
                print(result.stderr)
            # Pop stash
            subprocess.run(["git", "stash", "pop"], check=False, capture_output=True, text=True)
        except Exception as pull_exc:
            print(f"Git sync exception: {pull_exc}")

    state = load_state(state_path)

    # --- Normalize active_bundle: allow string ID or dict ---
    active = state.get("active_bundle")
    if isinstance(active, str):
        queue = state.get("content_queue", [])
        found = next((item for item in queue if item.get("post_id") == active), None)
        if found is None:
            print(f"Active bundle id {active} not found in queue. Clearing.")
            state["active_bundle"] = None
            active = None
            save_state(state, state_path)
        else:
            active = found
            state["active_bundle"] = active
            save_state(state, state_path)

    # --- Self-healing: clear stale active bundle when all required platforms are already posted ---
    if active and isinstance(active, dict):
        required = required_platforms(state_path)
        posted = active.get("platforms_posted", [])
        if all(p in posted for p in required):
            print(f"Active bundle {active.get('post_id')} already fully posted. Clearing.")
            state["active_bundle"] = None
            active = None
            save_state(state, state_path)

    # --- Queue Management ---
    from_posted_fallback = False
    if not active:
        queue = list(state.get("content_queue", []))
        if not queue:
            # Fallback: most recently posted bundle. The carousel flow runs
            # Mon/Wed/Fri, long after the daily gen consumed the queue —
            # exiting here (even 0) silently killed every carousel publish.
            # If a carousel.json was just generated for this bundle, mark
            # the entry as a carousel so its caption comes from carousel.json.
            pbc = state.get("posted_bundle_content") or {}
            if not pbc:
                print(f"Content queue in {state_path} is empty. Nothing to prepare.")
                sys.exit(0)
            def _num(key):
                digits = "".join(ch for ch in str(key) if ch.isdigit())
                return int(digits) if digits else 0
            latest_key = max(pbc.keys(), key=_num)
            latest = pbc[latest_key] or {}
            active = dict(latest)
            active["post_id"] = latest.get("post_id") or latest_key
            cj = os.path.join(state_dir, "carousel.json")
            if os.path.exists(cj):
                try:
                    with open(cj, "r", encoding="utf-8") as f:
                        cdata = json.load(f)
                    if isinstance(cdata, dict) and str(cdata.get("post_id")) == str(active.get("post_id")):
                        active["format"] = "carousel"
                except Exception:
                    pass
            print(f"↩ Queue empty — using most recent posted bundle {latest_key} for {platform.upper()} (in-memory, not persisted).")
            from_posted_fallback = True
        else:
            active, queue = _select_next_bundle_for_platform(state, platform, state_path)
            if not active:
                print(f"Content queue in {state_path} has only already-posted bundles for {platform.upper()}. Clearing.")
                state["content_queue"] = []
                save_state(state, state_path)
                sys.exit(0)

        if from_posted_fallback:
            # In-memory fallback only — do NOT persist a posted bundle as
            # active_bundle (would confuse the daily gen/publish cycle).
            pass
        else:
            state["active_bundle"] = active
            state["content_queue"] = queue
            save_state(state, state_path)
            print(f"Pulled bundle {active.get('post_id')} from queue for {platform.upper()}. Remaining: {len(queue)}")

    if isinstance(active, int):
        # active_bundle stored as bare int — look it up in queue or state
        found = None
        for b in state.get("content_queue", []):
            if isinstance(b, dict):
                if b.get("post_id") == active:
                    found = b
                    break
            elif b == active:
                found = {"post_id": b}
                break
        if found:
            active = found
            state["active_bundle"] = found
            save_state(state, state_path)
        else:
            # Int not in queue: pull next from queue instead
            queue = list(state.get("content_queue", []))
            if queue:
                active = queue.pop(0) if isinstance(queue[0], dict) else {"post_id": queue.pop(0)}
                state["active_bundle"] = active
                state["content_queue"] = queue
                save_state(state, state_path)
                print(f"Pulled bundle {active.get('post_id')} from queue for {platform.upper()}. Remaining: {len(queue)}")
            else:
                print(f"Error: active_bundle {active} not found and queue is empty.")
                sys.exit(1)

    if not isinstance(active, dict):
        print("Error: active_bundle is not a valid dict.")
        sys.exit(1)

    # Never re-prepare a platform that already posted this bundle.
    # Removed redundant skip guard; publishers handle skip logic themselves.

    print(f"[{state_path}] Preparing assets from bundle: {active.get('post_id')}")

    bundle_format = (active.get('format') or 'image').lower()
    # Determine required media based on bundle format/content
    if bundle_format == 'reel':
        media_required = {"reel"}
        media_optional = {"image", "story"}
    elif bundle_format == 'carousel':
        media_required = {"image"}
        media_optional = {"reel", "story"}
    else:
        media_required = {"image"}
        media_optional = {"reel", "story"}
    # --- Preserve freshly-generated carousel.json from the generate step ---
    # generate_carousel_from_bundle.py runs before this step and creates
    # carousel.json with slides for the active bundle. Don't let the stale
    # cleanup below delete it — load those slides instead of falling back
    # to old slides from the images/ directory.
    generated_carousel_paths = []
    carousel_post_caption = ""
    carousel_json_path = os.path.join(state_dir, "carousel.json")
    if os.path.exists(carousel_json_path):
        try:
            with open(carousel_json_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict) and raw.get("slides"):
                generated_carousel_paths = [s.get("path", "") for s in raw.get("slides", []) if isinstance(s, dict)]
                carousel_post_caption = str(raw.get("post_caption") or "").strip()
                print(f"↩️ Loaded {len(generated_carousel_paths)} carousel slides from generate step (preserved carousel.json)")
            elif isinstance(raw, list) and raw:
                generated_carousel_paths = [p for p in raw if isinstance(p, str)]
                print(f"↩️ Loaded {len(generated_carousel_paths)} carousel slides from generate step (list format)")
        except Exception as e:
            print(f"⚠ Could not read carousel.json from generate step: {e}")

    # Clear stale artifacts, but preserve files that belong to the active bundle.
    # The stale cleanup must not remove current-bundle media, otherwise the
    # Clear stale artifacts before copying new ones to prevent old posts from persisting.
    # IMPORTANT: only remove stale files that are NOT the current active bundle's media.
    # The active bundle's image/reel/story files are copied in the block below (lines 367+),
    # so deleting them here first would make the copy fail.
    stale = ["output.jpg", "caption.txt"]
    for fname in stale:
        p = os.path.join(state_dir, fname)
        if os.path.exists(p):
            os.remove(p)
            print(f"Removed stale {fname}")

    # Handle reel.mp4 carefully: only remove if it's NOT the file the active bundle references.
    reel_field = active.get("reel")
    reel_basename = os.path.basename(reel_field) if reel_field else "reel.mp4"
    if reel_field:
        # Active bundle has a reel — preserve whatever file it references
        reel_candidate = os.path.join(state_dir, reel_basename)
        if os.path.exists(reel_candidate):
            print(f"Preserved active-bundle reel: {reel_candidate}")
        # Remove any OTHER reel.mp4 that might be a leftover from a previous bundle
        orphan = os.path.join(state_dir, "reel.mp4")
        if orphan != reel_candidate and os.path.exists(orphan):
            os.remove(orphan)
            print("Removed orphan reel.mp4 (belongs to a previous bundle)")
    else:
        # No reel in active bundle — safe to remove any leftover
        orphan = os.path.join(state_dir, "reel.mp4")
        if os.path.exists(orphan):
            os.remove(orphan)
            print("Removed stale reel.mp4 (no active reel)")

    # Same careful handling for story.jpg. Every IG post must have a story, so
    # when the bundle's dedicated story file was never rendered (the
    # orchestrator records images/story_<ts>.jpg but nothing writes it), use
    # the post image instead of shipping no story at all.
    story_field = active.get("story")
    story_basename = os.path.basename(story_field) if story_field else "story.jpg"
    story_candidate = os.path.join(state_dir, story_basename)
    post_img = active.get("image")
    post_candidate = os.path.join(state_dir, os.path.basename(post_img)) if post_img else ""

    if story_field and os.path.exists(story_candidate):
        print(f"Preserved active-bundle story: {story_candidate}")
    else:
        if story_field:
            print(f"⚠ Active-bundle story missing: {story_candidate} — using post image")
        orphan_s = os.path.join(state_dir, "story.jpg")
        if os.path.exists(orphan_s):
            os.remove(orphan_s)
            print("Removed stale story.jpg (belongs to a previous bundle)")
        if post_candidate and os.path.exists(post_candidate):
            shutil.copy(post_candidate, orphan_s)
            print(f"Using post image as story: {post_candidate} -> story.jpg")
    # Note: carousel.json is NOT in the stale list above — it's preserved
    # for the carousel loading logic below. The carousel/ dir is still cleaned.
    carousel_dir = os.path.join(state_dir, "carousel")
    # A cached carousel.json can point at carousel/slide_N.jpg. Deleting the
    # directory here would destroy the very files the copy step needs, so
    # keep it when the manifest references paths inside it.
    _preserve_carousel_dir = False
    _cj = os.path.join(state_dir, "carousel.json")
    if os.path.exists(_cj):
        try:
            with open(_cj, "r", encoding="utf-8") as f:
                _raw = json.load(f)
            if isinstance(_raw, dict):
                _paths = [s.get("path", "") for s in (_raw.get("slides") or []) if isinstance(s, dict)]
            elif isinstance(_raw, list):
                _paths = [str(p) for p in _raw]
            else:
                _paths = []
            _dir_norm = os.path.normpath(carousel_dir) + os.sep
            _preserve_carousel_dir = any(
                not os.path.isabs(p)
                and os.path.normpath(os.path.join(state_dir, p)).startswith(_dir_norm)
                for p in _paths
            )
        except Exception:
            _preserve_carousel_dir = False
    if os.path.isdir(carousel_dir) and not _preserve_carousel_dir:
        shutil.rmtree(carousel_dir, ignore_errors=True)
        print("Removed stale carousel/")

    media_map = {
        "image": "output.jpg",
        "reel": "reel.mp4",
        "story": "story.jpg",
    }

    # The publisher uploads the reel from the Pages URL
    # <base>/reels/reel.mp4 (see scripts/publish.py), but media_map copies it to
    # the repo root as ./reel.mp4. That mismatch meant every publish uploaded
    # whatever stale file sat at reels/reel.mp4 — the fresh reel was committed
    # to ./reel.mp4 and never reached the URL the uploader reads.
    # Copy the reel to BOTH locations so the Pages URL is always current.
    media_map_extra = {
        "reel": os.path.join("reels", "reel.mp4"),
    }

    # Wilma-specific: also copy image into forwilma/images/ with a stable name
    # so the next run can find it even though output.jpg is .gitignore'd.
    is_wilma = "forwilma" in state_path
    wilma_image_copied = False
    if is_wilma and media_map.get("image"):
        src = active.get("image")
        if src:
            target_dir = os.path.join(state_dir, "images")
            os.makedirs(target_dir, exist_ok=True)
            stable_name = f"latest_{platform}_{active.get('post_id', 'unknown')}.jpg"
            target_path = os.path.join(target_dir, stable_name)
            candidates = [
                src,
                os.path.join(state_dir, src),
                os.path.join(state_dir, os.path.basename(src)),
            ]
            for cand in candidates:
                if os.path.exists(cand):
                    shutil.copy(cand, target_path)
                    print(f" Copied {cand} -> {target_path} (wilma stable image)")
                    wilma_image_copied = True
                    break
            if not wilma_image_copied:
                print(f" Warning: wilma stable image source '{src}' not found; skipping copy.")

    # Resolve and copy media files into state_dir.
    # For optional media (reel, story): try local candidates first, then
    # fall back to downloading from the GitHub Pages URL if available.
    # For required media (image): local copy only.
    for key, local_name in media_map.items():
        src = active.get(key)
        if not src:
            if key in media_optional:
                print(f"⚠ Optional media '{key}' not specified for bundle {active.get('post_id')}; skipping.")
            else:
                print(f"❌ Required media '{key}' missing for bundle {active.get('post_id')}; aborting.")
                sys.exit(1)
            continue

        target_path = os.path.join(state_dir, local_name)
        copied = False

        if key in media_optional:
            # --- Optional media: local candidates then Pages URL fallback ---
            local_candidates = [
                src,
                os.path.join(state_dir, src),
                os.path.join(state_dir, os.path.basename(src)),
            ]
            for cand in local_candidates:
                if copied or not os.path.exists(cand):
                    continue
                try:
                    if os.path.realpath(cand) == os.path.realpath(target_path):
                        print(f"⚠ Skipped copy {cand} -> {target_path} (same file)")
                        copied = True
                        continue
                except OSError:
                    pass
                shutil.copy(cand, target_path)
                print(f"Copied {cand} -> {target_path}")
                copied = True
                break

            if not copied:
                # Fallback: try downloading from GitHub Pages
                base_url = "https://iyeque.github.io/ig-autobot/"
                remote_path = src.replace("\\", "/")
                # Strip leading ./ if present
                while remote_path.startswith("./"):
                    remote_path = remote_path[2:]
                pages_url = base_url + remote_path
                print(f"  Optional media '{key}' not found locally; trying Pages URL: {pages_url}")
                try:
                    resp = requests.get(pages_url, timeout=30, stream=True)
                    if resp.status_code == 200:
                        with open(target_path, "wb") as f:
                            for chunk in resp.iter_content(chunk_size=8192):
                                f.write(chunk)
                        print(f"  Downloaded {key} from Pages: {pages_url} -> {target_path}")
                        copied = True
                    else:
                        print(f"  Pages URL returned {resp.status_code}: {pages_url}")
                except Exception as e:
                    print(f"  Failed to download {key} from Pages: {e}")

            if not copied:
                print(f"⚠ Optional media '{key}' ({src}) not found locally or on Pages; skipping.")
            continue

        # --- Required media (image): local copy only ---
        local_candidates = [
            src,
            os.path.join(state_dir, src),
            os.path.join(state_dir, os.path.basename(src)),
        ]
        for cand in local_candidates:
            if copied or not os.path.exists(cand):
                continue
            try:
                if os.path.realpath(cand) == os.path.realpath(target_path):
                    print(f"⚠ Skipped copy {cand} -> {target_path} (same file)")
                    copied = True
                    continue
            except OSError:
                pass
            shutil.copy(cand, target_path)
            print(f"Copied {cand} -> {target_path}")
            copied = True
            break

        if not copied:
            print(f"❌ Critical: Required media '{key}' ({src}) not found for bundle {active.get('post_id') or state.get('active_bundle', {}).get('post_id')}.")
            print(f"   Tried candidates: {local_candidates}")
            sys.exit(1)

    # Mirror the reel to the path the publisher actually uploads from.
    # publish.py builds its URL as <base>/reels/reel.mp4, so a copy that only
    # lands at ./reel.mp4 is never seen by the uploader — it keeps serving the
    # previous bundle's file from reels/reel.mp4.
    for key, extra_rel in media_map_extra.items():
        primary = os.path.join(state_dir, media_map[key])
        extra_path = os.path.join(state_dir, extra_rel)
        if os.path.exists(primary):
            os.makedirs(os.path.dirname(extra_path), exist_ok=True)
            try:
                if os.path.realpath(primary) != os.path.realpath(extra_path):
                    shutil.copy(primary, extra_path)
                    print(f"Mirrored {primary} -> {extra_path} (publisher upload path)")
            except OSError as e:
                print(f"⚠ Could not mirror {key} to {extra_path}: {e}")

    policy = _platform_policy(platform)

    # --- Instagram weekly cadence ---
    if platform.lower() == "instagram":
        env_override = os.environ.get("INSTAGRAM_CAROUSEL_WORKFLOW", "").strip().lower()
        # Only an EXPLICIT carousel signal overrides the weekday cadence:
        # the dedicated carousel workflow's env flag, or a bundle the carousel
        # publisher marked format=carousel. A committed/stale carousel.json is
        # NOT a signal — it used to force carousel on EVERY day (even reel and
        # static days), so reels never posted and stale slides were reused.
        if env_override == "1" or bundle_format == "carousel":
            today_format = "carousel"
        else:
            today_format = _instagram_format_for_weekday(datetime.utcnow().weekday())
        print(f"Instagram weekly cadence for today: {today_format}")
        if today_format == "reel":
            policy["use_carousel"] = False
            policy["use_reel"] = True
            policy["use_static_image"] = False
        elif today_format == "carousel":
            policy["use_carousel"] = True
            policy["use_reel"] = False
            policy["use_static_image"] = False
        else:
            policy["use_carousel"] = False
            policy["use_reel"] = False
            policy["use_static_image"] = True

        # Write the day's format to instagram_format.txt so the publisher
        # (publish.py) can read it. The carousel workflow sets the
        # INSTAGRAM_CAROUSEL_WORKFLOW env var and also writes "carousel"
        # explicitly below; the main daily poster reads whatever is here.
        format_marker_path = os.path.join(state_dir, "instagram_format.txt")
        with open(format_marker_path, "w", encoding="utf-8") as f:
            f.write(today_format)
        print(f"Wrote instagram_format.txt = {today_format}")
    carousel_paths = active.get("carousel") or generated_carousel_paths or []

    # Fallback: only a dict-format carousel.json for THIS post is usable.
    # Legacy list-format manifests (and manifests for another post) are
    # removed/ignored — otherwise a stale carousel is republished with a
    # new caption.
    if not carousel_paths:
        carousel_paths = _load_usable_carousel_manifest(state_dir, active)
        if carousel_paths:
            print(
                f"↩️ Loaded {len(carousel_paths)} carousel slides from carousel.json "
                f"for post {active.get('post_id')}"
            )

    # --- Prepare carousel slides if available ---
    # prepare_assets handles carousel for ALL platforms when carousel.json exists.
    # The platform policy (use_carousel) still controls whether the publisher
    # actually uses them, but the slides should be prepared so they're available.
    if carousel_paths:
        carousel_dir = os.path.join(state_dir, "carousel")
        os.makedirs(carousel_dir, exist_ok=True)
        prepared_paths = []
        for idx, src in enumerate(carousel_paths, start=1):
            target_path = os.path.join(carousel_dir, f"slide_{idx}.jpg")
            # Resolve relative slide paths against THIS brand's state dir first:
            # carousel.json sits next to state.json, so its relative entries
            # belong to that directory. A bare CWD-relative fallback is only safe
            # for the repo-root state — otherwise Wilma resolves the main brand's
            # ./carousel/ and posts the wrong brand's slides.
            if os.path.isabs(src):
                candidates = [src]
            else:
                candidates = [os.path.join(state_dir, src)]
                if state_dir not in (".", ""):
                    candidates.append(os.path.join(state_dir, os.path.basename(src)))
                else:
                    candidates.append(src)
            resolved = next((c for c in candidates if os.path.exists(c)), None)
            if resolved:
                if os.path.normpath(resolved) != os.path.normpath(target_path):
                    shutil.copy(resolved, target_path)
                prepared_paths.append(target_path)
            else:
                print(f"Warning: Carousel slide {idx} ({src}) not found.")
        if prepared_paths:
            carousel_json = os.path.join(state_dir, "carousel.json")
            url_paths = ["carousel/" + os.path.basename(p) for p in prepared_paths]
            with open(carousel_json, "w", encoding="utf-8") as f:
                json.dump(url_paths, f, indent=2)
            print(f"Prepared carousel.json with {len(url_paths)} slides")

            if platform == "instagram":
                hosted_path = os.path.join(state_dir, "carousel_hosted_urls.json")
                if not os.path.exists(hosted_path):
                    hosted_urls = []
                    for p in prepared_paths:
                        url = upload_to_catbox(p)
                        if url:
                            hosted_urls.append(url)
                        else:
                            hosted_urls.append("")
                            print(f"Warning: carousel host upload failed for {p}")
                    with open(hosted_path, "w", encoding="utf-8") as f:
                        json.dump(hosted_urls, f, indent=2)
                    print(f"Wrote {len(hosted_urls)} hosted carousel URLs to {hosted_path}")

    # --- Prepare Caption ---
    # For carousel format the caption must match the slides: slides and
    # post_caption come from ONE narrative in generate_carousel_from_bundle.py.
    # Publishing the bundle's platform caption next to freshly-rendered
    # slides puts two different stories in one post.
    captions = active.get("captions", {})
    if bundle_format == "carousel" and carousel_post_caption:
        raw_caption = carousel_post_caption
        print("Using carousel post_caption for caption.txt")
    elif platform not in captions:
        # Facebook doesn't have its own caption — fall back to Instagram
        if platform == "facebook" and "instagram" in captions:
            raw_caption = clean_caption_formatting(captions.get("instagram") or "")
            print("Using Instagram caption as Facebook fallback")
        else:
            print(f"Error: Caption for platform '{platform}' not found in active bundle.")
            sys.exit(1)
    else:
        raw_caption = clean_caption_formatting(captions.get(platform) or "")
    raw_caption = _apply_platform_tailoring(raw_caption, platform)
    if not raw_caption.strip():
        print(f"⚠ Caption for {platform.upper()} is empty — skipping ready flag to prevent blank post.")
        sys.exit(1)
    if "[Caption generation failed" in raw_caption or "Traceback" in raw_caption:
        print(f"⚠ Caption for {platform.upper()} looks like an error payload — aborting prepare.")
        sys.exit(1)

    caption_path = os.path.join(state_dir, "caption.txt")
    with open(caption_path, "w", encoding="utf-8") as f:
        f.write(raw_caption)
    print(f"Prepared caption.txt for {platform.upper()} at {caption_path}")

    # --- Create Ready Flag ---
    is_wilma = "forwilma" in state_path or "wilma" in platform
    flag_prefix = "wilma_" if is_wilma else ""
    flag_name = f"{flag_prefix}{platform}_ready.flag"
    flag_path = os.path.join(state_dir, flag_name)

    with open(flag_path, "w", encoding="utf-8") as f:
        f.write(str(active.get("timestamp", "")))
    print(f"Created {flag_path}")

    # Keep the prepared bundle ID next to the assets so the Facebook publisher
    # can skip when that exact bundle is already in the Facebook history. This
    # covers the no-active-bundle fallback, which would otherwise repost the
    # latest posted bundle and leave no active_bundle to record the post against.
    if platform.lower() == "facebook":
        bundle_id_path = os.path.join(state_dir, "facebook_bundle_id.txt")
        with open(bundle_id_path, "w", encoding="utf-8") as f:
            f.write(str(active.get("post_id", "")))
        print(f"Created {bundle_id_path}")

    if platform.lower() == "instagram":
        format_marker_path = os.path.join(state_dir, "instagram_format.txt")
        if os.path.exists(format_marker_path):
            try:
                with open(format_marker_path, "r", encoding="utf-8") as f:
                    current = (f.read() or "").strip().lower()
                if current in {"carousel", "reel", "static"}:
                    print(f"Preserved existing Instagram format marker: {current}")
            except Exception:
                pass
        else:
            with open(format_marker_path, "w", encoding="utf-8") as f:
                f.write(_instagram_format_for_weekday(datetime.utcnow().weekday()))
            print(f"Wrote Instagram format marker to {format_marker_path}")

    # Track prep attempts (informational only; posting guard uses platforms_posted).
    # Skipped for the in-memory posted-bundle fallback — its state stays untouched.
    if not from_posted_fallback and state.get("active_bundle"):
        _ab = state["active_bundle"] or {}
        if "platforms_prepared" not in _ab:
            _ab["platforms_prepared"] = []
        if platform not in _ab["platforms_prepared"]:
            _ab["platforms_prepared"].append(platform)

    save_state(state, state_path)
    print(f"Assets ready for {platform.upper()}.")


if __name__ == "__main__":
    prepare()
