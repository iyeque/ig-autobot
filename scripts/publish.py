#!/usr/bin/env python3
import os
import sys
import json
import time
import requests
import base64
import glob
from pathlib import Path
from dotenv import load_dotenv

# Add project root to path to import shared_utils
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from shared_utils import (
    update_state_after_post,
    is_platform_posted,
    get_active_bundle,
    resolve_bundle_media,
    advance_stale_active_bundle,
)

# Load .env from project root if available
dotenv_path = Path(__file__).parent.parent / '.env'
if dotenv_path.exists():
    load_dotenv(dotenv_path=dotenv_path)
    print(f"Loaded .env from {dotenv_path}")

def _get_instagram_preferred_format(state_dir: str | None = None) -> str | None:
    """Return the Instagram format selected for the current day, if a marker exists."""
    marker_path = os.path.join(state_dir or ".", "instagram_format.txt")
    if not os.path.exists(marker_path):
        return None
    try:
        with open(marker_path, "r", encoding="utf-8") as handle:
            value = (handle.read() or "").strip().lower()
        if value in {"carousel", "reel", "static"}:
            return value
    except Exception:
        pass
    return None


def _load_hosted_carousel_urls(state_dir: str | None = None) -> list[str] | None:
    """Return hosted carousel URLs if available, otherwise None."""
    path = os.path.join(state_dir or ".", "carousel_hosted_urls.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            urls = json.load(f)
        if isinstance(urls, list) and urls and all(isinstance(u, str) and u.startswith("http") for u in urls):
            return urls
    except Exception:
        pass
    return None


def check_url_live(url, max_retries=15, delay=20):
    """Checks if the URL is publicly accessible before proceeding."""
    print(f"Checking if {url} is live...")
    for i in range(max_retries):
        try:
            r = requests.head(url, timeout=10, allow_redirects=True)
            if r.status_code == 200:
                print(f"✓ URL is live (Attempt {i+1})")
                return True
            if r.status_code == 404:
                # Some CDNs/Pages serve 404 on HEAD but 200 on GET
                g = requests.get(url, stream=True, timeout=10, allow_redirects=True)
                if g.status_code == 200:
                    g.close()
                    print(f"✓ URL is live via GET fallback (Attempt {i+1})")
                    return True
            print(f"Status {r.status_code} for {url}. Waiting {delay}s... (Attempt {i+1}/{max_retries})")
        except Exception as e:
            print(f"Error checking {url}: {e}. Waiting {delay}s... (Attempt {i+1}/{max_retries})")
        time.sleep(delay)
    return False

def wait_for_media(user_id, creation_id, access_token, max_checks=10, delay=10):
    """Waits for Instagram to finish processing the uploaded media."""
    url = f"https://graph.facebook.com/v18.0/{creation_id}"
    params = {"fields": "status_code", "access_token": access_token}
    
    for i in range(max_checks):
        r = requests.get(url, params=params)
        data = r.json()
        status = data.get("status_code", "UNKNOWN")
        print(f"  Media {creation_id} status: {status}")
        if status == "FINISHED":
            return True
        if status == "ERROR":
            print(f"❌ Instagram media processing error: {data}")
            return False
        time.sleep(delay)
    return False

def publish_single(user_id, image_path, caption, access_token):
    """Publishes a single image post using hosted URL with local binary fallback."""
    local_path = image_path.replace("https://iyeque.github.io/ig-autobot/", "")
    base_url = "https://iyeque.github.io/ig-autobot/"

    # Map local paths to their hosted URLs, matching workflow deploy layout
    if local_path in {"output.jpg", "story.jpg"}:
        hosted_url = base_url + "images/" + local_path.replace("\\", "/")
    elif local_path == "reel.mp4":
        hosted_url = base_url + "reels/reel.mp4"
    else:
        hosted_url = base_url + local_path.replace("\\", "/")

    payload = {
        "caption": caption,
        "access_token": access_token,
        "media_type": "IMAGE",
    }

    try_urls = []
    if image_path.startswith("https://"):
        try_urls.append(("url", image_path, payload | {"image_url": image_path}))
    if hosted_url and not hosted_url.startswith("https://iyeque.github.io/ig-autobot/http"):
        try_urls.append(("hosted", hosted_url, payload | {"image_url": hosted_url}))
    if os.path.exists(local_path):
        binary_payload = dict(payload)
        binary_payload["image_url"] = hosted_url or "https://iyeque.github.io/ig-autobot/" + local_path.replace("\\", "/")
        try_urls.append(("binary", local_path, binary_payload))

    max_retries = 3
    f = None
    for mode, target, req_payload in try_urls:
        files = None
        if mode == "binary":
            try:
                f = open(local_path, "rb")
                files = {"file": (os.path.basename(local_path), f, "image/jpeg")}
            except Exception as e:
                print(f"⚠ Binary open failed for {local_path}: {e}")
                continue
            url = f"https://graph.facebook.com/v18.0/{user_id}/media"
        else:
            url = f"https://graph.facebook.com/v18.0/{user_id}/media"

        for attempt in range(max_retries):
            try:
                if files:
                    r = requests.post(url, data=req_payload, files=files)
                else:
                    r = requests.post(url, data=req_payload)
                res = r.json()
                creation_id = res.get("id")
                if creation_id:
                    if wait_for_media(user_id, creation_id, access_token):
                        return publish_container(user_id, creation_id, access_token)
                    return False
                error = res.get("error", {})
                print(f"❌ Attempt {attempt + 1} failed ({mode}): {res}")
                if (error.get("is_transient") or error.get("code") in [1, 2, 20]) and attempt < max_retries - 1:
                    time.sleep(30)
                    continue
                break
            except Exception as e:
                print(f"❌ Failed to upload image ({mode}): {e}")
                break
            finally:
                if files and f is not None:
                    try:
                        f.close()
                    except Exception:
                        pass
    return False

def publish_story(user_id, image_url, access_token):
    """Publishes an image to Instagram Stories using URL-based upload."""
    print(f"Creating story container for {image_url}")
    url = f"https://graph.facebook.com/v18.0/{user_id}/media"
    payload = {
        "image_url": image_url,
        "media_type": "STORIES",
        "access_token": access_token
    }
    
    max_retries = 3
    for attempt in range(max_retries):
        r = requests.post(url, data=payload)
        res = r.json()
        creation_id = res.get("id")
        if creation_id:
            if wait_for_media(user_id, creation_id, access_token):
                return publish_container(user_id, creation_id, access_token)
            return False
            
        error = res.get("error", {})
        print(f"❌ Story attempt {attempt + 1} failed: {res}")
        if (error.get("is_transient") or error.get("code") in [1, 2, 20]) and attempt < max_retries - 1:
            time.sleep(20)
            continue
        break
    return False


def story_candidates(media, base_url, image_urls=None):
    """Ordered story image URLs: dedicated story first, post image as fallback.

    A story is mandatory for every IG post. The bundle's story asset is often
    missing (or not deployed to Pages yet), so the post image must always be
    available as the next candidate.
    """
    urls = []

    def add(url):
        if not url:
            return
        cleaned = url.replace("\\", "/")
        while cleaned.startswith("./"):
            cleaned = cleaned[2:]
        full = cleaned if cleaned.startswith("http") else base_url + cleaned.lstrip("/")
        if full not in urls:
            urls.append(full)

    add(media.get("story", ""))
    for url in image_urls or []:
        add(url)
    return urls


def publish_story_local(user_id, local_path, access_token, hosted_url=""):
    """Story upload with local binary fallback when the hosted URL is not live."""
    if not local_path or not os.path.exists(local_path):
        print("❌ No local story image for binary fallback.")
        return False
    base_url = "https://iyeque.github.io/ig-autobot/"
    image_url = hosted_url or base_url + "images/" + os.path.basename(local_path)
    print(f"Creating story container from local file {local_path} ({image_url})")
    with open(local_path, "rb") as f:
        r = requests.post(
            f"https://graph.facebook.com/v18.0/{user_id}/media",
            data={"image_url": image_url, "media_type": "STORIES", "access_token": access_token},
            files={"file": (os.path.basename(local_path), f, "image/jpeg")},
        )
    creation_id = r.json().get("id")
    if not creation_id:
        print(f"❌ Story binary upload failed: {r.text[:300]}")
        return False
    if not wait_for_media(user_id, creation_id, access_token):
        return False
    return publish_container(user_id, creation_id, access_token)


def publish_reel_with_name(user_id, video_url, caption, audio_name, access_token):
    """Publishes a Reel (video) post using URL-based upload."""
    print(f"Creating reel container for {video_url} with audio: {audio_name}")
    url = f"https://graph.facebook.com/v18.0/{user_id}/media"
    payload = {
        "media_type": "REELS",
        "video_url": video_url,
        "caption": caption,
        "audio_name": audio_name,
        "access_token": access_token
    }
    
    max_retries = 3
    for attempt in range(max_retries):
        r = requests.post(url, data=payload)
        res = r.json()
        creation_id = res.get("id")
        if creation_id:
            if wait_for_media(user_id, creation_id, access_token, max_checks=25, delay=15):
                return publish_container(user_id, creation_id, access_token)
            return False
            
        error = res.get("error", {})
        print(f"❌ Reel attempt {attempt + 1} failed: {res}")
        if (error.get("is_transient") or error.get("code") in [1, 2, 20]) and attempt < max_retries - 1:
            time.sleep(45)
            continue
        break
    return False

def publish_carousel(user_id, image_urls, caption, access_token):
    """Publishes a carousel post with retries for child items."""
    child_ids = []
    for url in image_urls:
        # Resolve local path for file upload fallback
        local_path = None
        if isinstance(url, str):
            if url.startswith("https://iyeque.github.io/ig-autobot/"):
                stripped = url.replace("https://iyeque.github.io/ig-autobot/", "", 1)
                local_path = stripped.replace("/", os.sep)
            elif url.startswith("./") or url.startswith(".\\"):
                local_path = url[2:]
            # Also check common workspace locations for carousel slides
            if not local_path or not os.path.exists(local_path):
                # Try carousel/ dir (prepare_assets output)
                candidate = os.path.join("carousel", os.path.basename(url))
                if os.path.exists(candidate):
                    local_path = candidate
                # Try images/ dir (generator output)
                if not local_path or not os.path.exists(local_path):
                    for img in glob.glob(os.path.join("images", "*slide*" + os.path.splitext(url)[1])):
                        if os.path.basename(img) == os.path.basename(url):
                            local_path = img
                            break
                # Try raw slide_N.jpg in workspace root carousel dir
                if not local_path or not os.path.exists(local_path):
                    for img in glob.glob(os.path.join("carousel", "slide_*.jpg")):
                        if os.path.basename(img) == os.path.basename(url):
                            local_path = img
                            break

        max_retries = 3
        cid = None
        for attempt in range(max_retries):
            # Carousel child items MUST use image_url (Pages URL).
            # Binary file upload is rejected by IG for carousel children
            # with "(#100) The parameter image_url is required".
            # Always prefer the Pages URL for carousel items.
            if url.startswith("https://"):
                print(f"Creating child item from URL: {url}")
                res = requests.post(
                    f"https://graph.facebook.com/v18.0/{user_id}/media",
                    data={
                        "image_url": url,
                        "is_carousel_item": "true",
                        "access_token": access_token,
                    },
                ).json()
            elif local_path and os.path.exists(local_path):
                # Fallback for non-Pages URLs: try binary upload
                print(f"Creating child item from local file: {local_path}")
                with open(local_path, "rb") as f:
                    res = requests.post(
                        f"https://graph.facebook.com/v18.0/{user_id}/media",
                        data={
                            "is_carousel_item": "true",
                            "access_token": access_token,
                        },
                        files={"file": (os.path.basename(local_path), f, "image/jpeg")},
                    ).json()
            else:
                print(f"Creating child item from URL (no local fallback): {url}")
                res = requests.post(
                    f"https://graph.facebook.com/v18.0/{user_id}/media",
                    data={
                        "image_url": url,
                        "is_carousel_item": "true",
                        "access_token": access_token,
                    },
                ).json()

            cid = res.get("id")
            if cid:
                break

            error = res.get("error", {})
            print(f"❌ Child item attempt {attempt + 1} failed: {res}")
            if (error.get("is_transient") or error.get("code") in [1, 2, 20]) and attempt < max_retries - 1:
                time.sleep(20)
                continue
            break

        if not cid:
            print(f"❌ Failed to create child after retries: {url}")
            return False
        child_ids.append(cid)

    print("Waiting for all child items to be ready...")
    for cid in child_ids:
        if not wait_for_media(user_id, cid, access_token):
            return False

    print("Creating carousel container...")
    payload = {
        "media_type": "CAROUSEL",
        "children": ",".join(child_ids),
        "caption": caption,
        "access_token": access_token
    }
    
    # Retry for carousel container
    max_retries = 3
    for attempt in range(max_retries):
        res = requests.post(f"https://graph.facebook.com/v18.0/{user_id}/media", data=payload).json()
        container_id = res.get("id")
        if container_id:
            print(f"Waiting for carousel container {container_id} to be ready...")
            if wait_for_media(user_id, container_id, access_token):
                return publish_container(user_id, container_id, access_token)
            return False
        
        error = res.get("error", {})
        print(f"❌ Carousel container attempt {attempt + 1} failed: {res}")
        if (error.get("is_transient") or error.get("code") in [1, 2, 20]) and attempt < max_retries - 1:
            time.sleep(30)
            continue
        break
        
    return False

def publish_container(user_id, creation_id, access_token):
    """Final step to publish any media container."""
    print(f"Publishing container {creation_id}...")
    url = f"https://graph.facebook.com/v18.0/{user_id}/media_publish"
    r = requests.post(url, data={
        "creation_id": creation_id,
        "access_token": access_token
    })
    res = r.json()
    if "id" in res:
        print(f"✓ Successfully published! Post ID: {res['id']}")
        update_state_after_post(_IG_DEDUPE_KEY)
        return True
    print(f"❌ Publish failed: {res}")
    return False

_IG_DEDUPE_KEY = "instagram"


def main():
    global _IG_DEDUPE_KEY
    user_id = os.environ.get("IG_USER_ID") or os.environ.get("INSTAGRAM_BUSINESS_ID")
    access_token = os.environ.get("IG_ACCESS_TOKEN") or os.environ.get("INSTAGRAM_ACCESS_TOKEN")
    base_url = "https://iyeque.github.io/ig-autobot/" # Adjust if needed
    flag_path = "instagram_ready.flag"

    if not user_id or not access_token:
        print("❌ Missing IG_USER_ID or IG_ACCESS_TOKEN")
        sys.exit(1)

    # Clear stale post_reel.flag so a leftover flag from a previous
    # carousel run doesn't hijack this post into reel mode.
    if os.path.exists("post_reel.flag"):
        os.remove("post_reel.flag")
        print("✓ Cleared stale post_reel.flag")

    # Detect carousel mode EARLY so the dedupe uses a carousel-specific
    # namespace. A carousel reuses a recent bundle that the daily standard
    # post already consumed under "instagram"; sharing that key made EVERY
    # carousel skip ("already posted for active bundle") even with
    # --allow-duplicate, because this check fires before the format override
    # is read. Carousels are a distinct content item — track them separately.
    _early_fmt = ""
    if os.path.exists("instagram_format.txt"):
        try:
            with open("instagram_format.txt", "r", encoding="utf-8") as _ff:
                _early_fmt = (_ff.read() or "").strip().lower()
        except Exception:
            _early_fmt = ""
    _IG_DEDUPE_KEY = "instagram_carousel" if _early_fmt == "carousel" else "instagram"

    if is_platform_posted(_IG_DEDUPE_KEY):
        if advance_stale_active_bundle():
            return
        print(f"⏭️ Instagram already posted for active bundle ({_IG_DEDUPE_KEY}). Skipping.")
        return

    if not os.path.exists(flag_path):
        if advance_stale_active_bundle():
            return
        print("⏭️ Nothing new to post for Instagram. Skipping.")
        return

    active = get_active_bundle() or {}
    media = resolve_bundle_media(active, base_url=base_url)

    # Read any format override left by the IG Carousel Poster workflow
    # (Mon/Wed/Fri 09:00 UTC). That workflow writes instagram_format.txt
    # = "carousel". The main daily poster respects it when a carousel was
    # generated for the active bundle — otherwise it falls through to its
    # own reel/static cadence below.
    override_format = None
    if os.path.exists("instagram_format.txt"):
        try:
            with open("instagram_format.txt", "r", encoding="utf-8") as f:
                raw = (f.read() or "").strip().lower()
            if raw in {"carousel", "reel", "static"}:
                override_format = raw
        except Exception:
            pass
        os.remove("instagram_format.txt")
        print("✓ Read and cleared instagram_format.txt")

    # Reel selection is shared across publishers via resolve_bundle_media,
    # which prefers reels/reel_<id>_hyperframes.mp4 when present. Do not
    # override media["reel"] with a local relative path here: check_url_live()
    # needs a public URL and would retry 15x before falling back to the PIL reel.

    # Read caption
    caption = ""
    # Prefer state.json caption to avoid race condition with shared caption.txt
    _state_dir = os.path.dirname(os.path.abspath(__file__))
    _state_path = os.path.join(_state_dir, "state.json")
    _caption_from_state = ""
    if os.path.exists(_state_path):
        import json as _json_mod
        with open(_state_path, "r", encoding="utf-8") as _sf:
            _st = _json_mod.load(_sf)
        _caption_from_state = (_st.get("active_bundle", {}).get("captions", {}).get("instagram") or "").strip()
    if _caption_from_state:
        caption = _caption_from_state
    elif os.path.exists("caption.txt"):
        with open("caption.txt", "r", encoding="utf-8") as f:
            caption = f.read()

    # --- Determine format ---
    image_urls = []
    reel_urls = []
    is_carousel = False
    is_reel = False
    audio_name = "Ambient Reflection"

    # Carousel: check for generated carousel.json (qualitative carousel from
    # generate_carousel_from_bundle.py) or carousel/ slide files (deterministic
    # slides). Only used when the carousel workflow set the format override.
    carousel_paths = []
    if override_format == "carousel":
        # Try carousel.json (qualitative) first
        carousel_json_path = os.path.join(".", "carousel.json")
        if os.path.exists(carousel_json_path):
            try:
                with open(carousel_json_path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                if isinstance(raw, dict) and raw.get("slides"):
                    carousel_paths = [s.get("path", "") for s in raw.get("slides", []) if isinstance(s, dict)]
                elif isinstance(raw, list) and raw:
                    carousel_paths = [p for p in raw if isinstance(p, str)]
            except Exception:
                pass
        # Fall back to carousel/ dir (prepare_assets output, deterministic slides)
        if not carousel_paths:
            carousel_dir = os.path.join(".", "carousel")
            if os.path.isdir(carousel_dir):
                for slide_file in sorted(os.listdir(carousel_dir)):
                    if slide_file.startswith("slide_") and slide_file.endswith(".jpg"):
                        carousel_paths.append(os.path.join(carousel_dir, slide_file))
        if carousel_paths:
            is_carousel = True
            # IG carousel children require a PUBLIC image_url (binary upload is
            # rejected with "image_url is required"). Host on GitHub Pages: the
            # workflow commits+pushes the generator slides
            # (images/carousel_*_slide_N.jpg) before publishing. Resolve each
            # prepared slide (carousel/slide_N.jpg) to its committed generator
            # image and use the Pages URL. catbox.moe returns 412 from CI
            # datacenter IPs, so it is not a viable host.
            image_urls = []
            for p in carousel_paths:
                bn = os.path.basename(p)
                num = bn[len("slide_"):-len(".jpg")] if bn.startswith("slide_") and bn.endswith(".jpg") else ""
                cands = sorted(glob.glob(os.path.join("images", f"carousel_*_slide_{num}.jpg"))) if num else []
                rel = cands[-1].replace("\\", "/") if cands else p.replace("\\", "/")
                image_urls.append(base_url + rel)
            print(f"📸 Carousel mode: {len(image_urls)} slides (Pages URLs)")
            if image_urls and not check_url_live(image_urls[0]):
                print("❌ Carousel slides not live on GitHub Pages. Aborting.")
                sys.exit(1)
        else:
            print("⚠ Carousel format requested but no carousel slides found — falling back to static")

    # Reel vs static (only when not carousel)
    if not is_carousel:
        if media.get("reel_local") and os.path.exists(str(media["reel_local"])):
            fmt = "reel"
        else:
            fmt = "static"

        if fmt == "reel" and media.get("reel") and not is_reel:
            reel_urls = [media["reel"]]
            is_reel = True
        elif not is_reel:
            if media.get("image_local") and os.path.exists(str(media["image_local"])):
                image_urls = [str(media["image_local"])]
            elif media.get("image"):
                image_urls = [media["image"]]
            else:
                print("No image found for active bundle.")
                sys.exit(1)

    # Check if media URL is live
    if is_reel:
        checked = check_url_live(reel_urls[0])
        if not checked:
            fallbacks = []
            if active.get("reel"):
                fallbacks.append(base_url + active["reel"].replace("\\", "/"))
            for fb in fallbacks:
                print(f"Reel URL not accessible. Trying fallback: {fb}")
                if check_url_live(fb):
                    reel_urls[0] = fb
                    checked = True
                    break
            if not checked:
                print("❌ Reel URL not accessible. Aborting.")
                sys.exit(1)
    elif not is_carousel:
        # If we already have a local file, use it directly without URL checks.
        local_candidate = image_urls[0]
        if isinstance(local_candidate, str) and (local_candidate.startswith("./") or local_candidate.startswith(".\\")):
            local_candidate = local_candidate[2:]
        if isinstance(local_candidate, str) and os.path.exists(local_candidate):
            print(f"✓ Using local image: {local_candidate}")
            image_urls[0] = local_candidate
        else:
            checked = check_url_live(image_urls[0])
            if not checked:
                fallbacks = []
                if active.get("image"):
                    fallbacks.append(base_url + active["image"].replace("\\", "/"))
                for fb in fallbacks:
                    print(f"Image URL not accessible. Trying fallback: {fb}")
                    if check_url_live(fb):
                        image_urls[0] = fb
                        checked = True
                        break
                if not checked:
                    print("❌ Image URL not accessible. Aborting.")
                    sys.exit(1)

    success = False
    if is_reel:
        # Pass the dynamic audio name to publish_reel
        print(f"Publishing Reel with audio name: {audio_name}")
        url = f"https://graph.facebook.com/v18.0/{user_id}/media"
        payload = {
            "media_type": "REELS",
            "video_url": reel_urls[0],
            "caption": caption,
            "audio_name": audio_name,
            "access_token": access_token
        }
        
        # We reuse the retry logic inside publish_reel but calling it directly here for the specific payload
        success = publish_reel_with_name(user_id, reel_urls[0], caption, audio_name, access_token)
    elif is_carousel:
        success = publish_carousel(user_id, image_urls, caption, access_token)
    else:
        success = publish_single(user_id, image_urls[0], caption, access_token)

    # Handle Story if flag exists
    story_success = False
    if os.path.exists("post_story.flag"):
        story_type = "post_amplifier"
        try:
            with open("post_story.flag", "r", encoding="utf-8") as f:
                story_type = (f.read().strip() or "post_amplifier")
        except Exception:
            pass

        print(f"Story flag detected (type={story_type}). Posting to Stories...")
        # Every IG post gets a story. Candidates are ordered so a dedicated
        # story file wins, but the post image is always available if that file
        # was never rendered or hasn't reached Pages yet.
        urls = story_candidates(media, base_url, image_urls)
        _pid = active.get("post_id")
        if _pid:
            own = os.path.join("images", f"story_{_pid}.jpg")
            if os.path.exists(own):
                own_url = base_url + own.replace("\\", "/")
                urls = [own_url] + [u for u in urls if u != own_url]

        if not urls:
            print("❌ No story image available for story fallback. Skipping story publish.")
        for idx, url in enumerate(urls):
            retries, delay = (3, 5) if idx == 0 else (2, 3)
            if not check_url_live(url, max_retries=retries, delay=delay):
                print(f"⚠ Story candidate not live: {url}")
                continue
            if publish_story(user_id, url, access_token):
                story_success = True
                break

        # Last resort: upload the prepared local image as a binary container.
        # This covers Pages deployment lag, which previously made the story
        # silently disappear even though the post itself succeeded.
        if not story_success:
            for local in (media.get("image_local"), "story.jpg", "output.jpg"):
                if local and os.path.exists(local) and publish_story_local(
                    user_id, local, access_token
                ):
                    story_success = True
                    break

        if story_success:
            print("✓ Story published.")
        else:
            print("❌ Story publish failed for every candidate.")
        if os.path.exists("post_story.flag"):
            os.remove("post_story.flag")

    if not success:
        sys.exit(1)

    if os.path.exists(flag_path):
        os.remove(flag_path)
        print(f"✓ Flag {flag_path} consumed.")

if __name__ == "__main__":
    main()
