#!/usr/bin/env python3
import os
import sys
import requests
import json
import time
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

# Add project root to path to import shared_utils
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from shared_utils import update_state_after_post, is_bundle_consumed_for_platform, advance_stale_active_bundle, load_state, save_state, is_platform_posted

# Load .env from project root if available
dotenv_path = Path(__file__).parent.parent / '.env'
if dotenv_path.exists():
    load_dotenv(dotenv_path=dotenv_path)
    print(f"Loaded .env from {dotenv_path}")

# Configuration from environment (GitHub Secrets or .env)
LINKEDIN_ACCESS_TOKEN = os.environ.get("LINKEDIN_ACCESS_TOKEN")
LINKEDIN_REFRESH_TOKEN = os.environ.get("LINKEDIN_REFRESH_TOKEN")
LINKEDIN_CLIENT_ID = os.environ.get("LINKEDIN_CLIENT_ID")
LINKEDIN_CLIENT_SECRET = os.environ.get("LINKEDIN_CLIENT_SECRET")
LINKEDIN_URN = os.environ.get("LINKEDIN_URN") or os.environ.get("LINKEDIN_USER_URN") or os.environ.get("LINKEDIN_PERSON_URN")
# Use the latest stable version for LinkedIn REST API
LINKEDIN_VERSION = "202604"

def refresh_linkedin_access_token(refresh_token, client_id, client_secret):
    """Exchange a refresh token for a new LinkedIn access token."""
    if not refresh_token or not client_id or not client_secret:
        return None
    url = "https://www.linkedin.com/oauth/v2/accessToken"
    headers = {"Content-Type": "application/x-www-form-urlencoded"}
    data = {
        "grant_type": "refresh_token",
        "refresh_token": refresh_token,
        "client_id": client_id,
        "client_secret": client_secret,
    }
    try:
        r = requests.post(url, headers=headers, data=data, timeout=20)
        if r.status_code == 200:
            token = r.json().get("access_token")
            if token:
                print("✅ Refreshed LinkedIn access token.")
                return token
        print(f"❌ LinkedIn token refresh failed: {r.status_code} {r.text}")
    except Exception as e:
        print(f"❌ LinkedIn token refresh error: {e}")
    return None


def _linkedin_headers(access_token):
    return {
        "Authorization": f"Bearer {access_token}",
        "LinkedIn-Version": LINKEDIN_VERSION,
        "X-Restli-Protocol-Version": "2.0.0",
    }


def upload_image_rest(image_path, author_urn, access_token, max_retries=3):
    """Modern LinkedIn image upload flow using /rest/images (v202604+)"""
    headers = _linkedin_headers(access_token)

    for attempt in range(max_retries):
        try:
            init_url = "https://api.linkedin.com/rest/images?action=initializeUpload"
            init_payload = {
                "initializeUploadRequest": {
                    "owner": author_urn
                }
            }
            resp = requests.post(init_url, json=init_payload, headers=headers)
            if resp.status_code != 200:
                print(f"❌ LinkedIn Initialize Upload Failed: {resp.status_code} {resp.text}")
                time.sleep(5 * (attempt + 1))
                continue
            
            upload_data = resp.json()["value"]
            image_urn = upload_data["image"]
            upload_url = upload_data["uploadUrl"]

            with open(image_path, "rb") as f:
                img_data = f.read()
            
            up_resp = requests.put(upload_url, data=img_data, headers=_linkedin_headers(access_token))
            if up_resp.status_code != 201:
                print(f"❌ LinkedIn Physical Upload Failed: {up_resp.status_code}")
                time.sleep(5 * (attempt + 1))
                continue

            print(f"✓ LinkedIn Image created: {image_urn}")
            return image_urn
        except Exception as e:
            print(f"❌ Error during upload: {e}")
            time.sleep(5 * (attempt + 1))

    raise Exception("LinkedIn Image Upload failed after multiple attempts")

def upload_images_batch(image_paths, author_urn, access_token):
    """Upload multiple images and return list of image URNs."""
    urns = []
    for path in image_paths:
        urns.append(upload_image_rest(path, author_urn, access_token))
    return urns

def publish_carousel_linkedin(image_paths, caption, author_urn, access_token):
    """Publish a LinkedIn carousel (multi-image post) via REST API."""
    if not image_paths:
        raise ValueError("No images provided for carousel")

    print(f"Publishing LinkedIn carousel with {len(image_paths)} images...")
    urns = upload_images_batch(image_paths, author_urn, access_token)

    post_url = "https://api.linkedin.com/rest/posts"
    headers = _linkedin_headers(access_token)
    post_payload = {
        "author": author_urn,
        "commentary": caption,
        "visibility": "PUBLIC",
        "distribution": {
            "feedDistribution": "MAIN_FEED"
        },
        "content": {
            "multiImage": {
                "images": [
                    {"id": urn, "altText": f"Carousel slide {idx}"}
                    for idx, urn in enumerate(urns, start=1)
                ]
            }
        },
        "lifecycleState": "PUBLISHED"
    }

    post_resp = requests.post(post_url, json=post_payload, headers=headers)
    print(f"LINKEDIN RESPONSE: {post_resp.status_code} {post_resp.text}")
    if post_resp.status_code == 201:
        try:
            data = post_resp.json()
        except ValueError:
            data = {"status": "published"}
        return data
    
    # Fallback: if multiImage rejected, try single image with first slide
    print(f"⚠️ Carousel rejected ({post_resp.status_code}), falling back to single image...")
    if len(urns) > 1:
        fallback = {
            "author": author_urn,
            "commentary": caption,
            "visibility": "PUBLIC",
            "distribution": {"feedDistribution": "MAIN_FEED"},
            "content": {
                "media": {
                    "id": urns[0],
                    "altText": "Nine Stitches Content"
                }
            },
            "lifecycleState": "PUBLISHED"
        }
        post_resp = requests.post(post_url, json=fallback, headers=headers)
        if post_resp.status_code == 201:
            return post_resp.json()
    
    raise RuntimeError(f"LinkedIn carousel publish failed: {post_resp.status_code} {post_resp.text}")

def publish_to_linkedin_rest():
    flag_path = Path("linkedin_ready.flag")
    if is_platform_posted("linkedin"):
        advanced = advance_stale_active_bundle()
        if advanced:
            print("▶ Advanced stale active bundle instead of skipping.")
        else:
            print("⏭️ LinkedIn already posted for active bundle. Skipping.")
        return

    if not flag_path.exists():
        print("⏭️ Nothing new to post for LinkedIn. Skipping.")
        return

    # Get token for authentication
    token = LINKEDIN_ACCESS_TOKEN
    if LINKEDIN_REFRESH_TOKEN and LINKEDIN_CLIENT_ID and LINKEDIN_CLIENT_SECRET:
        refreshed = refresh_linkedin_access_token(LINKEDIN_REFRESH_TOKEN, LINKEDIN_CLIENT_ID, LINKEDIN_CLIENT_SECRET)
        if refreshed:
            token = refreshed
    elif (not token or str(token).strip() in {"", "your_linkedin_access_token_here", "EXPIRED_ACCESS_TOKEN"}) and LINKEDIN_REFRESH_TOKEN:
        token = refresh_linkedin_access_token(LINKEDIN_REFRESH_TOKEN, LINKEDIN_CLIENT_ID, LINKEDIN_CLIENT_SECRET)
    if not token or not LINKEDIN_URN:
        print("❌ Error: LINKEDIN_ACCESS_TOKEN or LINKEDIN_URN missing.")
        sys.exit(1)

    print(f"Publishing to LinkedIn (REST API {LINKEDIN_VERSION}) as author: {LINKEDIN_URN}")

    state_dir = os.path.dirname(os.path.abspath(flag_path))
    state_path = os.path.join(state_dir, "state.json")

    # Read caption directly from state.json to avoid race condition with
    # shared caption.txt (which concurrent platform workflows overwrite).
    import json as _json
    with open(state_path, "r", encoding="utf-8") as f:
        _state = _json.load(f)
    _active = _state.get("active_bundle") or {}
    caption = (_active.get("captions") or {}).get("linkedin", "") or ""
    caption = caption.strip() if isinstance(caption, str) else ""
    if not caption:
        # Fallback to caption.txt only if state.json has no linkedin caption
        caption_path = os.path.join(state_dir, "caption.txt")
        if os.path.exists(caption_path):
            with open(caption_path, "r", encoding="utf-8") as f:
                caption = f.read().strip()
    if not caption:
        print("❌ Error: No LinkedIn caption found in state.json or caption.txt.")
        sys.exit(1)

    # --- Detect carousel slides ---
    # publish_carousel_linkedin() exists in this file; call it when
    # carousel slides are available (from the LinkedIn Carousel Poster
    # workflow or any generate step that produced carousel.json / carousel/).
    carousel_slides = []
    carousel_json_path = os.path.join(state_dir, "carousel.json")
    if os.path.exists(carousel_json_path):
        try:
            with open(carousel_json_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict) and raw.get("slides"):
                carousel_slides = [s.get("path", "") for s in raw.get("slides", []) if isinstance(s, dict)]
            elif isinstance(raw, list) and raw:
                carousel_slides = [p for p in raw if isinstance(p, str)]
        except Exception:
            pass
    if not carousel_slides:
        carousel_dir = os.path.join(state_dir, "carousel")
        if os.path.isdir(carousel_dir):
            for slide_file in sorted(os.listdir(carousel_dir)):
                if slide_file.startswith("slide_") and slide_file.endswith(".jpg"):
                    carousel_slides.append(os.path.join(carousel_dir, slide_file))

    image_path = "output.jpg"

    # --- Carousel post (LinkedIn Carousel Poster workflow or carousel bundle) ---
    if carousel_slides:
        resolved_slides = []
        for sp in carousel_slides:
            sp_resolved = sp.replace("\\", "/")
            if not sp_resolved.startswith("http") and not os.path.isabs(sp_resolved):
                sp_resolved = os.path.join(state_dir, sp_resolved)
            if os.path.exists(sp_resolved):
                resolved_slides.append(sp_resolved.replace("\\", "/"))
            else:
                print(f"⚠ Carousel slide not found: {sp}")
        if resolved_slides:
            print(f"📸 LinkedIn carousel: {len(resolved_slides)} slides ready")
            post_resp = publish_carousel_linkedin(resolved_slides, caption, LINKEDIN_URN, token)
            if post_resp:
                print("✅ LinkedIn carousel post created successfully!")
                update_state_after_post("linkedin")
                if os.path.exists(flag_path):
                    os.remove(flag_path)
                    print(f"✓ Flag {flag_path} consumed.")
                return

            print(f"⚠ Carousel publish returned falsy; falling back to single image")

    # --- Single image post (main LinkedIn poster: always single-image) ---
    # LinkedIn carousel A/B testing runs through a separate dedicated workflow.
    # The main Auto LinkedIn Poster always posts a single image regardless of day.
    if os.path.exists(image_path):
        image_urn = upload_image_rest(image_path, LINKEDIN_URN, token)
        print("Creating LinkedIn post with image...")
        post_url = "https://api.linkedin.com/rest/posts"
        headers = _linkedin_headers(token)
        post_payload = {
            "author": LINKEDIN_URN,
            "commentary": caption,
            "visibility": "PUBLIC",
            "distribution": {"feedDistribution": "MAIN_FEED"},
            "content": {
                "media": {
                    "id": image_urn,
                    "altText": "Nine Stitches Content"
                }
            },
            "lifecycleState": "PUBLISHED"
        }
    else:
        print("⚠ No image found — posting text-only to LinkedIn via UGC Posts.")
        post_url = "https://api.linkedin.com/v2/ugcPosts"
        headers = _linkedin_headers(token)
        post_payload = {
            "author": LINKEDIN_URN,
            "lifecycleState": "PUBLISHED",
            "specificContent": {
                "com.linkedin.ugc.ShareContent": {
                    "shareCommentary": {"text": caption},
                    "shareMediaCategory": "NONE"
                }
            },
            "visibility": {"com.linkedin.ugc.MemberNetworkVisibility": "PUBLIC"}
        }

    post_resp = requests.post(post_url, json=post_payload, headers=headers)
    print(f"LINKEDIN RESPONSE: {post_resp.status_code} {post_resp.text}")
    if post_resp.status_code == 201:
        print("✅ LinkedIn post created successfully!")
        update_state_after_post("linkedin")
        if os.path.exists(flag_path):
            os.remove(flag_path)
            print(f"✓ Flag {flag_path} consumed.")
    else:
        print(f"❌ Failed to create post: {post_resp.status_code} {post_resp.text}")
        sys.exit(1)


if __name__ == "__main__":
    publish_to_linkedin_rest()
