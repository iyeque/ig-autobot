#!/usr/bin/env python3
import os
import sys
import json
import time
import argparse
import requests
from pathlib import Path
from dotenv import load_dotenv

# Add project root to path to import shared_utils
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from shared_utils import update_state_after_post, is_platform_posted, advance_stale_active_bundle, load_state, save_state

# Load .env from project root if available
dotenv_path = Path(__file__).parent.parent / '.env'
if dotenv_path.exists():
    load_dotenv(dotenv_path=dotenv_path)
    print(f"Loaded .env from {dotenv_path}")

def publish_to_facebook(page_id, access_token, image_path, caption):
    """
    Publishes a photo to a Facebook Page feed.
    """
    print(f"Publishing to Facebook Page {page_id}...")
    
    # Use the /photos endpoint which is standard for Page image posts
    url = f"https://graph.facebook.com/v19.0/{page_id}/photos"
    
    is_url = image_path.startswith("http")
    
    # Ensure the caption isn't too long for FB (though usually not an issue)
    payload = {
        "caption": caption,
        "access_token": access_token,
        "published": "true" # Explicitly mark as published
    }
    
    try:
        if is_url:
            print(f"Attempting URL-based upload: {image_path}")
            payload["url"] = image_path
            response = requests.post(url, data=payload)
        else:
            print(f"Attempting local binary upload: {image_path}")
            if not os.path.exists(image_path):
                print(f"❌ Error: Image file not found at {image_path}")
                return False

            # Single-step: POST photo directly to /photos with published=true
            upload_url = "https://graph.facebook.com/v19.0/%s/photos" % page_id
            with open(image_path, "rb") as f:
                files = {"source": f}
                upload_data = {
                    "access_token": access_token,
                    "caption": caption,
                    "published": "true",
                }
                response = requests.post(upload_url, data=upload_data, files=files)

            res_data = response.json()
            if response.status_code == 200 and ("id" in res_data or res_data.get("success") is True):
                post_id = res_data.get("id") or res_data.get("post_id") or "unknown"
                print(f"✅ Successfully posted to Facebook! Post ID: {post_id}")
                return True
            else:
                error_msg = res_data.get("error", {}).get("message", "")
                print(f"❌ Facebook API Error: {res_data}")
                return False
            
    except Exception as e:
        print(f"❌ Exception during Facebook publishing: {e}")
        return False

def publish_facebook_story(page_id, access_token, image_path, caption=""):
    """
    Publishes a story to a Facebook Page.
    Facebook stories use the /stories endpoint with a photo.
    """
    print(f"Publishing story to Facebook Page {page_id}...")
    
    url = f"https://graph.facebook.com/v19.0/{page_id}/photo_stories"
    
    is_url = image_path.startswith("http")
    
    payload = {
        "access_token": access_token,
        "published": "true",
    }
    if caption:
        payload["caption"] = caption
    
    try:
        if is_url:
            print(f"Attempting URL-based story upload: {image_path}")
            payload["url"] = image_path
            response = requests.post(url, data=payload)
        else:
            print(f"Attempting local binary story upload: {image_path}")
            if not os.path.exists(image_path):
                print(f"❌ Error: Story image not found at {image_path}")
                return False
            
            # Upload photo first to get photo_id
            upload_url = "https://graph.facebook.com/v19.0/%s/photos" % page_id
            with open(image_path, "rb") as f:
                files = {"source": f}
                upload_data = {"access_token": access_token, "published": "false"}
                upload_response = requests.post(upload_url, data=upload_data, files=files)

            upload_res = upload_response.json()
            if upload_response.status_code != 200 or "id" not in upload_res:
                print("Photo upload failed:", upload_res)
                return False

            photo_id = upload_res["id"]
            print("Uploaded photo, got photo_id:", photo_id)
            payload["photo_id"] = photo_id
            response = requests.post(url, data=payload)
        
        res_data = response.json()
        
        if response.status_code == 200 and ("id" in res_data or res_data.get("success") is True):
            story_id = res_data.get("id") or res_data.get("post_id") or "unknown"
            print(f"✅ Successfully published Facebook story! Story ID: {story_id}")
            return True
        else:
            error_msg = res_data.get("error", {}).get("message", "")
            if "publish_actions" in error_msg:
                print("❌ DEPRECATION ERROR: Use a Page Access Token, not a User token.")
            print(f"❌ Facebook Story API Error: {res_data}")
            return False
            
    except Exception as e:
        print(f"❌ Exception during Facebook story publishing: {e}")
        return False


def _load_quote_state() -> dict:
    path = Path("quotes_state.json")
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"❌ Could not read quotes_state.json: {e}")
        return {}


def _save_quote_state(state: dict) -> None:
    Path("quotes_state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")


def _prepared_facebook_bundle_id() -> str:
    """Bundle ID written by prepare_assets.py --platform facebook."""
    path = Path("facebook_bundle_id.txt")
    if not path.exists():
        return ""
    try:
        return path.read_text(encoding="utf-8").strip()
    except Exception as e:
        print(f"⚠ Could not read facebook_bundle_id.txt: {e}")
        return ""


def _facebook_posted_ids(state_path: str = "state.json") -> list[str]:
    if not Path(state_path).exists():
        return []
    try:
        state = load_state(state_path)
    except Exception as e:
        print(f"⚠ Could not read {state_path}: {e}")
        return []
    history = (state.get("platform_posted_bundles") or {}).get("facebook") or []
    if isinstance(history, str):
        history = [history]
    return [str(x) for x in history if x is not None]


def _should_skip_facebook_post(bundle_id: str | None = None, posted_ids: list[str] | None = None) -> bool:
    """True when the prepared bundle is already in the Facebook feed history."""
    if bundle_id is None:
        bundle_id = _prepared_facebook_bundle_id()
    if not bundle_id:
        return False
    if posted_ids is None:
        posted_ids = _facebook_posted_ids()
    return str(bundle_id) in {str(x) for x in posted_ids}


def _mark_facebook_posted(bundle_id: str) -> None:
    """Record a Facebook feed post even when there is no active_bundle to update."""
    if not bundle_id:
        return
    state_path = Path("state.json")
    if not state_path.exists():
        return
    try:
        state = load_state(str(state_path))
        history = state.setdefault("platform_posted_bundles", {})
        if not isinstance(history, dict):
            history = {}
            state["platform_posted_bundles"] = history
        ids = history.setdefault("facebook", [])
        if not isinstance(ids, list):
            ids = []
            history["facebook"] = ids
        if str(bundle_id) not in {str(x) for x in ids}:
            ids.append(str(bundle_id))
            save_state(state, str(state_path))
            print(f"Recorded Facebook completion for bundle {bundle_id}.")
        else:
            print(f"Facebook already recorded for bundle {bundle_id}.")
    except Exception as e:
        print(f"Failed to record Facebook completion: {e}")


def publish_quote_facebook(page_id, access_token, quote_id, image_path, caption) -> bool:
    """Post the pending quote as a Facebook Page feed photo, not a story."""
    state = _load_quote_state()
    posted = state.setdefault("facebook_posted_ids", [])
    if quote_id in posted:
        print(f"⏭️ Quote {quote_id} already posted to Facebook. Skipping.")
        return True

    if not Path(image_path).exists():
        print(f"❌ Quote image not found: {image_path}")
        return False

    if not publish_to_facebook(page_id, access_token, image_path, caption):
        return False

    posted.append(quote_id)
    state["facebook_posted_ids"] = posted
    if state.get("pending_fb", {}).get("quote_id") == quote_id:
        state.pop("pending_fb", None)
    _save_quote_state(state)
    print(f"✅ Quote {quote_id} posted to Facebook feed and recorded.")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quote", action="store_true", help="Publish the pending quote as a Facebook feed post")
    args = parser.parse_args()

    if args.quote:
        page_id = os.environ.get("FB_PAGE_ID")
        access_token = os.environ.get("FB_PAGE_ACCESS_TOKEN") or os.environ.get("IG_ACCESS_TOKEN")
        if not page_id or not access_token:
            print("❌ Error: FB_PAGE_ID and FB_PAGE_ACCESS_TOKEN (or IG_ACCESS_TOKEN) must be set.")
            sys.exit(1)

        state = _load_quote_state()
        pending = state.get("pending_fb") or {}
        quote_id = pending.get("quote_id")
        image_path = pending.get("image")
        caption = pending.get("caption")
        if quote_id is None or not image_path or not caption:
            print("❌ No pending quote Facebook payload. Run the quote generator first.")
            sys.exit(1)

        if not publish_quote_facebook(page_id, access_token, quote_id, image_path, caption):
            sys.exit(1)
        return

    if is_platform_posted("facebook"):
        advanced = advance_stale_active_bundle()
        if advanced:
            print("▶ Advanced stale active bundle instead of skipping.")
        else:
            print("⏭️ Facebook already posted for active bundle. Skipping.")
        return

    # The no-active-bundle fallback prepares the most recent posted bundle but
    # has no active_bundle to record the post against. Skip it when that exact
    # bundle is already in the Facebook feed history instead of reposting it.
    bundle_id = _prepared_facebook_bundle_id()
    if _should_skip_facebook_post(bundle_id):
        print(f"⏭️ Facebook bundle {bundle_id} already posted. Skipping.")
        return

    # Facebook runs in the Instagram workflow after prepare_assets copies bundle files.
    if not Path("output.jpg").exists() or not Path("caption.txt").exists():
        print("⏭️ No prepared Facebook assets (output.jpg / caption.txt). Skipping.")
        return

    # Load configuration from environment
    page_id = os.environ.get("FB_PAGE_ID")
    access_token = os.environ.get("FB_PAGE_ACCESS_TOKEN")

    # Optional fallback to IG_ACCESS_TOKEN if it has Page scopes
    if not access_token:
        access_token = os.environ.get("IG_ACCESS_TOKEN")

    if not page_id or not access_token:
        print("❌ Error: FB_PAGE_ID and FB_PAGE_ACCESS_TOKEN (or IG_ACCESS_TOKEN) must be set.")
        sys.exit(1)

    # Determine image path
    # We prefer output.jpg as it is the guaranteed result of the latest generation
    final_image_source = "output.jpg"
    
    if not os.path.exists(final_image_source):
        print(f"⚠ {final_image_source} not found, searching in images/ as fallback...")
        if os.path.exists("images"):
            import glob
            images = glob.glob("images/post_*.png") + glob.glob("images/post_*.jpg") + glob.glob("images/post_stub_*.jpg")
            if images:
                latest_image = max(images, key=os.path.getmtime)
                final_image_source = latest_image
                print(f"✓ Using latest image found: {final_image_source}")

    # Load caption
    caption = ""
    if os.path.exists("caption.txt"):
        with open("caption.txt", "r", encoding="utf-8") as f:
            caption = f.read().strip()

    # Facebook fallback: mirror the prepared Instagram caption from state.json
    if not caption:
        try:
            fb_state = json.load(open("state.json", "r", encoding="utf-8"))
            caption = (fb_state.get("active_bundle", {}).get("captions", {}).get("instagram") or "").strip()
        except Exception:
            caption = ""

    if not caption:
        print("❌ Error: No Facebook caption available from caption.txt or Instagram state.")
        sys.exit(1)

    success = publish_to_facebook(page_id, access_token, final_image_source, caption)
    if not success:
        sys.exit(1)

    _mark_facebook_posted(bundle_id)
    update_state_after_post("facebook")

if __name__ == "__main__":
    main()
