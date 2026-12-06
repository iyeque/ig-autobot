#!/usr/bin/env python3
"""
Instagram quote poster: deterministic single-image quote posts.
- Picks next unposted quote from posts.json (pillar == "quote")
- Generates dark minimalist image with quote overlay (no AI Horde)
- Posts to Instagram
- Tracks posted quote IDs in quotes_state.json
"""
import os
import sys
import json
import time
import re
import hashlib
import requests
from pathlib import Path
from datetime import datetime, timezone

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

QUOTES_STATE = Path("quotes_state.json")
POSTS_FILE = Path("posts.json")
IMAGE_OUT = Path("images/quote_post.jpg")


def load_quotes_state():
    if QUOTES_STATE.exists():
        return json.loads(QUOTES_STATE.read_text(encoding="utf-8"))
    return {"posted_ids": [], "last_posted_id": None, "schedule": []}


def save_quotes_state(state):
    QUOTES_STATE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def _quote_fingerprint(q):
    """Content fingerprint of a quote.

    posts.json can hold the same quote under several ids (it currently holds
    13 copies each of four prompts), so tracking ids alone let the poster emit
    byte-identical posts day after day. Dedupe on the rendered content instead.
    """
    basis = " ".join(
        str(q.get(k) or "") for k in ("caption_prompt", "text", "quote", "title")
    )
    basis = re.sub(r"\s+", " ", basis).strip().lower()
    return hashlib.sha1(basis.encode("utf-8")).hexdigest()


def get_next_quote():
    raw = json.loads(POSTS_FILE.read_text(encoding="utf-8"))
    posts = raw["posts"] if isinstance(raw, dict) else raw
    quotes = [p for p in posts if p.get("pillar") == "quote"]
    state = load_quotes_state()
    posted = set(state.get("posted_ids", []))
    seen = set(state.get("posted_fingerprints", []))
    for q in quotes:
        if q["id"] in posted:
            continue
        if _quote_fingerprint(q) in seen:
            continue
        return q, state
    # Every unique quote has been posted — start a fresh cycle. Reset the ids
    # and the fingerprints together so a cycle never repeats within itself.
    state["posted_ids"] = []
    state["posted_fingerprints"] = []
    save_quotes_state(state)
    return (quotes[0], state) if quotes else (None, state)


def generate_quote_image(quote_text: str, title: str) -> str:
    """Generate dark minimalist quote image with text overlay."""
    from PIL import Image, ImageDraw, ImageFont, ImageFilter
    import textwrap

    w, h = 1080, 1350
    bg = (8, 8, 8)
    center = (28, 30, 36)
    inset = (60, 64, 72)
    text_color = (240, 240, 240)
    footer_color = (160, 165, 175)

    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)

    # Central panel
    margin_x, margin_y = 70, 170
    panel = (margin_x, margin_y, w - margin_x, h - margin_y)
    draw.rectangle(panel, fill=center)
    draw.rectangle((panel[0]+18, panel[1]+18, panel[2]-18, panel[3]-18), outline=inset, width=2)

    # Soft orb
    orb_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    od = ImageDraw.Draw(orb_layer)
    orb_size = min(w, h) // 3
    od.ellipse(
        ((w - orb_size) / 2 - orb_size * 0.15, (h - orb_size) / 2 - orb_size * 0.05,
         (w + orb_size) / 2 + orb_size * 0.15, (h + orb_size) / 2 + orb_size * 0.15),
        fill=(50, 58, 80, 120),
    )
    orb_layer = orb_layer.filter(ImageFilter.GaussianBlur(radius=70))
    img = Image.alpha_composite(img.convert("RGBA"), orb_layer).convert("RGB")
    draw = ImageDraw.Draw(img)

    # Fonts
    def _load_font(size, bold=False):
        paths = [
            "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/calibrib.ttf" if bold else "C:/Windows/Fonts/calibri.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
        for p in paths:
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                continue
        return ImageFont.load_default()

    # Wrap and draw quote — strip chapter/author attribution since the
    # footer already covers the book + author. Only the bare quote text
    # belongs on the image.
    raw_text = (quote_text or "").strip()
    # Remove "— from Chapter N: ... / Introduction / Prologue ... by M.W.E. Wigman."
    # style suffixes — footer covers the book + author. Only the bare quote text
    # belongs on the image.
    raw_text = re.sub(
        r"\s*[—–-]\s*from\s+(Chapter\s+\d+|Introduction|Prologue|Preface|Epilogue|Appendix).*$",
        "",
        raw_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    # Remove trailing "by M.W.E. Wigman" / "by <author>" clauses
    raw_text = re.sub(r"\s+by\s+M\.W\.E\.\s*Wigman\.?\s*$", "", raw_text, flags=re.IGNORECASE)
    # Remove "in The Nine Stitches" book-title clauses
    raw_text = re.sub(r"\s+in\s+The\s+Nine\s+Stitches\.?", "", raw_text, flags=re.IGNORECASE)
    # Collapse any double spaces or trailing punctuation left behind
    raw_text = re.sub(r"\s{2,}", " ", raw_text).strip().rstrip(".—–-")
    raw = f'"{raw_text}"' if raw_text else '"'
    max_text_w = panel[2] - panel[0] - 18 * 2 - 40
    header_size = 62
    font = _load_font(header_size)
    wrap_width = max(16, int(max_text_w / (header_size * 0.48)))
    wrapped = textwrap.wrap(raw, width=wrap_width)
    line_hs = [
        draw.textbbox((0, 0), line, font=font)[3] - draw.textbbox((0, 0), line, font=font)[1]
        for line in wrapped
    ]
    line_h = max(line_hs) if line_hs else 40
    line_spacing = 26
    th = line_h * len(wrapped) + line_spacing * max(0, len(wrapped) - 1)
    footer_space = 110
    available = (panel[3] - footer_space) - (panel[1] + 40)
    block_y = panel[1] + 40 + (available - th) / 2
    block_x = panel[0] + 40

    for i, line in enumerate(wrapped):
        lw = draw.textbbox((0, 0), line, font=font)[2] - draw.textbbox((0, 0), line, font=font)[0]
        draw.text((block_x + (max_text_w - lw) / 2, block_y + i * (line_h + line_spacing)), line, font=font, fill=text_color)

    # Footer
    footer = "M.W.E. WIGMAN | THE NINE STITCHES"
    font_footer = _load_font(28)
    fbbox = draw.textbbox((0, 0), footer, font=font_footer)
    fw, fh = fbbox[2] - fbbox[0], fbbox[3] - fbbox[1]
    fx = panel[0] + (panel[2] - panel[0] - fw) / 2
    fy = panel[3] - 18 - 20 - fh
    draw.text((fx, fy), footer, font=font_footer, fill=footer_color)

    IMAGE_OUT.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(IMAGE_OUT), format="JPEG", quality=95, optimize=True)
    return str(IMAGE_OUT)


def generate_quote_caption(quote_text: str, title: str) -> str:
    # Strip chapter/author/book attribution — footer covers it.
    short = (quote_text or "").strip()
    short = re.sub(r"\s*[—–-]\s*from\s+(Chapter\s+\d+|Introduction|Prologue|Preface|Epilogue|Appendix).*$", "", short, flags=re.IGNORECASE | re.DOTALL)
    short = re.sub(r"\s+by\s+M\.W\.E\.\s*Wigman\.?\s*$", "", short, flags=re.IGNORECASE)
    short = re.sub(r"\s+in\s+The\s+Nine\s+Stitches\.?", "", short, flags=re.IGNORECASE)
    short = short.strip().rstrip(".—–-")
    if not short:
        short = (title or "").strip()
    if len(short) > 120:
        short = short[:117] + "..."
    return f'"{short}"\n\n— The Nine Stitches'


def post_to_instagram(image_path: str, caption: str):
    user_id = os.environ.get("IG_USER_ID")
    token = os.environ.get("IG_ACCESS_TOKEN")
    if not user_id or not token:
        print("❌ Missing IG_USER_ID or IG_ACCESS_TOKEN")
        sys.exit(1)

    with open(image_path, "rb") as f:
        res = requests.post(
            f"https://graph.facebook.com/v18.0/{user_id}/media",
            data={"caption": caption, "access_token": token, "media_type": "IMAGE"},
            files={"file": (os.path.basename(image_path), f, "image/jpeg")},
        ).json()

    creation_id = res.get("id")
    if not creation_id:
        print(f"❌ Upload failed: {res}")
        sys.exit(1)

    for _ in range(10):
        status = requests.get(
            f"https://graph.facebook.com/v18.0/{creation_id}",
            params={"fields": "status_code", "access_token": token},
        ).json()
        if status.get("status_code") == "FINISHED":
            break
        time.sleep(5)
    else:
        print("❌ Media processing timeout")
        sys.exit(1)

    pub = requests.post(
        f"https://graph.facebook.com/v18.0/{user_id}/media_publish",
        data={"creation_id": creation_id, "access_token": token},
    ).json()
    if "id" in pub:
        print(f"✓ Instagram quote post published: {pub['id']}")
        return True
    print(f"❌ Publish failed: {pub}")
    return False


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--generate-only', action='store_true', help='Only generate the quote image, do not publish')
    parser.add_argument('--publish-only', action='store_true', help='Only publish (assumes image already generated)')
    args = parser.parse_args()

    quote, state = get_next_quote()
    if not quote:
        print("⏭️ No quotes available.")
        sys.exit(0)

    print(f"Posting quote ID {quote['id']}: {quote['title']}")
    text = quote.get("caption_prompt", "")
    if text:
        quote_text = text
    else:
        quote_text = quote.get("title", "")
    # Primary: Cloudflare Workers AI background (flux-1-schnell) with the same
    # book quote + footer overlaid. Returns None when unconfigured/failed, in
    # which case the existing PIL renderer runs unchanged as the fallback.
    image_path = None
    try:
        sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))
        from generate_quote_image_cloudflare import generate_quote_image_cloudflare
        image_path = generate_quote_image_cloudflare(quote_text, quote.get("title", ""))
    except Exception as e:
        print(f"⚠ Cloudflare quote renderer unavailable ({e}) — using PIL fallback.")
    if not image_path:
        image_path = generate_quote_image(quote_text, quote.get("title", ""))
    caption = generate_quote_caption(quote_text, quote.get("title", ""))

    state["pending_fb"] = {
        "quote_id": quote["id"],
        "title": quote.get("title", ""),
        "image": IMAGE_OUT.as_posix(),
        "caption": caption,
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }

    if args.generate_only:
        save_quotes_state(state)
        print(f"✓ Pending Facebook feed payload written for quote {quote['id']}")
        print(f"✓ Generated image: {image_path}")
        sys.exit(0)

    # Reuse main Instagram uploader so hosted-url fallback works
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))
    from publish import publish_single, publish_story, publish_story_local
    token = os.environ.get("IG_ACCESS_TOKEN")
    if not token:
        print("❌ Missing IG_ACCESS_TOKEN")
        sys.exit(1)
    if not publish_single(os.environ.get("IG_USER_ID"), image_path, caption, token):
        sys.exit(1)

    # Every IG post gets a companion story, including quotes. The image was
    # generated in this run, so its Pages URL is usually not deployed yet —
    # try the URL, then upload the local file directly.
    story_url = "https://iyeque.github.io/ig-autobot/images/quote_post.jpg"
    story_ok = publish_story(os.environ.get("IG_USER_ID"), story_url, token)
    if not story_ok and os.path.exists(image_path):
        story_ok = publish_story_local(
            os.environ.get("IG_USER_ID"), image_path, token, story_url
        )
    if story_ok:
        print("✓ Instagram quote story published.")
    else:
        print("⚠ Instagram quote story FAILED — post succeeded without a story.")

    state["posted_ids"].append(quote["id"])
    state["last_posted_id"] = quote["id"]
    fps = state.setdefault("posted_fingerprints", [])
    fp = _quote_fingerprint(quote)
    if fp not in fps:
        fps.append(fp)
    state.setdefault("schedule", []).append({
        "id": quote["id"],
        "title": quote["title"],
        "posted_at": datetime.utcnow().isoformat() + "Z",
    })
    save_quotes_state(state)
    print(f"✓ Recorded quote {quote['id']} as posted.")


if __name__ == "__main__":
    main()
