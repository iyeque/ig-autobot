#!/usr/bin/env python3
"""
Generate deterministic carousel slides from the active bundle's topic.
Writes carousel.json so the publisher picks it up on carousel days.
"""
import os
import re
import sys
import json
import argparse
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from bot import generate_carousel, generate_wilma_carousel, _build_carousel_narrative  # noqa: F401
from wilma_carousel_slides import _wilma_carousel_slides_from_reflection


def _carousel_manifest_usable(
    path: Path, state_dir: Path, post_id: str, variant: str | None = None
) -> bool:
    """A cached manifest is reusable only if it belongs to this post/variant and
    its slide files still exist. Publishers delete carousel/ after posting, so
    a stale list-format manifest otherwise makes later runs fall back to a
    single image with missing slides."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if isinstance(data, dict):
        if str(data.get("post_id", "")) != str(post_id):
            return False
        if variant is not None and str(data.get("variant", "")) != str(variant):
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
    match = re.match(r"(\d+)", str(value))
    return int(match.group(1)) if match else 0


def _latest_unused_post(state: dict, used_ids: set[str]):
    """Latest posted bundle that has not already been used for a carousel."""
    pbc = state.get("posted_bundle_content") or {}
    if not isinstance(pbc, dict):
        return None, None
    for key in sorted(pbc.keys(), key=_post_number, reverse=True):
        latest = pbc[key] or {}
        latest_id = str(latest.get("post_id") or key)
        if latest_id in used_ids:
            continue
        return key, latest
    return None, None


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


def _load_ab_ledger(state_dir: Path) -> dict:
    path = state_dir / "carousel_ab_ledger.json"
    data = _load_json(path)
    return data if isinstance(data, dict) else {}


def _save_ab_ledger(state_dir: Path, ledger: dict) -> None:
    tmp = state_dir / "carousel_ab_ledger.json.tmp"
    tmp.write_text(
        json.dumps(ledger, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    os.replace(tmp, state_dir / "carousel_ab_ledger.json")


def _load_json(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None


def _parse_timestamp(value) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _load_regular_post(path: Path, max_age_hours: float):
    """Load the handoff written by wilma_bot.py. Returns (data, reason)."""
    if not path.exists():
        return None, "missing"
    data = _load_json(path)
    if not isinstance(data, dict):
        return None, "invalid json"
    if not data.get("post_id") or not data.get("topic"):
        return None, "missing post_id/topic"
    reflection = str(data.get("master_reflection") or "")
    if len(reflection.strip()) < 200:
        return None, "reflection too thin"
    generated = _parse_timestamp(data.get("generated_at") or data.get("timestamp"))
    if generated is None:
        return None, "missing generated_at"
    age_hours = (datetime.now(timezone.utc) - generated).total_seconds() / 3600
    if age_hours > max_age_hours:
        return None, f"stale by {age_hours:.1f}h"
    return data, "ok"


def _resolve_carousel_source(
    regular_path: Path,
    state: dict,
    allow_fallback: bool,
    max_age_hours: float,
):
    """Pick the regular post for a carousel without consuming/mutating the
    daily queue. The carousel is a separate content item; the regular image
    must still be posted by the daily publisher."""
    regular, reason = _load_regular_post(regular_path, max_age_hours)
    if regular is not None:
        return regular, "regular_post", ""
    if not allow_fallback:
        return None, "none", f"regular post unavailable ({reason}); refusing a stale/unrelated fallback"

    active = state.get("active_bundle")
    if not active:
        queue = state.get("content_queue") or []
        if queue:
            active = queue[0]
        else:
            posted = state.get("posted_bundle_content") or {}
            if posted:
                latest_key = max(posted.keys(), key=_post_number)
                latest = posted[latest_key] or {}
                active = {
                    "post_id": latest.get("post_id") or latest_key,
                    "topic": latest.get("topic") or "",
                    "pillar": latest.get("pillar") or "General",
                    "master_reflection": latest.get("master_reflection") or "",
                    "captions": latest.get("captions") or {},
                }
            else:
                return None, "none", "no active bundle, queue, or posted content"
    if not isinstance(active, dict) or not active.get("post_id"):
        return None, "none", "active bundle is not a usable object"
    return active, "fallback", f"regular post unavailable ({reason}); using {active.get('post_id')} as a fallback"


def _wilma_carousel_content(regular: dict, pillar: str, topic_clean: str):
    """Reflection-derived slides first, narrative only when the reflection is
    too thin. Returns (slides, post_caption, slide_source)."""
    slides = _wilma_carousel_slides_from_reflection(
        str(regular.get("master_reflection") or ""), topic_clean, pillar
    )
    if slides:
        caption = (regular.get("captions") or {}).get("linkedin") or ""
        return slides, caption, "reflection"
    narrative = _build_carousel_narrative(pillar, topic_clean, style="wilma")
    return list(narrative.get("slides") or []), narrative.get("post_caption", ""), "narrative"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--state_path", default="state.json")
    parser.add_argument("--footer", default="M.W.E. WIGMAN | THE NINE STITCHES")
    parser.add_argument("--wilma", action="store_true", help="Use Wilma carousel style")
    parser.add_argument(
        "--regular_post",
        default="",
        help="Path to wilma_bot.py's last_regular_post.json handoff (Wilma only).",
    )
    parser.add_argument(
        "--variant",
        default="",
        help="A/B variant for the carousel (a=Friday, b=Sunday by default).",
    )
    parser.add_argument(
        "--allow-fallback",
        action="store_true",
        help="Use the active/queue/posted bundle when the regular handoff is missing/stale.",
    )
    parser.add_argument(
        "--max-age-hours",
        type=float,
        default=12.0,
        help="Maximum age of last_regular_post.json before it is considered stale.",
    )
    args = parser.parse_args()

    state_path = Path(args.state_path)
    if not state_path.exists():
        print(f"❌ State not found: {state_path}")
        sys.exit(1)

    state = json.loads(state_path.read_text(encoding="utf-8"))
    state_dir = state_path.parent if state_path.parent != Path(".") else Path(".")
    variant = ""

    if args.wilma:
        regular_path = Path(args.regular_post) if args.regular_post else state_dir / "last_regular_post.json"
        active, source, warning = _resolve_carousel_source(
            regular_path, state, args.allow_fallback, args.max_age_hours
        )
        if active is None:
            print(f"❌ Carousel not generated: {warning}")
            print("   The daily regular post is still owned by wilma_bot.py; no fallback was used.")
            print("   Fix/refresh last_regular_post.json, or pass --allow-fallback for a manual run.")
            sys.exit(1)
        if warning:
            print(f"⚠ {warning}")
        variant = args.variant or ("a" if datetime.now().weekday() == 4 else "b")
        print(f"Generating carousel for {active.get('post_id')} from {source} (variant {variant}).")
    else:
        active = state.get("active_bundle")
        if not active:
            queue = state.get("content_queue", [])
            if not queue:
                # Fallback: most recently posted unused bundle. Reuse a manifest
                # that already belongs to it instead of regenerating a newer one;
                # the workflow commits the first generated slides before the
                # publisher runs, and regeneration would pick a different post.
                pbc = state.get("posted_bundle_content") or {}
                if pbc:
                    carousel_json = state_dir / "carousel.json"
                    latest_key, latest = _latest_unused_post(state, _load_used_ids(state_dir))
                    if latest is None:
                        print("⏭ No unused carousel source — the carousel run will skip.")
                        # Remove any manifest so the publisher cannot fall back to it.
                        carousel_json = state_dir / "carousel.json"
                        if carousel_json.exists():
                            try:
                                carousel_json.unlink()
                            except OSError:
                                pass
                        sys.exit(0)
                    latest_id = str(latest.get("post_id") or latest_key)
                    manifest_id = ""
                    if carousel_json.exists():
                        try:
                            _manifest = json.loads(carousel_json.read_text(encoding="utf-8"))
                            if isinstance(_manifest, dict):
                                manifest_id = str(_manifest.get("post_id") or "")
                        except Exception:
                            manifest_id = ""
                    if manifest_id and _carousel_manifest_usable(
                        carousel_json, state_dir, manifest_id
                    ) and _post_number(manifest_id) >= _post_number(latest_id):
                        print(f"♻️ Reusing generated manifest for {manifest_id}: {str(latest.get('topic'))[:50]}")
                        sys.exit(0)
                    active = {
                        "post_id": latest_id,
                        "topic": latest.get("topic") or "",
                        "pillar": latest.get("pillar") or "General",
                        "master_reflection": latest.get("master_reflection") or "",
                        "captions": latest.get("captions") or {},
                    }
                    print(f"↩ Queue empty — building carousel from most recent unused post {latest_key}: {str(active['topic'])[:50]}")
                else:
                    print("❌ No active bundle, queue, or posted content.")
                    sys.exit(0)
            else:
                active = queue[0]
                state["active_bundle"] = active
                state["content_queue"] = queue[1:]
                state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    post_id = active.get("post_id", "unknown")
    variant_for_manifest = variant if args.wilma else None

    # Guard: a posted A/B arm wins even if the workflow cleared the manifest,
    # otherwise a rerun would regenerate and re-post the same carousel.
    if "carousel_json" not in locals():
        carousel_json = state_dir / "carousel.json"
    ab_ledger = _load_ab_ledger(state_dir) if args.wilma else {}
    ledger_key = f"{post_id}:{variant}" if args.wilma else None
    if args.wilma and ab_ledger.get(ledger_key, {}).get("status") == "posted":
        print(f"⏭ {ledger_key} was already posted; skipping generation.")
        sys.exit(0)
    if carousel_json.exists() and _carousel_manifest_usable(
        carousel_json, state_dir, post_id, variant_for_manifest
    ):
        if args.wilma:
            print(f"♻️ Reusing generated manifest for {ledger_key} (run the publisher).")
            sys.exit(0)
        _mark_used(state_dir, post_id)
        print(f"⏭️ carousel.json already exists for {post_id}. Skipping generation.")
        sys.exit(0)
    if carousel_json.exists():
        print("♻️ Stale carousel manifest (wrong post/variant or missing slides) — regenerating.")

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

    # Wilma: the regular reflection is the source, not a keyword template.
    # If the handoff is too thin, use the narrative fallback and record which
    # one was used so the A/B ledger is honest about the source.
    style = "wilma" if args.wilma else "dark"
    if args.wilma:
        slide_texts, post_caption, slide_source = _wilma_carousel_content(
            active, pillar, topic_clean
        )
        if not post_caption:
            narrative = _build_carousel_narrative(pillar, topic_clean, style="wilma")
            post_caption = narrative.get("post_caption", "")
            slide_source = "reflection+caption"
    else:
        # Build the narrative ONCE. generate_carousel / generate_wilma_carousel
        # each call _build_carousel_narrative internally, and calling it again
        # here produced two separate LLM outputs — the rendered slides and the
        # carousel.json captions disagreed (slide 1 said one thing, the caption
        # said another). One narrative, passed in, drives both.
        narrative = _build_carousel_narrative(pillar, topic_clean, style=style)
        slide_texts = list(narrative.get("slides") or [])
        post_caption = narrative.get("post_caption", "")

    if args.wilma:
        # Primary: Cloudflare backgrounds with Wilma's cream/serif overlay and
        # the selected A/B prompt set. Returns None when unconfigured/failed
        # -> her existing PIL renderer. The variant is recorded so a PIL
        # fallback is not mistaken for a clean A/B result.
        slides = None
        try:
            from scripts.generate_carousel_cloudflare_wilma import (
                generate_carousel_cloudflare_wilma,
            )
            slides = generate_carousel_cloudflare_wilma(
                topic_clean, args.footer, timestamp, slide_texts, variant=variant
            )
        except Exception as _cf_e:
            print(f"  ⚠ Cloudflare Wilma carousel import failed ({_cf_e}) — using PIL fallback.")
        if not slides:
            print("  ⚠ Cloudflare Wilma carousel unavailable — using PIL fallback (A/B backgrounds not live).")
        image_source = "cloudflare" if slides else "pil"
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
        image_source = "cloudflare" if slides else "pil"

    if not slides:
        print("⚠ Carousel generation returned no slides.")
        sys.exit(0)

    # Build structured carousel data: paths + per-slide captions + post caption.
    # Store slide paths relative to the state file's OWN directory; carousel.json
    # lives next to state.json and the publisher resolves them against that
    # directory. Storing CWD-relative paths let one brand's slides leak into
    # the other (the main brand's ./carousel/ leaked into Wilma).
    rel_paths = [os.path.relpath(p, state_dir) for p in slides]
    per_slide = [
        {"path": p, "caption": slide_texts[i] if i < len(slide_texts) else ""}
        for i, p in enumerate(rel_paths)
    ]
    if args.wilma:
        carousel_data = {
            "post_id": post_id,
            "regular_post_id": active.get("post_id"),
            "source": source,
            "variant": variant,
            "style": style,
            "post_caption": post_caption,
            "slides": per_slide,
            "image_source": image_source,
            "slide_source": slide_source,
            "footer": args.footer,
            "generated_at": datetime.now().isoformat(),
            "ledger_key": ledger_key,
        }
    else:
        carousel_data = {
            "post_id": post_id,
            "style": style,
            "post_caption": post_caption,
            "slides": per_slide,
        }
    carousel_json = state_dir / "carousel.json"
    carousel_json.write_text(json.dumps(carousel_data, indent=2), encoding="utf-8")
    if args.wilma:
        ledger = _load_ab_ledger(state_dir)
        ledger[ledger_key] = {
            "post_id": post_id,
            "regular_post_id": active.get("post_id"),
            "source": source,
            "variant": variant,
            "image_source": image_source,
            "slide_source": slide_source,
            "generated_at": datetime.now().isoformat(),
            "status": "generated",
            "slides": [s["path"] for s in per_slide],
        }
        _save_ab_ledger(state_dir, ledger)
        print(f"✓ Logged generated carousel {ledger_key} (status=generated; publisher marks posted)")
    else:
        _mark_used(state_dir, post_id)
    print(f"✓ Wrote {len(slides)} slides to {carousel_json}")
    print("Slides:", [s["path"] for s in per_slide])

if __name__ == "__main__":
    main()
