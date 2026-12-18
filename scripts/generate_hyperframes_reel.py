#!/usr/bin/env python3
"""Generate an engagement-optimized HyperFrames reel from an ig-autobot bundle.

Four templates map to content pillars:
- portrait-editorial: author_voice                      (15s, full-bleed portrait, six complete beats)
- hook-machine:       micro_philosophy, quote            (fast cuts, hook frame, loopable)
- bold-bright:        personalgrowth                     (bright colors, punchy, end CTA)
- educational-save:   nature_metaphor, systems_psychology (save-bait, badges, highlights)
"""
import argparse
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STATE = REPO_ROOT / "state.json"
COMPOSITIONS_DIR = REPO_ROOT / "hyperframes" / "compositions"
TEMPLATES_DIR = COMPOSITIONS_DIR / "templates"

# Map pillar → template name
PILLAR_TEMPLATE = {
    "micro_philosophy": "hook-machine",
    "quote": "hook-machine",
    "author_voice": "portrait-editorial",
    "personalgrowth": "bold-bright",
    "nature_metaphor": "educational-save",
    "systems_psychology": "educational-save",
}

TEMPLATE_FILES = {
    "hook-machine": TEMPLATES_DIR / "hook-machine.html",
    "bold-bright": TEMPLATES_DIR / "bold-bright.html",
    "educational-save": TEMPLATES_DIR / "educational-save.html",
    "portrait-editorial": TEMPLATES_DIR / "portrait-editorial.html",
}

DEFAULT_BRAND_NAME = "THE NINE STITCHES"
DEFAULT_BRAND_HANDLE = "@theninestitches"


def ensure_jinja2() -> bool:
    try:
        import jinja2  # noqa: F401
        return True
    except Exception:
        return False


def sanitize_identifier(value: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9_-]+", "-", value)
    return value.strip("-").lower() or "composition"


def read_state(state_path: Path):
    if not state_path.exists():
        raise FileNotFoundError(f"state.json not found: {state_path}")
    with state_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def choose_template(pillar: str, override: str | None = None) -> str:
    if override:
        return override
    key = (pillar or "").lower()
    return PILLAR_TEMPLATE.get(key, "hook-machine")


def resolve_template_and_duration(pillar: str, duration_s: int | None, template_override: str | None) -> tuple[str, int]:
    """Pick the template and, when unset, its intended default duration."""
    template_name = choose_template(pillar, template_override)
    if duration_s is None:
        duration_s = 15 if template_name == "portrait-editorial" else 9
    return template_name, duration_s


def _is_digital_wellness(topic: str, pillar: str) -> bool:
    """True when the reel is about digital-wellness/screen-time, not a generic topic."""
    text = f"{topic} {pillar}".lower()
    keywords = (
        "digital", "wellness", "well-being", "wellbeing", "screen time", "screen-time",
        "mental health", "attention", "focus", "phone", "social media", "doomscroll",
                "doom scrolling", "scrolling", "notification", "doom", "doomscroll",
                "feedback loop", "screens",
    )
    return any(word in text for word in keywords)


def choose_clean_image(image_rel: str, base: Path | None = None) -> str:
    """Use the text-free source photo for motion graphics.

    The post image has the quote baked into it (plus the publisher logo);
    animating caption text on top of that produces two layers of the same
    words. The renderer writes a sibling ``*_clean.jpg`` without typography.
    """
    if not image_rel:
        return image_rel
    base = base or REPO_ROOT
    path = Path(image_rel)
    clean_sibling = path.with_name(f"{path.stem}_clean{path.suffix}")
    if (base / clean_sibling).exists():
        return str(clean_sibling).replace("\\", "/")
    return image_rel


def resolve_audio_path(raw: str | None, post_id: str | int | None = None) -> str | None:
    """Pick a real audio file for the reel.

    Explicit path wins. Otherwise use a royalty-free track from audio/,
    rotating by post_id so consecutive reels are not identical. The
    pillar templates only embed audio when this resolves to an existing file.
    """
    if raw:
        path = Path(raw)
        if path.exists():
            return str(path.resolve())
    audio_dir = REPO_ROOT / "audio"
    if audio_dir.is_dir():
        tracks = sorted(p for p in audio_dir.glob("*.mp3") if p.stat().st_size > 1000)
        if tracks:
            index = int(post_id) if str(post_id).isdigit() else 0
            return str(tracks[index % len(tracks)].resolve())
    local_reel_audio = REPO_ROOT / "reel_audio.mp3"
    if local_reel_audio.exists() and local_reel_audio.stat().st_size > 1000:
        return str(local_reel_audio.resolve())
    return None


def clean_reel_caption(text: str) -> str:
    """Use only the human caption from a bundled caption field.

    Some agent bundles stored fenced JSON with visualconcept/ctastrategy
    fields (bundle 372). Those production notes must never be animated into
    a reel, even when an older bundle still carries them.
    """
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip().rstrip("`").strip()
    if text.startswith("{"):
        try:
            data = json.loads(text)
            def _find(node):
                if isinstance(node, str):
                    return node.strip()
                if isinstance(node, dict):
                    for key in ("caption", "text", "description", "content", "post"):
                        if isinstance(node.get(key), str):
                            return node[key].strip()
                    for key in ("instagrampost", "linkedinpost", "post", "caption"):
                        if key in node:
                            return _find(node[key]) or ""
                return ""
            found = _find(data)
            if found:
                text = found
        except (ValueError, TypeError):
            # Truncated JSON: recover the human caption field itself.
            match = re.search(
                r'"(?:caption|description|text)"\s*:\s*"((?:\\.|[^"\\])*)(?:"|$)', text
            )
            if match:
                try:
                    text = json.loads('"' + match.group(1) + '"')
                except (ValueError, TypeError):
                    text = match.group(1).replace("\\n", "\n")
    return re.sub(r"\s+", " ", text).strip()


def split_phrases(text: str, max_words: int = 6) -> list:
    words = text.split()
    phrases = []
    for i in range(0, len(words), max_words):
        phrase = " ".join(words[i : i + max_words])
        if phrase:
            phrases.append(phrase)
    return phrases or [text]


def _prepare_hook_machine(post_id, image_rel_path, caption_text, topic, duration_s,
                          brand_name, brand_handle, audio_path):
    """Fast cuts, hook frame first, one phrase at a time, loopable."""
    phrases = split_phrases(caption_text, max_words=5)[:6]
    if not phrases:
        phrases = [topic or "Insight"]

    beats = []
    timeline_parts = []
    cursor = 1.5  # hook frame occupies 0-1.5s
    end_start = round(duration_s - 2.0, 2)
    total = len(phrases)
    slot = max(0.75, min(1.5, (end_start - 2.1) / max(total, 1)))

    for idx, text in enumerate(phrases):
        top = 25 + idx * 10
        beats.append({
            "top": min(top, 75),
            "font_size": 56 if idx == 0 else 40,
            "font_weight": "900" if idx < 2 else "700",
            "text": text.upper(),
        })
        timeline_parts.append(
            f'tl.fromTo("#beat{idx+1}", {{ opacity: 0, y: 30, scale: 0.9 }}, '
            f'{{ opacity: 1, y: 0, scale: 1, duration: 0.25, ease: "back.out(1.7)" }}, '
            f'{round(cursor, 2)})'
        )
        cursor += slot
        # Clear each beat before the next one and before the end card, so the
        # CTA is never covered by a lingering phrase.
        fade_at = round(min(cursor - 0.2, end_start - 0.15), 2)
        timeline_parts.append(
            f'tl.to("#beat{idx+1}", {{ opacity: 0, duration: 0.2, ease: "power2.in" }}, '
            f'{fade_at})'
        )

    return {
        "composition_name": f"bundle-{sanitize_identifier(str(post_id))}",
        "image_rel_path": image_rel_path,
        "duration_s": duration_s,
        "hook_text": (topic or phrases[0] or "HOOK").upper(),
        "beats": beats,
        "timeline_parts": timeline_parts,
        "end_start": end_start,
        "brand_name": brand_name,
        "audio_path": audio_path or "",
    }


def _prepare_bold_bright(post_id, image_rel_path, caption_text, topic, duration_s,
                         brand_name, brand_handle, audio_path):
    """Bright, punchy, rapid slide cuts, end CTA."""
    phrases = split_phrases(caption_text, max_words=5)[:5]
    if not phrases:
        phrases = [topic or "Bold insight"]

    slides = []
    for i, text in enumerate(phrases):
        slide = {"num": str(i + 1), "headline": text.upper()}
        if i == len(phrases) - 1:
            slide["sub"] = f"Follow {brand_handle} for more"
        slides.append(slide)

    slide_timeline = []
    end_start = duration_s - 2.0
    slot = (end_start - 1.0) / max(len(slides), 1)
    for i in range(len(slides)):
        start = 0.8 + i * slot
        end = start + slot - 0.1
        slide_timeline.append({"idx": i + 1, "start": round(start, 2), "end": round(end, 2)})

    return {
        "composition_name": f"bundle-{sanitize_identifier(str(post_id))}",
        "image_rel_path": image_rel_path,
        "duration_s": duration_s,
        "slides": slides,
        "slide_timeline": slide_timeline,
        "end_start": round(end_start, 2),
        "end_headline": "FOLLOW FOR MORE",
        "end_sub": "Save this for later",
        "brand_handle": brand_handle,
        "brand_name": brand_name,
        "audio_path": audio_path or "",
    }


def _clean_editorial_caption(text):
    """Drop emojis, hashtags and CTA lines so they don't become on-screen beats."""
    # Do this before clean_reel_caption(): that helper collapses lines, so a
    # CTA line check after it would see the whole caption as one line.
    text = re.sub(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F]", " ", text)
    text = re.sub(r"#\w+", " ", text)
    kept = []
    for line in text.splitlines():
        low = line.lower()
        if not line.strip():
            continue
        if any(
            marker in low
            for marker in ("tell me below", "comment below", "save this", "follow for more")
        ):
            continue
        if line.strip("# \t\u20e3-–—"):
            kept.append(line)
    return clean_reel_caption(" ".join(kept))


def _split_editorial_beats(text, max_beats=6):
    """Sentence/clause-aware split with a stopword guard and tail-preserving trim.

    Long sentences are chunked at 8 words but the final chunk is kept. When
    there are more beats than the template can show, the middle is compressed
    and the tail is taken from whole sentences (joined if necessary), so the
    final frame ends on the caption's resolution instead of a fragment.
    """
    text = _clean_editorial_caption(text)
    if not text:
        return []

    units = []
    for chunk in re.split(r"(?<=[.!?])\s+", text):
        parts = re.split(r"\s+[—;]\s+|\s+\.\.\.\s*", chunk)
        for part in parts:
            words = part.split()
            if not words:
                continue
            if len(words) <= 10:
                beat = " ".join(words).upper().strip().rstrip(".!?;:")
                if beat:
                    units.append([beat])
            else:
                beats = []
                for i in range(0, len(words), 8):
                    piece = words[i:i + 8]
                    beat = " ".join(piece).upper().strip().rstrip(".!?;:")
                    if not beat:
                        continue
                    # Merge a short final chunk into the previous beat instead
                    # of showing a one-word frame like "LIST".
                    if len(piece) < 4 and beats:
                        beats[-1] = (beats[-1] + " " + beat).strip()
                    else:
                        beats.append(beat)
                if beats:
                    units.append(beats)

    stopwords = {"OF", "THE", "TO", "AND", "OR", "FOR", "WITH", "FROM", "A", "AN"}
    cleaned_units = []
    for unit in units:
        cleaned = []
        for beat in unit:
            words = beat.split()
            while words and words[-1] in stopwords:
                words = words[:-1]
            if words:
                cleaned.append(" ".join(words))
        if cleaned:
            cleaned_units.append(cleaned)
    units = cleaned_units
    beats = [b for unit in units for b in unit]
    if len(beats) <= max_beats:
        return beats

    head = beats[:2]
    remaining = max_beats - 2
    tail_units = []
    used = 0
    for unit in reversed(units):
        if used >= remaining:
            break
        if len(unit) <= remaining - used:
            tail_units.append(unit)
            used += len(unit)
        elif used < remaining:
            # Join the sentence into one beat so the tail stays complete.
            tail_units.append([" ".join(unit).strip()])
            used += 1
    tail = [b for unit in reversed(tail_units) for b in unit]
    selected = head + tail

    seen = set()
    deduped = []
    for beat in selected:
        if beat not in seen:
            seen.add(beat)
            deduped.append(beat)
    return deduped[:max_beats]


def _prepare_portrait_editorial(post_id, image_rel_path, caption_text, topic, duration_s,
                               brand_name, brand_handle, audio_path, beats=None):
    """Full-bleed portrait: hook over the bright top, beats on the dark bottom.

    Unlike the fixed-word splitters, this takes a beat list by default so the
    caption can be cut on meaning and the last beat can land on the resolution
    instead of being truncated on a preposition.
    """
    if beats:
        beat_texts = [str(text).strip().upper() for text in beats if str(text).strip()]
    else:
        beat_texts = _split_editorial_beats(caption_text, max_beats=6)
    if not beat_texts:
        beat_texts = [str(topic or "The pursuit of perfection").upper()]
    beat_texts = beat_texts[:6]

    slides = []
    for idx, text in enumerate(beat_texts):
        slides.append({
            "num": str(idx + 1),
            "headline": text,
            "layout": "top" if idx == 0 else "bottom",
        })

    end_start = round(duration_s - 2.2, 2)
    slot = (end_start - 0.8) / max(len(slides), 1)
    slide_timeline = []
    for idx in range(len(slides)):
        start = round(0.8 + idx * slot, 2)
        end = round(start + slot, 2)
        slide_timeline.append({"idx": idx + 1, "start": start, "end": end})

    return {
        "composition_name": f"bundle-{sanitize_identifier(str(post_id))}",
        "image_rel_path": image_rel_path,
        "duration_s": duration_s,
        "slides": slides,
        "slide_timeline": slide_timeline,
        "end_start": end_start,
        "end_eyebrow": "A REFLECTION",
        "end_headline": "FOLLOW FOR MORE",
        "end_sub": "Save this for later",
        "brand_handle": brand_handle,
        "brand_name": brand_name,
        "audio_path": audio_path or "",
    }


def _prepare_educational_save(post_id, image_rel_path, caption_text, topic, pillar, duration_s,
                              brand_name, brand_handle, audio_path):
    """Educational save-bait: badges only for digital-wellness reels, progress bar, save CTA.

    Uses complete sentence/clause beats, not fixed 5-word chunks, so the final
    frame carries the caption's resolution instead of stopping on a fragment.
    """
    beats = _split_editorial_beats(caption_text, max_beats=4)
    if not beats:
        beats = [topic or "Did you know?"]

    badges_pool = ["DIGITAL WELLNESS", "SCREEN TIME", "MENTAL HEALTH", "PRODUCTIVITY"]
    digital = _is_digital_wellness(topic, pillar)
    frames = []
    for i, text in enumerate(beats):
        frame = {"headline": text}
        if i == 0 and digital:
            frame["badges"] = badges_pool[:3]
        frames.append(frame)

    frame_timeline = []
    end_start = duration_s - 2.0
    slot = (end_start - 1.0) / max(len(frames), 1)
    for i in range(len(frames)):
        start = 0.8 + i * slot
        end = start + slot - 0.1
        frame_timeline.append({"idx": i + 1, "start": round(start, 2), "end": round(end, 2)})

    return {
        "composition_name": f"bundle-{sanitize_identifier(str(post_id))}",
        "image_rel_path": image_rel_path,
        "duration_s": duration_s,
        "frames": frames,
        "frame_timeline": frame_timeline,
        "end_start": round(end_start, 2),
        "brand_name": brand_name,
        "brand_handle": brand_handle,
        "audio_path": audio_path or "",
    }


def generate_composition(
    post_id: str,
    image_rel_path: str,
    caption_text: str,
    pillar: str,
    topic: str,
    duration_s: int | None = None,
    audio_path: str | None = None,
    template_override: str | None = None,
    beats: list[str] | None = None,
    brand_name: str = DEFAULT_BRAND_NAME,
    brand_handle: str = DEFAULT_BRAND_HANDLE,
) -> Path:
    if not ensure_jinja2():
        raise RuntimeError("Jinja2 is required. Install it with: pip install jinja2")

    from jinja2 import Template

    template_name, duration_s = resolve_template_and_duration(
        pillar, duration_s, template_override
    )
    template_path = TEMPLATE_FILES.get(template_name, TEMPLATE_FILES["hook-machine"])
    template = Template(template_path.read_text(encoding="utf-8"))

    safe_id = sanitize_identifier(str(post_id))
    composition_name = f"bundle-{safe_id}"
    output_path = COMPOSITIONS_DIR / f"{composition_name}.html"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if template_name == "portrait-editorial":
        data = _prepare_portrait_editorial(post_id, image_rel_path, caption_text, topic,
                                          duration_s, brand_name, brand_handle, audio_path,
                                          beats=beats)
    elif template_name == "bold-bright":
        data = _prepare_bold_bright(post_id, image_rel_path, caption_text, topic,
                                   duration_s, brand_name, brand_handle, audio_path)
    elif template_name == "educational-save":
        data = _prepare_educational_save(post_id, image_rel_path, caption_text, topic, pillar,
                                           duration_s, brand_name, brand_handle, audio_path)
    else:
        data = _prepare_hook_machine(post_id, image_rel_path, caption_text, topic,
                                    duration_s, brand_name, brand_handle, audio_path)

    rendered = template.render(**data)
    rendered = "\n".join(line.rstrip() for line in rendered.splitlines()) + "\n"
    output_path.write_text(rendered, encoding="utf-8")
    return output_path


def parse_args():
    parser = argparse.ArgumentParser(description="Generate an engagement-optimized HyperFrames reel")
    parser.add_argument("--post_id", required=False, help="Bundle post_id to use")
    parser.add_argument("--resolve-post-id", action="store_true",
                        help="Print the post_id awaiting publish and exit (for CI)")
    parser.add_argument("--image", required=False, help="Relative image path")
    parser.add_argument("--caption", required=False, help="Caption text to animate")
    parser.add_argument("--pillar", required=False, help="Pillar name")
    parser.add_argument("--topic", required=False, help="Topic / hook line")
    parser.add_argument("--duration_s", type=int, default=None, help="Target duration (6-15s); defaults to 15 for author_voice portrait-editorial, otherwise 9")
    parser.add_argument("--state_path", default=str(DEFAULT_STATE), help="Path to state.json")
    parser.add_argument("--audio", required=False, help="Optional audio path")
    parser.add_argument("--template", required=False, help="Override template")
    parser.add_argument("--brand_name", default=DEFAULT_BRAND_NAME, help="Brand name for end card")
    parser.add_argument("--brand_handle", default=DEFAULT_BRAND_HANDLE, help="Brand handle/social")
    return parser.parse_args()


def resolve_bundle_post_id(state):
    """Post_id of the bundle awaiting publish, or '' when none is queued.

    After bot.py --mode generate_all the new bundle is the last content_queue
    entry (bot.py:3649). The publisher later moves it out of the queue, so a
    post-publish state legitimately resolves to ''.
    """
    active = state.get("active_bundle")
    if isinstance(active, dict) and active.get("post_id"):
        return str(active["post_id"])
    queue = state.get("content_queue") or []
    if queue:
        last = queue[-1]
        if isinstance(last, dict):
            return str(last["post_id"]) if last.get("post_id") else ""
        return str(last)
    return ""


def main():
    args = parse_args()
    state = read_state(Path(args.state_path))
    if args.resolve_post_id:
        print(resolve_bundle_post_id(state))
        return
    if not args.post_id:
        raise SystemExit("--post_id is required unless --resolve-post-id is used")

    active = state.get("active_bundle") or {}

    if isinstance(active, int):
        active = None

    if active is None or not isinstance(active, dict):
        if str(active) == str(args.post_id):
            active = {"post_id": active}
        else:
            def _queue_candidate(queue, post_id):
                for b in queue:
                    if isinstance(b, dict):
                        if str(b.get("post_id")) == str(post_id):
                            return b
                    elif str(b) == str(post_id):
                        return {"post_id": b}
                return None
            candidate = _queue_candidate(state.get("content_queue", []), args.post_id)
            if candidate:
                active = candidate
    elif str(active.get("post_id")) != str(args.post_id):
        def _queue_candidate(queue, post_id):
            for b in queue:
                if isinstance(b, dict):
                    if str(b.get("post_id")) == str(post_id):
                        return b
                elif str(b) == str(post_id):
                    return {"post_id": b}
            return None
        candidate = _queue_candidate(state.get("content_queue", []), args.post_id)
        if candidate:
            active = candidate

    # The scheduled HyperFrames job resolves a post from platform_posted_bundles
    # once the daily publisher has consumed the active bundle. That post is no
    # longer in active_bundle/content_queue — it lives in posted_bundle_content,
    # which still carries image/pillar/topic. Without this fallback the job dies
    # with "post_id N not found in state.json" (runs 2026-11-24..27).
    if not active:
        posted = state.get("posted_bundle_content") or {}
        entry = posted.get(str(args.post_id)) or posted.get(int(args.post_id) if str(args.post_id).isdigit() else args.post_id)
        if isinstance(entry, dict):
            active = entry

    if not active:
        raise SystemExit(f"post_id {args.post_id} not found in state.json")

    pillar = args.pillar or active.get("pillar") or ""
    topic = args.topic or active.get("topic") or ""
    raw_image_rel = args.image or active.get("image_clean") or active.get("image") or active.get("story") or ""
    image_rel = choose_clean_image(raw_image_rel)
    image_path = REPO_ROOT / image_rel if image_rel else None
    if not image_path or not image_path.exists():
        # Fall back to the post image if the clean sibling is unavailable.
        image_rel = raw_image_rel
        image_path = REPO_ROOT / image_rel if image_rel else None
    if not image_path or not image_path.exists():
        raise SystemExit(f"Image not found for bundle {args.post_id}: {raw_image_rel}")

    captions = active.get("captions") or {}
    caption_text = clean_reel_caption(
        args.caption or captions.get("instagram") or captions.get("linkedin") or ""
    )
    if not caption_text:
        raise SystemExit(f"No caption available for bundle {args.post_id}")

    # Always refresh the composition asset: an earlier run may have copied the
    # text-baked post image into this path, and the cached file would silently
    # keep the double-text bug.
    target_image_rel = f"bundle-{args.post_id}.jpg"
    target_image_path = COMPOSITIONS_DIR / f"bundle-{args.post_id}.jpg"
    target_image_path.write_bytes(image_path.read_bytes())

    audio_path = resolve_audio_path(args.audio, args.post_id)
    template_audio_rel = ""
    if audio_path:
        template_audio_rel = f"bundle-{args.post_id}{Path(audio_path).suffix}"
        (COMPOSITIONS_DIR / template_audio_rel).write_bytes(Path(audio_path).read_bytes())
    template_used = choose_template(pillar, args.template)

    out = generate_composition(
        post_id=args.post_id,
        image_rel_path=target_image_rel,
        caption_text=caption_text,
        pillar=pillar,
        topic=topic,
        duration_s=args.duration_s,
        audio_path=template_audio_rel,
        template_override=args.template,
        brand_name=args.brand_name,
        brand_handle=args.brand_handle,
    )

    print(f"✅ Wrote composition: {out}")
    print(f"   Image asset : {target_image_path}")
    print(f"   Template    : {template_used}")
    if audio_path:
        print(f"   Audio input : {audio_path}")


if __name__ == "__main__":
    main()
