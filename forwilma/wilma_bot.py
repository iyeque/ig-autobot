import os
import sys
import random
import glob as _glob
import hashlib
import re

# type: ignore[reportAttributeAccessIssue] — Pyright doesn't track io.TextIOWrapper.reconfigure
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[reportAttributeAccessIssue]
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[reportAttributeAccessIssue]

import json
import shutil
import argparse
import json
import os
import sys
from datetime import datetime, timezone

import requests
import requests
from pathlib import Path
BASE_DIR = Path(__file__).parent.parent
FORWILMA_DIR = Path(__file__).parent
sys.path.append(str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "scripts"))


# Load .env if not already loaded (for local testing)
from dotenv import load_dotenv
load_dotenv(dotenv_path=BASE_DIR / '.env')

# Import core logic
from shared_utils import clean_caption_formatting
try:
    from bot import (
        generate_caption,
        generate_image,
        _write_output_jpg,
        add_static_text_overlay,
        generate_reel,
        apply_logo_watermark,
        _ai_verify_caption,
        _generate_text_ai_horde,
        _generate_image_ai_horde,
    )
except Exception as _e:
    import traceback
    print("⚠️ Falling back to Wilma local stubs for missing bot.py helpers")
    traceback.print_exc()

    def _fallback_generate_image_ai_horde(prompt: str) -> str:
        # type: ignore[reportReturnType] — fallback: copy a random existing clean post_ image
        dest = FORWILMA_DIR / "images" / f"day_stub_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        WILMA_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

        candidates: list[str] = []
        for f in sorted(_glob.glob(str(FORWILMA_DIR / "images" / "post_*.png"))):
            # Skip tiny/blank stubs (<30KB) — these are AI Horde failure outputs
            if os.path.getsize(f) < 30000:
                continue
            candidates.append(f)

        if not candidates:
            print(f"  ⚠ Wilma fallback: no clean stub images available, cannot generate image.")
            return ""

        picked = random.choice(candidates)
        print(f"  → Wilma fallback: copying clean stub image "
              f"{os.path.basename(picked)} → {dest.name}")
        try:
            shutil.copy(picked, str(dest))
            return str(dest)
        except Exception as e:
            print(f"  ⚠ Wilma fallback: failed to copy stub image {picked}: {e}")
            return ""

    def _fallback_generate_text_ai_horde(prompt: str, system_prompt: str = "", max_tokens: int = 512) -> str:
        return ""

    def _fallback_add_logo(_path: str, *_args, **_kwargs) -> str:
        return _path

    def _fallback_add_static_overlay(_path: str, _text: str) -> str:
        return _path

    def _fallback_generate_reel(_img: str, _hook: str, _out: str):
        return _out, ""

    def _fallback_generate_caption(*_args, **_kwargs):
        return ""

    def _fallback_sanitize_image_prompt(prompt: str) -> str:
        return (prompt or "").strip()

    def _fallback_extract_hook_text(_text: str) -> str:
        text = (_text or "").strip()
        if not text:
            return ""
        return text.splitlines()[0][:100]

    def _fallback_editor_fallback(caption: str, platform: str, max_chars: int) -> str:
        text = caption.strip()
        if len(text) > max_chars:
            text = text[: max_chars - 3].rstrip() + "..."
        return text.strip()

    def _fallback_get_available_horde_text_models() -> list[str]:
        return []

    def _fallback_write_output_jpg(src: str, dst: str) -> str:
        """Copy src image to dst (best-effort, no processing)."""
        try:
            shutil.copy(src, dst)
        except Exception:
            pass
        return dst

    def _fallback_ai_verify_caption(caption: str, platform: str, max_c: int) -> str:
        """No-op AI verification in fallback mode — return caption as-is."""
        return caption.strip() if caption else ""

    generate_image = _fallback_generate_image_ai_horde
    add_static_text_overlay = _fallback_add_static_overlay
    apply_logo_watermark = _fallback_add_logo
    generate_reel = _fallback_generate_reel
    generate_caption = _fallback_generate_caption
    _generate_text_ai_horde = _fallback_generate_text_ai_horde
    _generate_image_ai_horde = _fallback_generate_image_ai_horde
    sanitize_image_prompt = _fallback_sanitize_image_prompt
    extract_hook_text = _fallback_extract_hook_text
    _editor_fallback = _fallback_editor_fallback
    _get_available_horde_text_models = _fallback_get_available_horde_text_models
    _write_output_jpg = _fallback_write_output_jpg
    _ai_verify_caption = _fallback_ai_verify_caption


# ---------------------------------------------------------------------
# Wilma config and constants
# ---------------------------------------------------------------------
# Cerebras has been removed from the codebase.

# Digital Guardian / Wilma Specific Config
SCHEDULE_FILE = FORWILMA_DIR / "schedule.json"
STATE_FILE = FORWILMA_DIR / "state.json"
WILMA_IMAGES_DIR = FORWILMA_DIR / "images"
LOGO_PATH = FORWILMA_DIR / "DG Logo.png"

# Cloudflare hero-image ledger: regular (non-carousel) Wilma posts use a
# Cloudflare background as the primary source. When a topic has been used
# before, a small atmospheric variant keeps the image from repeating.
CLOUDFLARE_USED_IMAGES = FORWILMA_DIR / "cloudflare_used_heroes.json"
CLOUDFLARE_HERO_VARIANTS = [
    "at dusk",
    "in soft rain",
    "in morning mist",
    "with a single plant",
    "in warm window light",
]

# Mission Context for AI
DIGITAL_GUARDIAN_MISSION = (
    "Digital Guardian is a digital safety platform that simplifies parenting. "
    "Mission: Bridge the gap between children's online exploration and well-being. "
    "Values: Healthy digital habits, fostering family bonds, open conversations, and proactive safety. "
    "Voice: Grounded in real family life, evidence-based, warm, and direct."
)

# WILMA BRAND SETTINGS (Safe, Trustworthy, Nature-Abstract)
WILMA_BRAND_BASE = (
    "ethereal nature photography, soft bokeh, pastel color palette, "
    "dreamlike atmosphere, gentle gradients, abstract organic forms, "
    "no people, no figures, no faces, no hands, no text"
)
WILMA_BRAND_SUFFIX = (
    "fine art print, painterly texture, studio ghibli inspired, "
    "watercolor overlay, serene mood, zentangle patterns, mandala motifs, "
    "tilt-shift blur, macro lens, morning mist, golden hour backlight"
)

# --- Master reflection generation (the source every Wilma caption is built
# from) -----------------------------------------
import requests


_WILMA_REFLECTION_BODIES = [
    (
        "That is the version of this I keep coming back to.\n\n"
        "In our house the phone is rarely the problem. It is the fastest answer "
        "to an older question. When my daughter reaches for it, I have learned "
        "to ask what she was actually looking for — a break, connection, or "
        "simply a quiet moment the day did not otherwise offer her.\n\n"
        "We did not ban screens. We stopped letting them run our lives. One "
        "rule at a time, and we kept the ones that changed the evening rather "
        "than the ones that only sounded strict.\n\n"
        "The rule that mattered was never the rule itself. It was the "
        "conversation we had while we made it.\n\n"
        "What has worked in your house?"
    ),
    (
        "This one stayed with me longer than most.\n\n"
        "The hardest part of parenting around screens was realising the "
        "argument was never about the screen. It was about what the screen "
        "was replacing — a conversation, a moment of boredom, a chance to "
        "be still together.\n\n"
        "We stopped counting minutes and started counting moments. The ones "
        "where everyone was in the same room, not on the same wifi.\n\n"
        "Some evenings that looked like a board game nobody wanted to play. "
        "Other evenings it was just sitting on the couch, phones face-down, "
        "saying nothing at all. Both counted.\n\n"
        "What small shift made the biggest difference in your home?"
    ),
    (
        "I keep returning to this because it changed how I see the whole "
        "problem.\n\n"
        "We spent so long trying to control the device that we forgot to "
        "ask what the device was answering. A bored child, a tired parent, "
        "a house that had gone quiet in the wrong way.\n\n"
        "The phone was never the intruder. It was the guest we invited "
        "because we did not know what else to do with the silence.\n\n"
        "Now we try to fill that silence first — with a question, a walk, "
        "a shared task. The phone still comes out. But it comes out less, "
        "and when it does, it feels like a choice instead of a reflex.\n\n"
        "What fills the silence in your house?"
    ),
    (
        "This is the part I wish someone had told me earlier.\n\n"
        "Every family has a version of this story. The moment you realise "
        "the rule you made was about your own anxiety, not their behaviour. "
        "The moment you see that the screen was just the loudest symptom.\n\n"
        "We started asking different questions. Not \"how much screen time?\" "
        "but \"what are we not doing because of it?\" The answers were "
        "uncomfortable and useful.\n\n"
        "Progress was not linear. Some weeks were better than others. But "
        "the direction mattered more than the pace.\n\n"
        "What question would you ask your family tonight?"
    ),
    (
        "There is a version of this that sounds too simple, and then there "
        "is the version that actually works.\n\n"
        "The simple version says: put the phone away. The real version says: "
        "put something in its place. A walk. A conversation. A shared task "
        "that nobody wants to do but everyone does together.\n\n"
        "We did not become a screen-free family. We became a family that "
        "chose, more often, to be in the same room without a reason.\n\n"
        "That was enough. Not perfect. Not Instagram-worthy. Just enough "
        "to feel like we were living together instead of next to each other.\n\n"
        "What does \"enough\" look like in your house?"
    ),
    (
        """A message last week looked like it was from a courier. It knew the street, the window, and the exact fee it wanted. My first instinct was to tap the link because the story was too specific to be fake. That specificity was the trick. The real courier would not have needed a password or a payment before the package was delivered. I stopped, opened the app, and checked the order there. Nothing arrived, but nothing was taken either.

The lesson was not to be afraid of every message. It was to separate the story from the request. A specific detail can make a fake message feel real; the safe move is to verify the request in the app, not in the message.

What is the last "urgent" message you checked before you tapped?"""
    ),
    (
        """I used to open my phone before I was fully awake. The first thing I saw was a notification, and by the time I had answered it, the day had already started without me. The phone was not the problem; it was the first thing I reached for when I was tired. I started putting the phone in the kitchen the night before, not because I was trying to be disciplined, but because I wanted the first ten minutes of my day to be mine. The morning was quieter. I read one page of a book, made coffee, and let the house wake up slowly. The phone came back later, and the day felt less like a series of pings.

What is the first thing you reach for when you wake up?"""
    ),
    (
        """I tracked our screen time for thirty days. The number was not what I expected. It was not the total that mattered; it was the shape of the day. The phone was not being used all the time. It was being used in small, repeated bursts: a check before dinner, a scroll in the car, a few minutes at bedtime. The total hid the pattern. When we looked at the time of day instead of the total, the fix became clearer: one evening window, one car rule, one bedroom rule. The data did not scold us; it showed us where the small choices were piling up.

What does the time of day tell you about your own screen habits?"""
    ),
    (
        """The feature nobody asked for became the one we kept building. It was not the flashy upgrade; it was the quiet reminder that appeared when a boundary was about to be crossed. I had assumed people would want more control, more data, more settings. What they wanted was a gentler nudge at the moment it mattered. The first version was clumsy, and we changed it after watching someone ignore it. The lesson was not to build more; it was to pay attention to the moment the tool was supposed to help. That changed the roadmap more than any customer request.

What is the quiet feature you wish a tool you use already had?"""
    ),
    (
        """The ten-minute evening reset replaced our family argument loop. It was not a lecture or a new rule; it was a small ritual. After dinner, everyone put their phone in the kitchen, including me. We spent ten minutes on one question: what is one thing that went well today, and one thing that was hard? The first few nights were awkward. The phones were silent, and the silence felt loud. By the end of the week, the argument had moved from the table to a quieter place. The reset did not fix everything, but it gave us a place to start.

What is one question your family could answer in ten minutes?"""
    ),
]


def _deterministic_wilma_reflection(topic: str, trim_one: bool = False) -> str:
    """Deterministic Wilma reflection — no leaked templates, safe for publish.

    Last-resort source when AI Horde is down. There is no model here, so it
    cannot be genuinely topic-specific: it stays in Wilma's voice and uses the
    topic as the frame rather than pretending to have written about it. The
    previous version jammed the topic into a generic sentence ("X is about the
    quiet moment the phone exists to fill"), which read as filler — day_40's
    LinkedIn post shipped that paragraph verbatim.

    Args:
        topic: The reflection topic (e.g. "One charger rule that fixed our morning chaos").
        trim_one: If True, strip a leading "One " from the topic (used by clean fallback).
    """
    t = (topic or "").strip().rstrip(".")
    if t.endswith("?"):
        t = t[:-1]
    if trim_one and t.startswith("One "):
        t = t[4:].strip()
    # A poll topic arrives as "Poll: do you check ...?" — use the question
    # itself as the frame rather than the label.
    if t.lower().startswith("poll:"):
        t = t[len("poll:"):].strip()


    if not t:
        return (
            "The phone is rarely the problem — it is the fastest answer to an "
            "older question. The work is not banning the device. It is finding "
            "what the device was standing in for, and putting something real in "
            "its place.\n\n"
            "We did not ban screens in our house. We stopped letting them run "
            "our lives. One notification at a time, our family slowly found the "
            "space to actually talk again.\n\n"
            "What is one small rule your family could try this week?"
        )

    idx = int(hashlib.md5(t.encode()).hexdigest(), 16) % len(_WILMA_REFLECTION_BODIES)
    body = _WILMA_REFLECTION_BODIES[idx]
    return f"{t}.\n\n{body}"


def _clean_wilma_fallback(topic: str) -> str:
    """Clean deterministic reflection — no leaked templates, safe for publish."""
    return _deterministic_wilma_reflection(topic, trim_one=True)


# --- Theme ledger: catches repeated angles before they become another
# "morning phone rules" or "3 text scams" post. The schedule edits are the
# primary fix; this ledger records what has actually gone out so the next
# topic can be checked against it.
USED_THEMES_FILE = FORWILMA_DIR / "used_themes.json"
_WILMA_THEME_KEYS = (
    ("safety", ("scam", "phish", "permission", "password", "courier", "verify", "link")),
    ("morning", ("morning", "alarm", "breakfast", "scramble", "school", "phone-free")),
    ("bedroom", ("bedroom", "bedtime", "charger", "sleep", "nightstand")),
    ("focus", ("notification", "focus", "deep work", "distraction", "attention")),
    ("data", ("screen time", "tracked", "data", "hours", "thirty days", "30 days")),
    ("builder", ("guardd", "feature", "building", "product", "toddler", "notebook")),
    ("family", ("family", "balance", "dinner", "juggling", "table", "home")),
    ("evening", ("evening", "reset", "wind-down", "walk")),
)


def _wilma_theme_key(topic: str) -> str:
    t = (topic or "").lower()
    for key, words in _WILMA_THEME_KEYS:
        if any(word in t for word in words):
            return key
    return "general"


def _load_used_themes() -> list[dict]:
    try:
        data = json.loads(USED_THEMES_FILE.read_text(encoding="utf-8"))
        used = data.get("used", [])
        return used if isinstance(used, list) else []
    except Exception:
        return []


def _save_used_themes(used: list[dict]) -> None:
    USED_THEMES_FILE.parent.mkdir(parents=True, exist_ok=True)
    USED_THEMES_FILE.write_text(
        json.dumps({"used": used[-100:]}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _record_used_theme(post_id: str, topic: str) -> None:
    used = _load_used_themes()
    used.append({
        "post_id": post_id,
        "topic": topic,
        "theme": _wilma_theme_key(topic),
        "created": datetime.now().isoformat(),
    })
    _save_used_themes(used)


def _theme_repeat_count(topic: str, lookback: int = 6) -> int:
    theme = _wilma_theme_key(topic)
    return sum(
        1 for entry in _load_used_themes()[-lookback:]
        if entry.get("theme") == theme
    )


# Minimum acceptable caption length per platform. A thin caption is not a post:
# day_42's LinkedIn post shipped a 329-char paragraph, day_40 a 332-char one.
_WILMA_MIN_CAPTION = {
    "bluesky": 80,
    "linkedin": 400,
    "threads": 60,
    "instagram": 200,
    "pinterest": 200,
    "youtube": 200,
    "facebook": 200,
}

_WILMA_BRAND = "Wilma / Digital Guardian"
_WILMA_VOICE = "First-person, warm, plain, anti-lecture; a parent of one 2-year-old daughter; never preach or lecture."


_WILMA_CTA_ONLY_MARKERS = (
    "want to read more",
    "check out my linkedin",
    "read the rest on linkedin",
    "read more on linkedin",
    "continue reading on linkedin",
    "full post on linkedin",
    "follow for more",
    "digitalguardianwellness.org",
)


def _wilma_caption_complete(text: str) -> bool:
    """True only if the caption BODY ends with terminal punctuation.

    Trailing hashtag/CTA-only lines are ignored. This catches mid-word and
    mid-sentence truncation that the min-length + leak gates miss: Wilma
    day_8/day_11 LinkedIn shipped "not in something that" / "because no"
    (456-490 chars, above the 400 minimum, no leak pattern) because the
    OpenRouter tailoring returned a finish_reason=length partial completion.
    A complete caption ends in . ! ? … or a closing quote/paren.
    """
    if not text or not text.strip():
        return False
    lines = text.rstrip().splitlines()
    while lines:
        tail = lines[-1].strip()
        cta_only = (
            len(tail) < 300
            and any(marker in tail.lower() for marker in _WILMA_CTA_ONLY_MARKERS)
        )
        if not tail or all(w.startswith("#") for w in tail.split()) or cta_only:
            lines.pop()
            continue
        break
    body = "\n".join(lines).rstrip()
    if not body:
        return False
    return body.endswith((".", "!", "?", "…", '"', "”", ")"))


# Source of truth for Wilma reflections. Used by AI Horde, OpenRouter and the
# resume path so depth does not depend on which generator happens to answer.
WILMA_REFLECTION_SYSTEM = (
    "You are Wilma, a parent of one 2-year-old daughter and the founder of "
    "Digital Guardian. Write a first-person reflection in warm, plain, "
    "evidence-based language. Never preach or lecture. "
    "Give the reader four things: (1) one concrete scene with a time, place, "
    "object or setting they can picture; (2) the mechanism — why the behaviour "
    "changed, not only that it changed; (3) one small action they can try "
    "tonight; (4) a single honest closing question. "
    "Use real, checkable references only when you are certain of them. "
    "Never invent statistics or children of other ages. "
    "Do not add links, URLs or calls to action — the pipeline appends them. "
    "Finish every sentence. No AI-isms, no placeholders, no meta commentary."
)

# Free resources verified on digitalguardianwellness.org. The browser
# extension and desktop app are described as in progress, never as shipped.
_WILMA_SITE_CTAS = {
    "safety": (
        "We put the same thinking into a free five-step family agreement "
        "covering screen time, safety and respect: "
        "digitalguardianwellness.org/family-agreements"
    ),
    "reset": (
        "If you want a plan instead of another promise, build one with our "
        "free screen-time and family-agreement tools: "
        "digitalguardianwellness.org/screen-time"
    ),
    "focus": (
        "We are building a browser extension and desktop app to make these "
        "boundaries easier to keep. Until then, the free tools are live at "
        "digitalguardianwellness.org/screen-time"
    ),
    "builder": (
        "This is why we are building the browser extension and desktop app — "
        "boundaries that live where the distraction does. Free tools and "
        "field notes: digitalguardianwellness.org"
    ),
}

_WILMA_CONCRETE_ACTIONS = (
    (("scam", "link", "permission", "phish"),
     "Tonight, write one rule for unknown links into your family agreement: pause, check the sender, then ask before tapping."),
    (("dinner", "meal", "table", "charging"),
     "Tonight, move one phone out of the room before the first plate lands — and notice what fills the silence."),
    (("bedroom", "sleep", "night", "wind-down"),
     "This week, move the charger out of the bedroom and leave one lamp on instead of one more scroll."),
    (("notification", "focus", "deep work", "attention"),
     "Try one hour with every non-human notification off. Keep calls from real people, silence the rest."),
    (("screen time", "hours", "tracked", "data"),
     "Pick one thirty-minute window that is phone-free and write it into your family agreement tonight."),
    (("parental control", "rule", "boundary", "monitor"),
     "Explain one existing rule to your child tonight and ask them what they would change about it."),
    (("poll", "sandbox", "experiment"),
     "Vote in the poll, then tell us the one rule your house actually keeps."),
)

_WILMA_DETAIL_RE = re.compile(
    r"\b(tonight|morning|evening|dinner|bedtime|kitchen|bedroom|table|hour|"
    r"minute|thirty|\d+|notification|charger|agreement|workshop|rule)\b",
    re.IGNORECASE,
)


def _wilma_concrete_line(topic: str) -> str:
    """A specific, testable action drawn from the topic keywords."""
    t = (topic or "").lower()
    for keys, action in _WILMA_CONCRETE_ACTIONS:
        if any(k in t for k in keys):
            return action
    return "Try one room, one hour and one device-free habit tonight."


def _wilma_site_cta(pillar: str, topic: str) -> str:
    t = (topic or "").lower()
    if any(k in t for k in ("poll", "sandbox", "experiment")):
        return "Tell us what happened in your house: digitalguardianwellness.org/community"
    key = (pillar or "").strip().lower()
    return _WILMA_SITE_CTAS.get(key, _WILMA_SITE_CTAS["reset"])


def _wilma_finish_linkedin(body: str, pillar: str, topic: str, limit: int = 2000) -> str:
    """Assemble a complete LinkedIn post: body + concrete detail + site CTA + tags.

    Never truncates mid-sentence to fit — it drops whole trailing paragraphs
    instead, so the completeness gate cannot reject a capped post.
    """
    tags = "#DigitalGuardian #DigitalParenting #DigitalSafety #ParentingTips"
    text = (body or "").strip()
    if not _WILMA_DETAIL_RE.search(text):
        text = f"{text}\n\n{_wilma_concrete_line(topic)}".strip()
    cta = _wilma_site_cta(pillar, topic)
    suffix = f"\n\n{cta}\n\n{tags}"
    while len(text) + len(suffix) > limit and "\n\n" in text:
        text = text.rsplit("\n\n", 1)[0].rstrip()
    if len(text) + len(suffix) > limit:
        # Last resort: keep complete sentences only.
        sentences = re.split(r"(?<=[.!?])\s+", text)
        while sentences and len(" ".join(sentences)) + len(suffix) > limit:
            sentences.pop()
        text = " ".join(sentences).strip()
    return f"{text}{suffix}"




def _truncate_wilma_caption(text: str, p: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    cut = text[: limit - 3].rsplit(".", 1)
    if len(cut) == 2 and len(cut[0]) > limit - 300:
        final_cap = cut[0].rstrip() + "..."
    else:
        final_cap = text[: limit - 3] + "..."
    print(f"  ⚠ {p.upper()} caption truncated to {len(final_cap)} chars (hard limit {limit})")
    return final_cap


def _assemble_wilma_candidate(candidate: str, p: str, post_data: dict, hard_limit: int) -> str:
    final_cap = clean_caption_formatting(candidate)
    final_cap = _enforce_wilma_persona(final_cap)
    if p == "linkedin":
        final_cap = _wilma_finish_linkedin(
            final_cap, post_data.get("pillar", ""), post_data.get("topic", ""),
            hard_limit,
        )
    elif p == "bluesky":
        final_cap = _strip_bluesky_cta(final_cap) + "\n\nWant to read more?... check out my LinkedIn"
    return _truncate_wilma_caption(final_cap, p, hard_limit)


def _wilma_caption_problem(text: str, p: str) -> str | None:
    from scripts.brand_guardian import has_agent_leak, AGENT_LEAK_PATTERNS
    hits = has_agent_leak(text, patterns=AGENT_LEAK_PATTERNS)
    if hits:
        return "agent leak"
    if not _wilma_caption_complete(text):
        return "truncated/incomplete"
    if len(text) < _WILMA_MIN_CAPTION.get(p.lower(), 0):
        return "too short"
    return None


def _wilma_try_candidate(candidate: str, source: str, p: str, post_data: dict, hard_limit: int):
    # Check the draft before appending the platform CTA/tags, otherwise a
    # mid-sentence cut can be masked by a closing line and shipped.
    if not _wilma_caption_complete(candidate):
        return candidate, source, "truncated/incomplete"
    final_cap = _assemble_wilma_candidate(candidate, p, post_data, hard_limit)
    return final_cap, source, _wilma_caption_problem(final_cap, p)


def _reflection_body(master_reflection: str, hard_limit: int) -> str | None:
    """Build a complete-body caption from the master reflection.

    Uses only sentences that already end in terminal punctuation, so the
    last-resort caption cannot reintroduce a truncated sentence. Leaves room
    for the concrete line, CTA, and tags added by the platform assembler.
    """
    text = (master_reflection or "").strip()
    if len(text) < 200:
        return None
    body_budget = max(200, int(hard_limit * 0.6))
    sentences = re.split(r"(?<=[.!?])\s+", text)
    complete = [
        s.strip() for s in sentences
        if s.strip().endswith((".", "!", "?", "…", '"', "”", ")"))
    ]
    if not complete:
        return None
    body = ""
    for sentence in complete:
        candidate = (body + " " + sentence).strip()
        if len(candidate) > body_budget:
            break
        body = candidate
    return body or None


def _wilma_template_caption(
    post_data: dict,
    p: str,
    hard_limit: int,
    master_reflection: str | None = None,
) -> str:
    """Last-resort caption, preferring the master reflection over a topic template."""
    bodies = []
    reflection_body = _reflection_body(master_reflection, hard_limit)
    if reflection_body:
        bodies.append(reflection_body)
    bodies.append(_deterministic_wilma_reflection(post_data.get("topic", "")))

    fallback = None
    for src in bodies:
        final_cap = _enforce_wilma_persona(src)
        if p == "linkedin":
            final_cap = _wilma_finish_linkedin(
                final_cap, post_data.get("pillar", ""), post_data.get("topic", ""),
                hard_limit,
            )
        elif p == "bluesky":
            final_cap = _strip_bluesky_cta(final_cap) + "\n\nWant to read more?... check out my LinkedIn"
        final_cap = _truncate_wilma_caption(final_cap, p, hard_limit)
        if fallback is None:
            fallback = final_cap
        if _wilma_caption_problem(final_cap, p) is None:
            return final_cap
    # Both sources failed validation; still return the topic-based caption
    # rather than leaving the platform without a post.
    return fallback or _truncate_wilma_caption(
        _enforce_wilma_persona(_deterministic_wilma_reflection(post_data.get("topic", ""))),
        p, hard_limit,
    )


def _wilma_choose_caption(
    p: str,
    post_data: dict,
    hard_limit: int,
    make_template,
    get_ai,
    get_second_chance,
    get_local_editor,
):
    """AI -> second-chance AI -> local editor -> template, in that order."""
    getters = (
        ("ai", get_ai),
        ("second-chance", get_second_chance),
        ("local-editor", get_local_editor),
    )
    last_problem = "no candidate"
    for source, getter in getters:
        try:
            candidate = getter()
        except Exception as exc:
            last_problem = f"{source} error: {exc}"
            print(f"  ⚠ {p.upper()} {source} candidate failed ({exc})")
            continue
        if candidate is None:
            last_problem = f"{source} unavailable"
            continue
        final_cap, used_source, problem = _wilma_try_candidate(
            candidate, source, p, post_data, hard_limit
        )
        if problem is None:
            return final_cap, used_source
        last_problem = problem
        print(f"  ⚠ {p.upper()} {source} caption rejected ({problem}) — trying next source")
    final_cap = make_template()
    print(f"  ⚠ {p.upper()} caption rejected ({last_problem}) — using last-resort caption")
    return final_cap, "last-resort"


def _wilma_select_caption(
    master_reflection: str,
    p: str,
    max_c: int,
    post_data: dict,
    hard_limit: int,
    orc,
    ai_verify,
):
    """Build the ladder getters and select a caption for one platform."""
    state = {"tailored": None}

    def get_ai():
        if orc is None or not orc.configured():
            return None
        state["tailored"] = orc.tailor(
            master_reflection, p, max_c,
            brand=_WILMA_BRAND, voice=_WILMA_VOICE,
        )
        return state["tailored"]

    def get_second_chance():
        if orc is None or not orc.configured():
            return None
        source = state["tailored"] if state["tailored"] is not None else master_reflection
        return orc.finish_or_shorten(
            source, p, max_c,
            brand=_WILMA_BRAND, voice=_WILMA_VOICE,
            draft=state["tailored"] is not None,
        )

    def get_local_editor():
        return ai_verify(master_reflection, p, max_c)

    return _wilma_choose_caption(
        p,
        post_data,
        hard_limit,
        make_template=lambda: _wilma_template_caption(
                        post_data, p, hard_limit, master_reflection
                    ),
        get_ai=get_ai,
        get_second_chance=get_second_chance,
        get_local_editor=get_local_editor,
    )


def _generate_wilma_reflection(post_data: dict) -> str:
    """Generate the Wilma master reflection for a scheduled day.

    Fallback chain (a silent failure is never acceptable — an empty reflection
    poisons every downstream caption and the content gate):
      1. AI Horde (the pipeline default, when healthy)
      2. OpenRouter free tier — same model chain the content judge uses
      3. deterministic reflection derived from the topic
    """
    topic = (post_data.get("topic") or "").strip()
    audience = post_data.get("audience") or ""
    user = f"Topic: {topic}\nAudience: {audience}"

    # 1) AI Horde (pipeline default)
    # A truncated completion (no closing punctuation) is not usable, but the
    # call itself succeeded — so retry rather than discarding it. Run #157
    # returned a cut-off reflection and this check fell straight through to
    # the deterministic template with no log line at all, which is why
    # day_42 shipped a 263-char stub while the log showed no failure.
    for attempt in range(1, 4):
        raw = _generate_text_ai_horde(
            f"Topic: {topic}\nAudience: {audience}",
            max_tokens=512,
            system_prompt=WILMA_REFLECTION_SYSTEM,
        )
        if not raw:
            # Hard failure (403 / no models / unhealthy) — already logged by
            # the generator; retrying would only repeat it.
            break
        text = raw.strip()
        if len(text) <= 40:
            print(f"  ⚠ AI Horde reflection too short ({len(text)} chars) — retrying")
            continue
        if text.rstrip().endswith((".", "!", "?", "…", ";")):
            if attempt > 1:
                print(f"  ✓ Master reflection via AI Horde (attempt {attempt})")
            return text
        print(
            f"  ⚠ AI Horde reflection truncated on attempt {attempt} "
            f"({len(text)} chars, no closing punctuation) — retrying"
        )
    print("  ⚠ AI Horde did not return a usable reflection — trying next source")

    # 2) OpenRouter free tier (judge-verified chain)
    try:
        _scripts_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "scripts"
        )
        if _scripts_dir not in sys.path:
            sys.path.insert(0, _scripts_dir)
        import openrouter_captions as _orc  # type: ignore[import-not-found]

        if _orc.configured():
            system = WILMA_REFLECTION_SYSTEM
            for mdl in ("nvidia/nemotron-nano-9b-v2:free", "liquid/lfm-2.6b"):
                try:
                    resp = requests.post(
                        "https://openrouter.ai/api/v1/chat/completions",
                        headers={
                            "Authorization": f"Bearer {os.environ.get('OPENROUTER_API_KEY', '')}",
                            "HTTP-Referer": "https://github.com/iyeque/ig-autobot",
                            "X-Title": "ig-autobot",
                        },
                        json={
                            "model": mdl,
                            "messages": [
                                {"role": "system", "content": system},
                                {"role": "user", "content": user},
                            ],
                            "max_tokens": 512,
                            "temperature": 0.0,
                        },
                        timeout=90,
                    )
                    if resp.status_code == 200:
                        msg = (resp.json().get("choices") or [{}])[0].get("message", {})
                        text = (msg.get("content") or msg.get("reasoning") or "").strip()
                        if len(text) > 60 and text.rstrip().endswith(
                            (".", "!", "?", "…", ";")
                        ):
                            return text
                except Exception:
                    continue
    except Exception:
        pass

    # 3) Gate the deterministic fallback — never ship a leaked reflection
    text = _deterministic_wilma_reflection(topic)
    try:
        from scripts.brand_guardian import has_agent_leak, AGENT_LEAK_PATTERNS
        hits = has_agent_leak(text, patterns=AGENT_LEAK_PATTERNS)
        if hits:
            print(f"  ⚠ Wilma gate blocked leaked reflection ({hits}); using clean fallback")
            text = _clean_wilma_fallback(topic)
    except Exception:
        pass

    return text


# ---------------------------------------------------------------------
# Local helpers
# ---------------------------------------------------------------------
def _read_schedule():
    with open(SCHEDULE_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

def _read_state():
    if STATE_FILE.exists():
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                state = json.load(f)
                if "content_queue" not in state:
                    state["content_queue"] = []
                return state
        except Exception:
            pass
    return {"current_day_index": 0, "history": [], "content_queue": []}

def _write_state(state):
    tmp_path = STATE_FILE.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, STATE_FILE)

def _write_last_regular_post(bundle: dict) -> None:
    """Write the regular post the Fri/Sun carousel workflow must derive from.

    The daily generator owns the hero, reflection and captions; the carousel
    workflow owns the carousel. This file is the handoff between them and
    prevents the carousel from falling back to a stale or unrelated bundle.
    """
    payload = {
        "post_id": bundle.get("post_id"),
        "timestamp": bundle.get("timestamp"),
        "image": bundle.get("image"),
        "master_reflection": bundle.get("master_reflection") or "",
        "captions": bundle.get("captions") or {},
        "topic": bundle.get("topic") or "",
        "pillar": bundle.get("pillar") or "",
        "type": bundle.get("type") or "",
        "audience": bundle.get("audience") or "All",
        "platforms_posted": bundle.get("platforms_posted") or [],
        "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
    }
    tmp_path = FORWILMA_DIR / "last_regular_post.json.tmp"
    tmp_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    os.replace(tmp_path, FORWILMA_DIR / "last_regular_post.json")

# --- Pending-bundle helpers for mid-run failure recovery ---
def _save_pending(state, pending_data):
    state["pending_bundle"] = pending_data
    _write_state(state)

def _load_and_clear_pending(state):
    pending = state.pop("pending_bundle", None)
    if pending:
        _write_state(state)
    return pending


# ---------------------------------------------------------------------
# Resume / recovery
# ---------------------------------------------------------------------

def _try_resume_pending_wilma(state, platforms):
    """Resume a partially-generated Wilma bundle. Returns True if resumed."""
    pending = _load_and_clear_pending(state)
    if not pending:
        return False

    # Carousels are owned by the Fri/Sun carousel workflow. Never resume a
    # stale carousel into the regular bundle; regenerate it from the handoff.
    pending["carousel"] = []

    print(f"\n🔄 Resuming pending Wilma bundle: {pending.get('post_id')}")

    image_ok = pending.get("image") and os.path.exists(pending["image"])
    reflection_ok = bool(pending.get("master_reflection"))
    post = pending.get("post")

    if not image_ok or not reflection_ok:
        if not post:
            print("  ❌ Cannot resume: post data missing")
            return False
        try:
            print("  ⚠ Regenerating Wilma media assets...")
            visual_metaphor = _generate_wilma_visual_prompt(post["topic"])
            image_prompt = f"{WILMA_BRAND_BASE}, {visual_metaphor}, {WILMA_BRAND_SUFFIX}"

            if pending.get("image") and os.path.exists(pending["image"]):
                raw_image = pending["image"]
                print(f"  ♻️ Reusing existing Wilma image for resume: {raw_image}")
            else:
                print("⚠ No image available for resume; generating a new one...")
                cloudflare_hero_path = (
                    f"images/cloudflare_hero_{pending['post_id']}_"
                    f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                )
                raw_image, image_source = _generate_wilma_hero_image(
                    image_prompt,
                    post.get("topic", ""),
                    pending["post_id"],
                    cloudflare_hero_path,
                )
                if not raw_image:
                    print("⚠ Image generation failed; proceeding caption-only.")
                    pending["image"] = None
                    _save_pending(state, pending)
                    return False
                print(f"  ✓ Resume image generated ({image_source}): {raw_image}")

            processed = _write_output_jpg(raw_image, "temp_output.jpg")
            apply_logo_watermark("temp_output.jpg", str(LOGO_PATH))
            add_static_text_overlay("temp_output.jpg", post["topic"])
            shutil.copy("temp_output.jpg", pending["image"])

            if not pending.get("master_reflection"):
                print("  ⚠ Missing master reflection; regenerating...")
                pending["master_reflection"] = _generate_wilma_reflection(post)
                print(f"  ✓ Wilma reflection regenerated ({len(pending['master_reflection'])} chars)")

            _save_pending(state, pending)
            print("  ✓ Wilma media regenerated")
        except Exception as e:
            print(f"  ❌ Resume failed: {e}")
            _save_pending(state, pending)
            return False
    else:
        print("  ✓ Reusing existing Wilma media assets")

    captions = pending.get("bundle_captions", {})
    for p in platforms:
        if captions.get(p):
            continue
        try:
            limits = {"bluesky": 300, "linkedin": 1800}
            hard_total_limits = {"bluesky": 300, "linkedin": 2000}
            # Floor: a thin caption is not a post. Day_41 shipped a 968-char
            # model refusal; a short generic answer is the same class of
            # failure even when it is not a leak.
            min_caps = {"bluesky": 80, "linkedin": 400}
            max_c = limits.get(p.lower(), 1800)
            source = (pending.get("master_reflection") or "").strip()
            if not source:
                # An empty source invites the model to answer the topic as a
                # question about itself — day_41's LinkedIn caption began
                # "I don't have real-time access to individual user data...".
                print(f"  ⚠ Wilma {p}: empty master_reflection — using deterministic source")
                source = _deterministic_wilma_reflection(post.get("topic", ""))
            tailored_cap = _ai_verify_caption(source, p, max_c)
            tailored_cap = tailored_cap if tailored_cap is not None else ""
            final_cap = clean_caption_formatting(tailored_cap) or ""
            final_cap = _enforce_wilma_persona(final_cap)
            if p == "linkedin":
                final_cap = _wilma_finish_linkedin(
                    final_cap, post.get("pillar", ""), post.get("topic", ""),
                    hard_total_limits[p],
                )
            elif p == "bluesky":
                final_cap = _strip_bluesky_cta(final_cap) + "\n\nWant to read more?... check out my LinkedIn"
            limit = hard_total_limits.get(p.lower(), 2000)
            if len(final_cap) > limit:
                final_cap = final_cap[: limit - 3] + "..."

            # Leak gate: a model refusal or meta-answer must never ship.
            from scripts.brand_guardian import has_agent_leak, AGENT_LEAK_PATTERNS
            hits = has_agent_leak(final_cap, patterns=AGENT_LEAK_PATTERNS)
            incomplete = not _wilma_caption_complete(final_cap)
            if hits or incomplete or len(final_cap) < min_caps.get(p.lower(), 0):
                reason = hits or ("truncated/incomplete" if incomplete else "too short")
                print(f"  ⚠ Wilma {p} caption rejected ({reason}) — using deterministic")
                final_cap = _enforce_wilma_persona(_deterministic_wilma_reflection(post.get("topic", "")))
                if p == "linkedin":
                    final_cap = _wilma_finish_linkedin(
                        final_cap, post.get("pillar", ""), post.get("topic", ""),
                        hard_total_limits[p],
                    )
                elif p == "bluesky":
                    final_cap = _strip_bluesky_cta(final_cap) + "\n\nWant to read more?... check out my LinkedIn"

            captions[p] = final_cap
            print(f"  ✓ Wilma caption for {p}: {len(final_cap)} chars")
        except Exception as e:
            print(f"  ⚠ Wilma caption failed for {p}: {e}")
            captions[p] = ""

    new_bundle = {
        "post_id": pending["post_id"],
        "timestamp": pending["timestamp"],
        "image": pending["image"],
        "carousel": pending.get("carousel") or [],
        "master_reflection": pending.get("master_reflection") or "",
        "captions": captions,
        "platforms_posted": [],
        "type": post.get("type", "TOFU"),
        "pillar": post.get("pillar", ""),
        "topic": post.get("topic", ""),
        "audience": post.get("audience", "All"),
        "platforms_prepared": list(platforms),
    }
    state["content_queue"].append(new_bundle)
    _record_used_theme(pending["post_id"], post.get("topic", ""))
    # last_topic is already set from the schedule entry at the top of the
    # generation loop (line ~530). The resume path below is a fallback when
    # we're resuming a pending bundle that didn't go through the main loop.
    if not state.get("last_topic") and post:
        state["last_topic"] = post.get("topic", "")
    _write_state(state)
    _write_last_regular_post(new_bundle)
    state.pop("pending_bundle", None)
    _write_state(state)
    print(f"  ✅ Wilma pending bundle resumed. Queue: {len(state['content_queue'])} items.\n")
    return True


# ---------------------------------------------------------------------
# Visual / prompt helpers
# ---------------------------------------------------------------------
def _generate_wilma_visual_prompt(topic):
    """
    Uses a deterministic fallback to turn a literal topic into a safe, abstract visual metaphor.
    """
    return topic


def _cloudflare_hero_enabled() -> bool:
    """True when the Cloudflare Workers AI credentials are available."""
    return bool(
        os.environ.get("CLOUDFLARE_ACCOUNT_ID")
        and os.environ.get("CLOUDFLARE_API_TOKEN")
    )


def _load_cloudflare_used() -> list[dict]:
    try:
        data = json.loads(CLOUDFLARE_USED_IMAGES.read_text(encoding="utf-8"))
        used = data.get("used", [])
        return used if isinstance(used, list) else []
    except Exception:
        return []


def _save_cloudflare_used(used: list[dict]) -> None:
    CLOUDFLARE_USED_IMAGES.parent.mkdir(parents=True, exist_ok=True)
    CLOUDFLARE_USED_IMAGES.write_text(
        json.dumps({"used": used[-100:]}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _cloudflare_hero_prompt(image_prompt: str, topic: str = "") -> str:
    """Add a non-repeating atmospheric variant when the topic has been used."""
    used = _load_cloudflare_used()
    same_topic = sum(
        1 for entry in used
        if (entry.get("topic") or "").strip().lower()
        == (topic or "").strip().lower()
    )
    if same_topic:
        variant = CLOUDFLARE_HERO_VARIANTS[same_topic % len(CLOUDFLARE_HERO_VARIANTS)]
        return f"{image_prompt}, {variant}"
    return image_prompt


def _record_cloudflare_hero(
    prompt: str, output_path: str, topic: str = "", post_id: str = ""
) -> None:
    used = _load_cloudflare_used()
    used.append({
        "post_id": post_id,
        "topic": topic,
        "prompt": prompt,
        "image": output_path,
        "created": datetime.now().isoformat(),
    })
    _save_cloudflare_used(used)


def _generate_wilma_hero_cloudflare(
    image_prompt: str,
    output_path: str,
    topic: str = "",
    post_id: str = "",
) -> str:
    """Primary regular-image source: one Cloudflare background, branded later.

    Returns the saved image path on success, or "" when Cloudflare is
    unconfigured or fails. The caller falls back to AI Horde, then the clean
    base pool, so a Cloudflare outage never blocks the post.
    """
    if not _cloudflare_hero_enabled():
        print("  ⏭ Cloudflare hero not configured; using AI Horde")
        return ""
    try:
        from cloudflare_image_utils import cf_background
    except Exception as e:
        print(f"  ⚠ Cloudflare hero module unavailable: {e}")
        return ""
    prompt = _cloudflare_hero_prompt(image_prompt, topic)
    try:
        img = cf_background(
            prompt,
            os.environ["CLOUDFLARE_ACCOUNT_ID"],
            os.environ["CLOUDFLARE_API_TOKEN"],
        )
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        img.save(out, format="JPEG", quality=92, optimize=True)
        _record_cloudflare_hero(prompt, str(out), topic, post_id)
        print(f"  ✓ Cloudflare hero image: {out}")
        return str(out)
    except Exception as e:
        print(f"  ⚠ Cloudflare hero failed: {e}")
        return ""


def _generate_wilma_hero_image(
    image_prompt: str,
    topic: str = "",
    post_id: str = "",
    output_path: str = "",
) -> tuple[str, str]:
    """Return (raw_image_path, source) with Cloudflare first, AI Horde fallback."""
    if not output_path:
        output_path = (
            f"images/cloudflare_hero_{post_id or 'single'}_"
            f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        )
    raw = _generate_wilma_hero_cloudflare(
        image_prompt, output_path, topic, post_id
    )
    if raw:
        return raw, "cloudflare"
    raw = generate_image(image_prompt)
    if raw:
        return raw, "ai_horde"
    return "", "none"


def _strip_bluesky_cta(text: str) -> str:
    """Remove common CTAs from Bluesky captions so only the hardcoded LinkedIn CTA remains."""
    if not text:
        return ""
    lines = text.splitlines()
    cleaned = []
    cta_markers = [
        "Want to read more?... check out my LinkedIn",
        "check out my LinkedIn",
        "Read the rest on LinkedIn",
        "Read more on LinkedIn",
        "Continue reading on LinkedIn",
        "Full post on LinkedIn",
        "Follow for more",
        "👉 Follow",
        "Save this",
        "Share this",
        "Comment below",
    ]
    for line in lines:
        stripped = line.strip()
        if not stripped:
            cleaned.append("")
            continue
        is_cta = False
        for marker in cta_markers:
            if marker.lower() in stripped.lower():
                is_cta = True
                break
        if not is_cta:
            cleaned.append(line)
    text = "\n".join(cleaned).strip()
    while text.endswith("\n\n\n"):
        text = text[:-1]
    return text


def _enforce_wilma_persona(caption: str) -> str:
    """
    Hard guard for Wilma voice rules.
    1. Wilma is a parent with ONE daughter, age 2.
    2. If the caption invents other specific children or wrong ages, coerce to
       either 'my 2-year-old daughter' or generic 'kids/children'.
    """
    if not caption:
        return caption
    import re

    caption = re.sub(
        r"\bmy\s+\d+-year-old(?:[\s-]+(?:old\s+)?(daughter|son|child|kid))?\b",
        "my 2-year-old daughter",
        caption,
        flags=re.IGNORECASE,
    )
    caption = re.sub(
        r"\bmy\s+(child|kid|toddler|baby)\b",
        "my 2-year-old daughter",
        caption,
        flags=re.IGNORECASE,
    )
    caption = re.sub(
        r"\b(?:a|an)\s+\d+-year-old(?:[\s-]+(?:old\s+)?(daughter|son|child|kid))?\b",
        "a 2-year-old",
        caption,
        flags=re.IGNORECASE,
    )
    caption = re.sub(
        r"\bour\s+\d+-year-old(?:[\s-]+(?:old\s+)?(daughter|son|child|kid))?\b",
        "my 2-year-old daughter",
        caption,
        flags=re.IGNORECASE,
    )
    caption = re.sub(
        r"\b(?:a|an)\s+\d+-year-old\b",
        "a 2-year-old",
        caption,
        flags=re.IGNORECASE,
    )
    caption = re.sub(
        r"\b(?:One|Two|Three|Four|Five|Six|Seven|Eight|Nine|Ten|Eleven|Twelve|Thirteen|Fourteen|Fifteen|Sixteen|Seventeen|Eighteen|Nineteen|Twenty)-year-old(?:[\s-]+(?:old\s+)?(daughter|son|child|kid))?\b",
        "2-year-old",
        caption,
        flags=re.IGNORECASE,
    )
    caption = re.sub(
        r"\bmy\s+son\b",
        "my daughter",
        caption,
        flags=re.IGNORECASE,
    )
    return caption


# ---------------------------------------------------------------------
# Main generation loop
# ---------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Digital Guardian (Wilma) Bot")
    parser.add_argument("--platform", type=str, default="linkedin", choices=["linkedin", "bluesky"],
                      help="Target platform for single-post mode")
    parser.add_argument("--mode", type=str, default="single", choices=["single", "generate_all"],
                      help="Mode: single or generate_all")
    args = parser.parse_args()

    if args.mode == "generate_all":
        platforms = ["linkedin", "bluesky"]
        print(f"🚀 UNIFIED WILMA MODE: Creating assets for {platforms}")
    else:
        platforms = [args.platform]

    state = _read_state()
    os.chdir(str(FORWILMA_DIR))
    schedule = _read_schedule()

    # --- CONTENT QUEUE LOGIC ---
    # The queue is a staging area; bundles there may already have been consumed
    # by a publisher (promoted to active, platforms_posted populated). Count only
    # truly un-consumed bundles (no platforms_posted and still in queue).
    raw_queue = state.get("content_queue", [])
    unconsumed = [b for b in raw_queue if not b.get("platforms_posted")]
    target_buffer = 1
    current_buffer = len(unconsumed)

    if args.mode == "generate_all":
        if current_buffer >= target_buffer:
            print(f"✅ Wilma buffer is full ({current_buffer}/{target_buffer}). Nothing to generate.")
            return
        to_generate = target_buffer - current_buffer
        print(f"🔄 Wilma Buffer status: {current_buffer}/{target_buffer}. Generating {to_generate} new bundles...")

        # Resume any pending Wilma bundle from a previous partial run first
        if _try_resume_pending_wilma(state, platforms):
            current_buffer = len(state.get("content_queue", []))
            to_generate = max(0, target_buffer - current_buffer)
            state["current_day_index"] += 1
            _write_state(state)
            print(f"Wilma buffer after resume: {current_buffer}/{target_buffer}. {to_generate} more to generate.")
    else:
        to_generate = 1

    generated = 0
    _full_cycles = 0
    _max_cycles = 2  # safety: never loop more than 2 full passes
    while generated < to_generate:
        if state["current_day_index"] >= len(schedule):
            print("🎉 Schedule complete! Restarting...")
            state["current_day_index"] = 0
            state["schedule_cycle"] = state.get("schedule_cycle", 0) + 1
            _write_state(state)
            _full_cycles += 1
            if _full_cycles >= _max_cycles:
                print("⚠️ All schedule days already posted. Nothing new to generate.")
                break

        post_data = schedule[state["current_day_index"]]
        day_num = post_data["day"]
        repeat = _theme_repeat_count(post_data.get("topic", ""))
        if repeat:
            print(
                f"  ⚠ Theme '{_wilma_theme_key(post_data.get('topic', ''))}' "
                f"seen {repeat}x recently; checking the reflection angle"
            )
        # Keep last_topic in sync with the schedule entry for this day —
        # this is the source of truth, not the pending post object.
        state["last_topic"] = post_data.get("topic", "")
        _write_state(state)

        posted_history = state.get("platform_posted_bundles", {})
        already_posted = (
            f"day_{day_num}" in posted_history.get("linkedin", []) and
            f"day_{day_num}" in posted_history.get("bluesky", [])
        )
        cycle = state.get("schedule_cycle", 0)
        post_id = f"day_{day_num}" if cycle == 0 else f"day_{day_num}_c{cycle}"
        if already_posted and cycle == 0:
            print(f"  ⏭️ Day {day_num} already posted to both platforms; advancing schedule.")
            state["current_day_index"] += 1
            _write_state(state)
            continue

        if already_posted and cycle > 0:
            print(f"  🔄 Cycle {cycle}: Day {day_num} already posted — regenerating with fresh captions.")

        existing_ids = {b.get("post_id") for b in state.get("content_queue", [])}
        if post_id in existing_ids:
            print(f"  ⏭️ Day {day_num} already queued; skipping to next day.")
            state["current_day_index"] += 1
            _write_state(state)
            continue

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        image_name = f"day{day_num}_{timestamp}.jpg"
        image_path = f"images/{image_name}"

        pending = {
            "post_id": post_id,
            "timestamp": timestamp,
            "post": post_data,
            "image": image_path,
            "master_reflection": None,
            "bundle_captions": {},
        }

        # --- 1. MEDIA GENERATION (step-by-step with progress save) ---
        image_available = False
        raw_image_path = None
        master_reflection = ""

        try:
            visual_metaphor = _generate_wilma_visual_prompt(post_data["topic"])
            print(f"  Visual Metaphor: {visual_metaphor}")

            image_prompt = f"{WILMA_BRAND_BASE}, {visual_metaphor}, {WILMA_BRAND_SUFFIX}"

            image_generated = False
            raw_image_path = None
            image_source = "none"
            cloudflare_hero_path = (
                f"images/cloudflare_hero_{pending['post_id']}_{timestamp}.jpg"
            )
            try:
                raw_image_path, image_source = _generate_wilma_hero_image(
                    image_prompt,
                    post_data.get("topic", ""),
                    pending["post_id"],
                    cloudflare_hero_path,
                )
                print(f"  ✓ Wilma hero image generated ({image_source}): {raw_image_path}")
                image_generated = bool(raw_image_path)
            except Exception as e:
                print(f"  ⚠ Wilma image generation failed: {e}")
                raw_image_path = None
                image_source = "none"

            if image_generated and raw_image_path:
                processed = _write_output_jpg(raw_image_path, "temp_output.jpg")
                apply_logo_watermark("temp_output.jpg", str(LOGO_PATH))
                add_static_text_overlay("temp_output.jpg", post_data["topic"])
                shutil.copy("temp_output.jpg", image_path)
                print(f"✓ Image saved: {image_path}")
                pending["image"] = image_path
            else:
                # AI Horde image generation failed — try clean-base fallback
                print("⚠ Image generation failed; trying clean-base fallback...")
                try:
                    # Ensure scripts/ is importable from forwilma/
                    import sys as _sys
                    _scripts_dir = str(Path(__file__).resolve().parent.parent / "scripts")
                    if _scripts_dir not in _sys.path:
                        _sys.path.insert(0, _scripts_dir)
                    from wilma_fallback_base import get_next_base  # type: ignore[import-not-found]
                    fallback_output = f"images/{pending['post_id']}_fallback.jpg"
                    fallback_path = get_next_base(post_data.get("topic", ""), fallback_output)
                    if fallback_path:
                        processed = _write_output_jpg(fallback_path, "temp_output.jpg")
                        apply_logo_watermark("temp_output.jpg", str(LOGO_PATH))
                        add_static_text_overlay("temp_output.jpg", post_data["topic"])
                        shutil.copy("temp_output.jpg", image_path)
                        print(f"✓ Fallback image saved: {image_path}")
                        pending["image"] = image_path
                    else:
                        pending["image"] = None
                        print("⚠ No clean bases available; proceeding caption-only.")
                except Exception as e:
                    print(f"⚠ Fallback mechanism error: {e}")
                    pending["image"] = None
                    print("⚠ Proceeding caption-only.")

            # --- Master reflection before the regular post is finalized so
            # the carousel handoff (last_regular_post.json) is complete.
            print("Generating Master Reflection for Wilma...")
            master_reflection = _generate_wilma_reflection(post_data)
            print(f"  ✓ Master reflection acquired ({len(master_reflection)} chars).")
            pending["master_reflection"] = master_reflection
            _save_pending(state, pending)

            # Carousels are owned by the Fri/Sun wilma_carousel workflow,
            # which derives them from last_regular_post.json. This regular
            # path must not generate a second carousel or a second owner.
            pending["carousel"] = []
            _save_pending(state, pending)
        except Exception as e:
            print(f"⚠ Media generation failed ({e}); proceeding caption-only.")
            pending["image"] = None
            pending["carousel"] = []
            _save_pending(state, pending)

        # --- 2. CAPTION GENERATION (AI -> second-chance -> local editor -> template) ---
        # The master reflection is generated above, before the captions and
        # the carousel handoff, so everything uses the same source.
        bundle_captions = {}
        for p in platforms:
            print(f"  Tailoring for {p.upper()}...")
            try:
                limits = {"bluesky": 250, "threads": 450, "instagram": 1400,
                          "linkedin": 1800, "pinterest": 450, "youtube": 400, "facebook": 500}
                hard_total_limits = {"bluesky": 300, "threads": 500, "pinterest": 500,
                                     "instagram": 1600, "linkedin": 2000, "youtube": 600, "facebook": 600}
                max_c = limits.get(p.lower(), 1800)

                # An empty or stub reflection makes the model answer the topic
                # as a question about itself — day_41's caption began "I don't
                # have real-time access to individual user data...". Substitute
                # the deterministic source first so the model always has real
                # material to work from.
                if len((master_reflection or "").strip()) < 200:
                    print(f"  ⚠ {p.upper()}: reflection too thin — using deterministic source")
                    master_reflection = _deterministic_wilma_reflection(post_data.get("topic", ""))

                # Caption ladder: AI -> second-chance AI -> deterministic local
                # editor on the master reflection -> template. The template is
                # only for an empty/thin reflection or total model failure; it
                # must not replace the original reflection early.
                hard_limit = hard_total_limits.get(p.lower(), 2000)
                _orc = None
                try:
                    _scripts_dir = os.path.join(
                        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"
                    )
                    if _scripts_dir not in sys.path:
                        sys.path.insert(0, _scripts_dir)
                    import openrouter_captions as _orc  # type: ignore[import-not-found]
                except Exception as _orc_exc:
                    print(f"  ⚠ OpenRouter unavailable for {p} ({_orc_exc})")

                final_cap, chosen_source = _wilma_select_caption(
                    master_reflection,
                    p,
                    max_c,
                    post_data,
                    hard_limit,
                    _orc,
                    _ai_verify_caption,
                )
                print(f"  ✓ Caption for {p}: {len(final_cap)} chars (source={chosen_source})")

                bundle_captions[p] = final_cap
                pending["bundle_captions"][p] = final_cap
                _save_pending(state, pending)
                print(f"  ✓ Caption for {p}: {len(final_cap)} chars")

            except Exception as e:
                print(f"  ⚠ Skipping {p} for this bundle due to caption generation failure: {e}")
                bundle_captions[p] = ""
                pending["bundle_captions"][p] = ""
                _save_pending(state, pending)

        # --- 3. ADD TO QUEUE ---
        carousel_paths = pending.get("carousel") or []
        new_bundle = {
            "post_id": post_id,
            "timestamp": timestamp,
            "image": image_path,
            "carousel": carousel_paths,
            "captions": bundle_captions,
            # The reflection must travel with the bundle. Without this key the
            # queue entry (and every later posted_bundle_content copy) has an
            # empty master_reflection — day_40/41/42 all shipped mr=0c even
            # though the log recorded the reflection as acquired.
            "master_reflection": master_reflection,
            "platforms_posted": [],
            "type": post_data.get("type", "TOFU"),
            "pillar": post_data.get("pillar", ""),
            "topic": post_data.get("topic", ""),
            "audience": post_data.get("audience", "All"),
            "platforms_prepared": list(platforms),
        }

        if args.mode == "generate_all":
            state["content_queue"].append(new_bundle)
            _record_used_theme(post_id, post_data.get("topic", ""))
            state["current_day_index"] += 1
            state["history"].append({
                "day": day_num,
                "timestamp": datetime.now().isoformat(),
                "image": image_path,
            })
            _write_state(state)
            _write_last_regular_post(new_bundle)

            state.pop("pending_bundle", None)
            _write_state(state)

            timestamp = datetime.now().isoformat()
            for platform in platforms:
                flag_path = Path(f"wilma_{platform}_ready.flag")
                try:
                    flag_path.write_text(timestamp, encoding="utf-8")
                except Exception:
                    pass
            print(f"✅ Wilma Bundle Day {day_num} added to queue and ready flags written.")
            generated += 1
        else:
            shutil.copy("temp_output.jpg", "output.jpg")
            with open("wilma_bundle.json", "w", encoding="utf-8") as f:
                json.dump(bundle_captions, f, indent=2)
            for p in platforms:
                with open(f"wilma_{p}_ready.flag", "w") as f:
                    f.write(timestamp)
            print("✓ Wilma single mode assets ready.")
            return

    print(f"✓ Wilma generation cycle complete. Queue: {len(state['content_queue'])} items.")


if __name__ == "__main__":
    main()
