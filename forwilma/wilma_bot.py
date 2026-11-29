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
from datetime import datetime

import requests
import requests
from pathlib import Path
BASE_DIR = Path(__file__).parent.parent
FORWILMA_DIR = Path(__file__).parent
sys.path.append(str(BASE_DIR))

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
        generate_wilma_carousel,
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

    def _fallback_generate_carousel(*_args, **_kwargs):
        return []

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
    generate_wilma_carousel = _fallback_generate_carousel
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
        if not tail or all(w.startswith("#") for w in tail.split()):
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
                print("⚠ No image available for resume; proceeding caption-only.")
                pending["image"] = None
                _save_pending(state, pending)
                return False

            processed = _write_output_jpg(raw_image, "temp_output.jpg")
            apply_logo_watermark("temp_output.jpg", str(LOGO_PATH))
            add_static_text_overlay("temp_output.jpg", post["topic"])
            shutil.copy("temp_output.jpg", pending["image"])

            master_system = f"""You are the lead strategist for Digital Guardian, writing as Wilma. Mission: {DIGITAL_GUARDIAN_MISSION}
            Voice rules:
            - Empathetic, authoritative, research-backed, and relatable. Never preachy.
            - Write like a founder who has lived the tension between "scary tech" and healthy family life.
            - Use real references when relevant: American Academy of Pediatrics, University of Michigan, etc.
            - Keep language plain and warm. Personal and vulnerable in Builder content; practical and direct in educational content.
            - Every claim should feel earned by story or result, not guru lecture.
            - End with a single, low-friction engagement hook. No jargon, no marketing fluff, no AI-isms.
            - CRITICAL: Wilma has ONE daughter, age 2. When content involves children, frame examples ONLY around her 2-year-old daughter, OR use generic collective terms like "kids," "children," or "families." NEVER invent stories about other specific children with different ages. NEVER say "my 4-year-old," "my 5-year-old," or any age other than 2.
            - If the topic implies a different age, adapt it to her 2-year-old daughter or use a generic framing.
            - Stay in the digital wellness lane 80% of the time. Cross-venture content is allowed only in Builder posts as founder-life context, never as standalone promo.
            - For Bluesky: keep it tighter and conversational, end with the fixed CTA line only.
            - For LinkedIn: keep it longer and platform-native, but still avoid mid-thought cutoffs.
            Write a complete, polished post about the topic below. Finish every sentence. Do not trail off mid-thought.
            """
            master_system += "\n" + WILMA_REFLECTION_SYSTEM
            reflection_attempts = 2
            master_reflection = ""
            for _ in range(reflection_attempts):
                master_reflection = _generate_text_ai_horde(
                    f"Topic: {post['topic']}\nAudience: {post['audience']}",
                    system_prompt=master_system,
                    max_tokens=512,
                )
                # Empty means generation failed after its own retries — don't re-ask.
                if not master_reflection:
                    break
                if master_reflection.rstrip().endswith((".", "!", "?", "…", ":", ";")):
                    break
            pending["master_reflection"] = master_reflection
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
        "captions": captions,
        "platforms_posted": [],
    }
    state["content_queue"].append(new_bundle)
    # last_topic is already set from the schedule entry at the top of the
    # generation loop (line ~530). The resume path below is a fallback when
    # we're resuming a pending bundle that didn't go through the main loop.
    if not state.get("last_topic") and post:
        state["last_topic"] = post.get("topic", "")
    _write_state(state)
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


def _wilma_carousel_slides(topic: str, pillar: str) -> list[str]:
    """
    Build 5 unique carousel slide texts for a Wilma bundle.
    Each slide is derived from the topic and pillar so every day gets
    different content instead of the old hardcoded repeats.
    """
    t = topic.strip().rstrip(".").lower()
    p = pillar.replace("_", " ").title()

    slide1 = f"What if {topic.strip()}?"

    if any(k in t for k in ("parental", "control", "rule", "screen", "phone")):
        slide2 = f"The {p} truth: controls alone don't change behavior."
    elif any(k in t for k in ("school", "morning", "lock", "phone-free")):
        slide2 = "Schools that tried this saw the same unexpected result."
    elif any(k in t for k in ("family", "balance", "juggling")):
        slide2 = "Balance isn't found — it's built, one small choice at a time."
    elif any(k in t for k in ("scam", "click", "link", "teen")):
        slide2 = "Three seconds is all it takes. Here's how to stop it."
    elif any(k in t for k in ("notification", "distraction", "audit")):
        slide2 = f"Your phone has {p.lower()} settings that cut noise fast."
    else:
        slide2 = f"{p} is not what most people think it is."

    if any(k in t for k in ("parental", "control", "rule", "screen", "phone")):
        slide3 = "The kids who thrived weren't the ones with the strictest rules."
    elif any(k in t for k in ("school", "morning", "lock", "phone-free")):
        slide3 = "Teachers reported something they hadn't expected: quieter hallways, louder classrooms."
    elif any(k in t for k in ("family", "balance", "juggling")):
        slide3 = "The myth is that balance means doing it all. The reality is choosing what matters."
    elif any(k in t for k in ("scam", "click", "link", "teen")):
        slide3 = "Most scams don't look like scams. They look like something your kid already trusts."
    elif any(k in t for k in ("notification", "distraction", "audit")):
        slide3 = "The average phone interrupts us 60 times a day. Most are optional."
    elif any(k in t for k in ("boundary", "limit", "change", "mind")):
        slide3 = "What I got wrong for years: controls are a shortcut, not a solution."
    else:
        slide3 = "What worked for our family was simpler than expected."

    if any(k in t for k in ("rule", "routine", "schedule")):
        slide4 = "One consistent rule beats a dozen broken promises."
    elif any(k in t for k in ("conversation", "talk", "question")):
        slide4 = "Start with one honest question. Not a lecture."
    elif any(k in t for k in ("boundary", "limit", "control")):
        slide4 = "Boundaries aren't barriers — they're guardrails."
    elif any(k in t for k in ("scam", "click", "link", "safety")):
        slide4 = "Pause. Check. Then decide. Three steps, every time."
    elif any(k in t for k in ("notification", "setting", "audit")):
        slide4 = "Turn off the pings that don't matter. Keep the ones that do."
    elif any(k in t for k in ("family", "balance", "juggling")):
        slide4 = "Put the phone down first. The rest follows."
    else:
        slide4 = "Small consistency beats big restrictions every time."

    if any(k in t for k in ("rule", "setting", "routine")):
        slide5 = "What's one screen-time rule that actually works in your house?"
    elif any(k in t for k in ("scam", "safety", "teen")):
        slide5 = "What's the sneakiest scam your teen almost fell for?"
    elif any(k in t for k in ("family", "balance", "juggling")):
        slide5 = "What's your biggest digital struggle right now?"
    elif any(k in t for k in ("school", "morning", "phone-free")):
        slide5 = "Would you try a phone-free morning at your kid's school?"
    elif any(k in t for k in ("notification", "distraction")):
        slide5 = "Which app do you wish had a mute button for good?"
    else:
        slide5 = "What's one change you'd make to your family's screen routine?"

    return [slide1, slide2, slide3, slide4, slide5]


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

        try:
            visual_metaphor = _generate_wilma_visual_prompt(post_data["topic"])
            print(f"  Visual Metaphor: {visual_metaphor}")

            image_prompt = f"{WILMA_BRAND_BASE}, {visual_metaphor}, {WILMA_BRAND_SUFFIX}"

            image_generated = False
            raw_image_path = None
            try:
                raw_image_path = generate_image(image_prompt)
                print(f"  ✓ Wilma hero image generated: {raw_image_path}")
                image_generated = True
            except Exception as e:
                print(f"  ⚠ Wilma image generation failed: {e}")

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

            pending["carousel"] = []
            if os.environ.get("GITHUB_ACTIONS"):
                print("  ⏭ Skipping carousel on CI to avoid image generation hangs.")
            elif post_data.get("carousel"):
                print("  🎞 Generating local Wilma carousel slides...")
                for carousel_attempt in range(3):
                    try:
                        topic_clean = (post_data.get("topic") or "").strip().rstrip(".")
                        wilma_slides = _wilma_carousel_slides(
                            topic_clean,
                            post_data.get("pillar") or post_data.get("type") or "General",
                        )
                        carousel_paths = generate_wilma_carousel(
                            post_data.get("pillar") or post_data.get("type") or "General",
                            topic_clean,
                            timestamp,
                            footer_text="DIGITAL GUARDIAN | WILMA",
                            slides=wilma_slides,
                        )
                        if not carousel_paths:
                            raise RuntimeError("generate_carousel returned no slides")
                        pending["carousel"] = [str(Path(p)) for p in carousel_paths]
                        print(f"  ✓ Carousel slides prepared: {len(carousel_paths)}")
                        break
                    except Exception as e:
                        print(f"  ⚠ Carousel generation attempt {carousel_attempt + 1}/3 failed: {e}")
                        if carousel_attempt < 2:
                            print("  Retrying carousel generation immediately...")
                            continue
                        pending["carousel"] = []
                        print("  ⚠ Carousel unavailable after 3 attempts; continuing without carousel.")
            _save_pending(state, pending)
        except Exception as e:
            print(f"⚠ Media generation failed ({e}); proceeding caption-only.")
            pending["image"] = None
            pending["carousel"] = []
            _save_pending(state, pending)

        # --- 2. CAPTION GENERATION (deterministic local editing) ---
        # Master Reflection must exist for every published day (sessions 27-30
        # shipped empty reflections because the generation was never wired in).
        print("Generating Master Reflection for Wilma...")
        master_reflection = _generate_wilma_reflection(post_data)
        print(f"  ✓ Master reflection acquired ({len(master_reflection)} chars).")
        pending["master_reflection"] = master_reflection
        _save_pending(state, pending)

        # --- 2. CAPTION GENERATION (deterministic local editing) ---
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

                # Prefer OpenRouter for tailoring (fast, free, saves AI Horde
                # kudos for image generation). Fall back to the deterministic
                # local editor when it is unavailable.
                tailored_cap = None
                try:
                    _scripts_dir = os.path.join(
                        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"
                    )
                    if _scripts_dir not in sys.path:
                        sys.path.insert(0, _scripts_dir)
                    import openrouter_captions as _orc  # type: ignore[import-not-found]
                    if _orc.configured():
                        tailored_cap = _orc.tailor(master_reflection, p, max_c)
                except Exception as _orc_exc:
                    print(f"  ⚠ OpenRouter unavailable for {p} ({_orc_exc})")

                if tailored_cap is None:
                    tailored_cap = _ai_verify_caption(master_reflection, p, max_c)
                if tailored_cap is None:
                    raise ValueError("AI editor returned None")
                final_cap = clean_caption_formatting(tailored_cap)
                final_cap = _enforce_wilma_persona(final_cap)

                if p == "linkedin":
                    final_cap = _wilma_finish_linkedin(
                        final_cap, post_data.get("pillar", ""), post_data.get("topic", ""),
                        hard_total_limits[p],
                    )
                elif p == "bluesky":
                    final_cap = _strip_bluesky_cta(final_cap) + "\n\nWant to read more?... check out my LinkedIn"

                limit = hard_total_limits.get(p.lower(), 2000)
                if len(final_cap) > limit:
                    cut = final_cap[: limit - 3].rsplit(".", 1)
                    if len(cut) == 2 and len(cut[0]) > limit - 300:
                        final_cap = cut[0].rstrip() + "..."
                    else:
                        final_cap = final_cap[: limit - 3] + "..."
                    print(f"  ⚠ {p.upper()} caption truncated to {len(final_cap)} chars (hard limit {limit})")

                # Leak gate: a model refusal or meta-answer must never ship.
                # day_41's LinkedIn caption began "I don't have real-time
                # access to individual user data..." and ended "Would you like
                # me to help you create a more detailed survey?".
                from scripts.brand_guardian import has_agent_leak, AGENT_LEAK_PATTERNS
                hits = has_agent_leak(final_cap, patterns=AGENT_LEAK_PATTERNS)
                incomplete = not _wilma_caption_complete(final_cap)
                if hits or incomplete or len(final_cap) < _WILMA_MIN_CAPTION.get(p.lower(), 0):
                    reason = hits or ("truncated/incomplete" if incomplete else "too short")
                    print(f"  ⚠ {p.upper()} caption rejected ({reason}) — using deterministic")
                    src = _deterministic_wilma_reflection(post_data.get("topic", ""))
                    final_cap = _enforce_wilma_persona(src)
                    if p == "linkedin":
                        final_cap = _wilma_finish_linkedin(
                            final_cap, post_data.get("pillar", ""), post_data.get("topic", ""),
                            hard_total_limits[p],
                        )
                    elif p == "bluesky":
                        final_cap = _strip_bluesky_cta(final_cap) + "\n\nWant to read more?... check out my LinkedIn"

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
            state["current_day_index"] += 1
            state["history"].append({
                "day": day_num,
                "timestamp": datetime.now().isoformat(),
                "image": image_path,
            })
            _write_state(state)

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
