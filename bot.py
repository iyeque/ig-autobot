import os
import hashlib
import sys
import glob

# type: ignore[reportAttributeAccessIssue] — Pyright doesn't track io.TextIOWrapper.reconfigure on all platforms
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[reportAttributeAccessIssue]
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[reportAttributeAccessIssue]

import time
import json
import shutil
import uuid
import argparse
import re
import subprocess
import textwrap
import random
import numpy as np
import requests
import base64
from typing import Any, Dict, Optional, List, Union
import PyPDF2
from datetime import datetime
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageOps
from dotenv import load_dotenv
from pathlib import Path

try:
    import json_repair
except ImportError:
    json_repair = None  # type: ignore[misc, assignment]

# Try MoviePy imports at top level for consistency, with fallback
try:
    from moviepy.editor import VideoClip, AudioFileClip
except ImportError:
    VideoClip = None  # type: ignore
    AudioFileClip = None  # type: ignore

# Load .env file
dotenv_path = Path(__file__).parent / '.env'
if dotenv_path.exists():
    load_dotenv(dotenv_path=dotenv_path)
    print(f"Loaded .env from {dotenv_path}")

# Environment / config
OCR_SPACE_API_KEY = os.environ.get("OCR_SPACE_API_KEY", "")

CAPTION_FILE = "caption.txt"

def sanitize_image_prompt(prompt: str) -> str:
    """Return a Cloudflare-safe visual prompt.

    Some LLM routes prepend <think> reasoning; that text is not a visual
    prompt and pushed requests past Cloudflare's 2048-char /prompt limit
    (HTTP 400 on 2026-11-28), needlessly falling through to AI Horde.
    """
    text = (prompt or "").strip()
    low = text.lower()
    if "</think>" in low:
        text = text[low.index("</think>") + len("</think>"):]
    elif "<think>" in low:
        text = text[low.index("<think>") + len("<think>"):]
    text = re.sub(r"^\s*(thinking process|reasoning|analysis)\s*:?\s*", "", text, flags=re.I)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:2048]

def _read_posts() -> list[dict]:
    try:
        if os.path.exists("posts.json"):
            with open("posts.json", "r", encoding="utf-8") as f:
                data = json.load(f)
                posts = data.get("posts", []) if isinstance(data, dict) else data
                return [p for p in posts if isinstance(p, dict)]
    except Exception as e:
        print(f"Error reading posts.json: {e}")
    return []

def _write_posts(posts: list[dict]) -> None:
    """Write the posts list back to posts.json (preserving the 'posts' key)."""
    try:
        with open("posts.json", "w", encoding="utf-8") as f:
            json.dump({"posts": posts}, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"Error writing posts.json: {e}")

def extract_hook_text(_text: str) -> str:
    text = (_text or "").strip()
    if not text:
        return ""
    first_line = text.splitlines()[0].strip()
    # Preserve full short topic/hook text; only truncate very long strings.
    if len(first_line) <= 120:
        return first_line
    return first_line[:117].rstrip() + "..."

def generate_story_image(_source: str, _prefix: str, _text: str, _out: str) -> str:
    return _out

def _editor_fallback(caption: str, platform: str, max_chars: int) -> str:
    text = caption.strip()
    if len(text) > max_chars:
        text = text[: max_chars - 3].rstrip() + "..."
    return text.strip()


# Function to generate timestamped filename in 'images' folder
def get_output_path(ext="png"):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join(os.getcwd(), "images", f"post_{timestamp}.{ext}")

MAX_BOOK_CONTEXT_CHARS = 2000

# Book-specific constants
BOOK_TITLE = os.environ.get("BOOK_TITLE", "The Nine Stitches")
BOOK_AUTHOR = os.environ.get("BOOK_AUTHOR", "M.W.E. Wigman")
BOOK_URL = os.environ.get("BOOK_URL", "")

def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


# Phase 1 / Step 4: Brand consistency controls
BRAND_MODE = _env_flag("BRAND_MODE", True)
STATIC_TEXT_OVERLAY = _env_flag("STATIC_TEXT_OVERLAY", False)

HASHTAG_CLUSTERS = {
    # Cluster 1 — Micro-Philosophy
    "micro_philosophy": [
        "#TheNineStitches",
        "#PhilosophyDaily",
        "#ModernPhilosophy",
        "#DeepThoughtsDaily",
        "#MindsetShift",
        "#InnerWorkJourney",
        "#ThoughtfulLiving",
        "#LifePhilosophy",
        "#WisdomOfTheDay",
        "#ReflectiveThoughts",
        "#MindfulReflections",
        "#ExistentialThoughts",
        "#PhilosophyCommunity",
        "#DailyPhilosophy",
    ],
    # Cluster 2 — Nature Metaphors
    "nature_metaphor": [
        "#TheNineStitches",
        "#NatureMetaphor",
        "#NatureWisdom",
        "#LessonsFromNature",
        "#EcoPhilosophy",
        "#Bioluminescence",
        "#SystemsInNature",
        "#NaturePatterns",
        "#FractalNature",
        "#MacrocosmMicrocosm",
        "#NatureIsTeacher",
        "#NatureInspiredWisdom",
        "#EarthBasedPhilosophy",
    ],
    # Cluster 3 — Systems Psychology
    "systems_psychology": [
        "#TheNineStitches",
        "#SystemsThinking",
        "#CognitiveBias",
        "#MindsetScience",
        "#PsychologyDaily",
        "#InnerWorkJourney",
        "#SelfAwarenessPractice",
        "#EmotionalResilience",
        "#ShadowWorkJourney",
        "#BehaviorPatterns",
        "#ThoughtPatterns",
        "#MindsetGrowth",
        "#SelfUnderstanding",
    ],
    # Cluster 4 — Author Voice
    "author_voice": [
        "#TheNineStitches",
        "#AuthorLife",
        "#WritersJourney",
        "#IndieAuthorLife",
        "#WritersOfInstagram",
        "#WritingWisdom",
        "#CreativeProcess",
        "#BookWritingJourney",
        "#AuthorThoughts",
        "#BehindTheBook",
        "#WritersCommunity",
        "#WritingPhilosophy",
    ],
    # Cluster 5 — Quotes
    "quote": [
        "#TheNineStitches",
        "#QuoteOfTheDay",
        "#PhilosophyQuotes",
        "#MindsetQuotes",
        "#DeepQuotesDaily",
        "#BookQuotes",
        "#WisdomQuotes",
        "#ThoughtProvokingQuotes",
        "#LiteraryQuotes",
        "#ModernWisdom",
        "#DailyWisdom",
        "#QuoteCollectors",
    ],
}

PILLAR_WEIGHTS = {
    "micro_philosophy": 0.30,
    "nature_metaphor": 0.25,
    "systems_psychology": 0.20,
    "author_voice": 0.15,
    "quote": 0.10,
}
PILLAR_HISTORY_WINDOW = 8

# Editorial lens passed to the caption tailor. Without this, every pillar
# produced the same generic "reflection + question" shape — the pillar only
# drove image prompts and hashtag clusters. Each lens gives the copy a
# distinct job so the four pillars read as four different kinds of post.
PILLAR_CAPTION_LENSES = {
    "micro_philosophy": (
        "One small, concrete observation carrying unexpected weight. No grand "
        "claim, no life lessons — let the detail do the work and stop early."
    ),
    "nature_metaphor": (
        "Reason from the natural world to the human one. The image is the "
        "argument: describe what it does before you say what it means."
    ),
    "systems_psychology": (
        "Name the loop, incentive or feedback pattern under the behaviour. "
        "Show the mechanism, not just the feeling; avoid diagnosing the reader."
    ),
    "author_voice": (
        "Speak as a writer who has finished things badly. Craft, doubt, and "
        "the quiet discipline of returning to the page — never pitch the book."
    ),
    "quote": (
        "Let the quoted line carry the meaning. Keep the surrounding note "
        "short and unornamented; no paraphrase of the quote."
    ),
}

# Global quality and feeling (Grounded and Cinematic)
BRAND_BASE = (
    "hyper-realistic cinematic photography, dramatic natural lighting, deep shadows, "
    "sharp textures, professional composition, moody atmosphere, 8k resolution"
)

# Pillar-specific palettes and styles for variety
PILLAR_AESTHETICS = {
    "nature_metaphor": "macro photography of weathered ancient stone and moss, deep forest greens and slate grey, sharp detail, wet textures",
    "systems_psychology": "expansive mountain landscape at blue hour, dramatic peaks, silver and deep indigo palette, vast atmospheric perspective",
    "micro_philosophy": "sunlight piercing through heavy storm clouds (God rays), dramatic high contrast, gold and charcoal color palette",
    "author_voice": "dark academic still life, old ink-stained mahogany, candlelight, deep shadows, rich espresso and amber tones",
    "quote": "minimalist architectural nature, a single leaf on dark water, ripples, high contrast, monochromatic depth"
}

BRAND_SUFFIX = (
    "no humans, no faces, no text, hyper-realistic detail, cohesive color palette, 8k resolution, sharp focus"
)

# Brand-safe variations (replaces noisy/random wide modifiers)
BRAND_MODIFIERS = [
    "dramatic side-lighting",
    "sharp macro focus",
    "golden hour highlights",
    "cinematic fog and light rays",
    "intricate crystalline structures",
    "deep volcanic sand textures",
    "moody storm-light",
    "polished obsidian reflections",
]

GENERIC_MODIFIERS = [
    "macro photography, extreme detail",
    "wide angle landscape, atmospheric perspective",
    "representational nature, realistic lighting",
    "minimalist composition, high contrast",
    "soft focus, cinematic bokeh",
    "crisp textures, sharp focus",
]


def _write_output_jpg(src_path: str, out_path: str = "output.jpg") -> str:
    """Normalizes image to 1080x1350 JPEG for Instagram."""
    try:
        from PIL import Image
        img = Image.open(src_path).convert("RGB")
        target_w, target_h = 1080, 1350
        src_w, src_h = img.size
        
        # Calculate scaling to cover the target area
        scale = max(target_w / src_w, target_h / src_h)
        new_w = int(src_w * scale)
        new_h = int(src_h * scale)
        
        try:
            resample = Image.Resampling.BICUBIC
        except Exception:
            resample = 3 # Fallback for older Pillow
            
        img = img.resize((new_w, new_h), resample)
        
        # Center crop
        left = (new_w - target_w) // 2
        top = (new_h - target_h) // 2
        right = left + target_w
        bottom = top + target_h
        img = img.crop((left, top, right, bottom))
        
        print(f"DEBUG: Saving image with dimensions: {img.size}")
        img.save(out_path, format="JPEG", quality=90, optimize=True)
        return out_path
    except Exception as e:
        print(f"PIL processing failed for {src_path}: {e}")
        try:
            if not out_path.endswith(".jpg") and not out_path.endswith(".jpeg"):
                out_path += ".jpg"
            with open(src_path, "rb") as r, open(out_path, "wb") as w:
                w.write(r.read())
            return out_path
        except Exception:
            return ""


def _fetch_ambient_music(output_path: str = "reel_audio.mp3") -> tuple[str, str]:
    """
    Checks local 'audio/' folder first, then falls back to curated reliable URLs.
    Returns (path, title).
    """
    # 1. Check local audio directory
    local_dir = "audio"
    if os.path.exists(local_dir):
        try:
            local_files = [f for f in os.listdir(local_dir) if f.lower().endswith('.mp3')]
            if local_files:
                chosen = random.choice(local_files)
                print(f"Using local audio: {chosen}")
                return os.path.join(local_dir, chosen), chosen.rsplit('.', 1)[0]
        except Exception as e:
            print(f"Local audio access error: {e}")

    # 2. Curated Reliable Source (Verified 2026 Direct Links)
    FALLBACKS = [
        ("https://incompetech.com/music/royalty-free/mp3-royalty-free/Healing.mp3", "Healing"),
        ("https://incompetech.com/music/royalty-free/mp3-royalty-free/Relaxing.mp3", "Relaxing"),
        ("https://incompetech.com/music/royalty-free/mp3-royalty-free/Meditation.mp3", "Meditation"),
        ("https://incompetech.com/music/royalty-free/mp3-royalty-free/Peaceful%20Ponder.mp3", "Peaceful Ponder"),
        ("https://incompetech.com/music/royalty-free/mp3-royalty-free/Morning%20Prayer.mp3", "Morning Prayer"),
        ("https://incompetech.com/music/royalty-free/mp3-royalty-free/Garden%20Music.mp3", "Garden Music"),
        ("https://www.no-copyright-music.com/wp-content/uploads/2021/09/DeeperMeaning.mp3", "Deeper Meaning"),
    ]
    
    random.shuffle(FALLBACKS)
    
    for url, title in FALLBACKS:
        try:
            print(f"Attempting to fetch ambient music: {title}")
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            }
            r = requests.get(url, headers=headers, timeout=45)
            r.raise_for_status()
            
            # Basic validation: ensure it's actually an MP3 or at least not small HTML
            if len(r.content) < 50000: # Smaller than 50KB is likely an error page
                continue
                
            with open(output_path, "wb") as f:
                f.write(r.content)
            return output_path, title
        except Exception as e:
            print(f"Failed to download {title}: {e}")
            continue

    return "", ""




def _caption_is_incomplete(text: str) -> bool:
    """
    Heuristic: flag captions that appear to end mid-sentence or mid-clause
    rather than at a natural boundary.
    """
    t = text.strip()
    if not t:
        return True
    # If the last line is only a hashtag-like tail and the line before it doesn't
    # end with sentence punctuation, consider it potentially incomplete.
    lines = t.splitlines()
    last = lines[-1].strip()
    if last.startswith('#'):
        meaningful = lines[:-1]
        if not meaningful:
            return True
        # Hashtags appended but no final sentence boundary above them
        return not meaningful[-1].rstrip().endswith(('.', '!', '?', '…', ':', ';'))
    # Final punctuation checks
    if t[-1] in '.!?…:;':
        return False
    # Ends mid-word or mid-phrase
    if t[-1] in (' ', '\t'):
        return True
    return False


def _has_mid_sentence_break(text: str) -> bool:
    """
    Detect paragraphs that end mid-clause (weak words, prepositions, articles,
    conjunctions, trailing gerunds) which typically indicate an AI truncation
    rather than a deliberate line break.
    """
    weak_endings = (
        'a ', 'an ', 'the ', 'and ', 'but ', 'or ', 'nor ', 'yet ', 'so ',
        'in ', 'on ', 'at ', 'by ', 'for ', 'from ', 'to ', 'with ', 'without ',
        'within ', 'upon ', 'among ', 'between ', 'because ', 'since ', 'although ',
        'though ', 'while ', 'if ', 'unless ', 'until ', 'whereas ', 'that ',
        'which ', 'who ', 'whom ', 'whose ',
    )
    paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
    if len(paragraphs) < 2:
        return False
    # Flag any paragraph before the last one that ends with a weak word or phrase
    for idx, para in enumerate(paragraphs[:-1]):
        lower = para.lower()
        # Check if paragraph ends on a weak standalone word or segment
        if any(lower.endswith(we) for we in weak_endings):
            return True
        # Check if last line of paragraph is extremely short and doesn't end in strong punctuation
        last_line = para.splitlines()[-1].strip()
        if len(last_line) < 60 and not last_line.endswith(('.', '!', '?', '…', ':', ';', ',”')):
            return True
    return False


def _ai_verify_caption(caption: str, platform: str, max_chars: int) -> str:
    """Deterministic local caption editor. No external API calls."""
    if not caption:
        return ""

    text = caption.strip()

    # Strip banned lazy openers deterministically.
    banned_openers = ("ah, ", "ah yes", "ah, what a", "ah—", "ah.")
    lines = text.splitlines()
    if lines:
        first_line = lines[0].strip().lower()
        if any(first_line.startswith(b) for b in banned_openers):
            rest = [ln for ln in lines[1:] if ln.strip()]
            if rest:
                text = "\n".join(rest).strip()

    # Strip markdown artifacts.
    text = text.replace("**", "").replace("*", "").replace("__", "").replace("_", "")

    # Sanitize profanity locally.
    text = _sanitize_profanity(text)

    # Remove accidental metadata lines.
    cleaned_lines = []
    skip_patterns = [
        r"^here we go", r"^---", r"^word count:", r"^character limit:",
        r"^i'll write", r"^i will write", r"^here is a caption", r"^sure, here",
        r"^following your instructions",
        # Platform headers the model sometimes emits, e.g. "Bluesky Post:",
        # "LinkedIn Post:", "Instagram caption:" — never part of the copy.
        r"^(instagram|linkedin|bluesky|threads|youtube|facebook|pinterest|twitter|x)\s+"
        r"(post|caption|copy|update)\s*[:\-]?\s*$",
        # Meta-commentary openers: the model narrating its own output instead of
        # producing it. These shipped live (LinkedIn post contained a literal
        # "✓ Stays under character limit" checklist).
        r"^here'?s a compelling",
        r"^here'?s my take on",
        r"^here is a (linkedin|bluesky|threads?|instagram|youtube|post)",
        r"^here'?s (a|the|your) .{0,40}(caption|post|version)",
        r"^(my|a) take on (this|the) .{0,30}(caption|post)",
        r"^this (caption|post|thread)\s*(does|is|has|will|captures|includes)",
        r"^this captures\s*:?\s*$",
        r"^captures\s*:?\s*$",
        r"^thread\s*:\s*",
        # Self-evaluation checklists ("✓ Stays under character limit", etc.)
        r"^[✓✔☑]\s",
        r"^\d+\.\s+(stays|references|includes|ends|maintains|uses|avoids)",
    ]
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            cleaned_lines.append("")
            continue
        if any(__import__("re").search(pat, stripped, __import__("re").IGNORECASE) for pat in skip_patterns):
            continue
        cleaned_lines.append(line)
    text = "\n".join(cleaned_lines).strip()

    # Drop trailing meta-commentary blocks: once the model starts explaining
    # itself ("This caption:", "This captures:", a ✓ checklist) everything
    # after that point is process notes, not copy.
    meta_split = __import__("re").search(
        r"(?im)^(this (caption|post|thread)|this captures|✓|captures\s*:)",
        text,
    )
    if meta_split:
        text = text[: meta_split.start()].strip()

    # Enforce character limit by trimming at a natural boundary.
    if len(text) > max_chars:
        cut = text[: max_chars - 3]
        last_period = cut.rfind(".")
        if last_period > max_chars * 0.6:
            text = cut[: last_period + 1].strip()
        else:
            last_newline = cut.rfind("\n")
            if last_newline > max_chars * 0.6:
                text = cut[:last_newline].strip()
            else:
                text = cut.rstrip()

    return text.strip()


def _strip_trailing_cta(text: str) -> str:
    """Remove a trailing CTA / engagement question so the workflow can append its own."""
    if not text:
        return text
    lines = text.splitlines()
    cta_markers = [
        "want to read more",
        "check out my linkedin",
        "drop a note",
        "what's your take",
        "who else has seen",
        "agree or disagree",
        "follow for more",
        "save this",
        "share this",
        "comment below",
        "let me know below",
        "thoughts?",
        "what do you think?",
    ]
    # Strip from the last non-empty line backwards if it looks like a CTA.
    while lines:
        tail = lines[-1].strip().lower()
        if not tail:
            break
        if any(tail.startswith(m) or tail == m for m in cta_markers):
            lines.pop()
            continue
        if tail.endswith("?") and len(tail) < 120:
            lines.pop()
            continue
        break
    return "\n".join(lines).rstrip()


def generate_caption(caption_prompt: str, platform: str = "instagram", system_prompt: Optional[str] = None, book_context: str = "", book_insights: Optional[Dict] = None) -> str:
    """
    Generates a caption exclusively via AI Horde with an AI-driven verification loop.
    """
    # Platform-specific limits
    limits = {"bluesky": 250, "threads": 450, "instagram": 900,
                      "linkedin": 1800, "pinterest": 450, "youtube": 400, "facebook": 500}
    max_chars = limits.get(platform.lower(), 1800)

    if not system_prompt:
        system_prompt = f"""You are the 'Professional Failure Expert' persona for {BOOK_AUTHOR}, author of {BOOK_TITLE}.
        Your vibe: Witty, self-deprecating, and philosophical. Write like a real human posting — not a copywriter.
        Sound like someone texting a smart friend at 11pm after a long week.

        Anti-AI rules (follow strictly):
        - Vary your sentence structure. Mix short fragments with longer, rambling thoughts.
        - Include at least one intentional imperfection: a half-finished thought, a sudden tangent, or a parenthetical aside.
        - Avoid perfectly balanced paragraphs. Real humans don't write in neat editorial blocks.
        - No hashtag blocks, no marketing polish, no "in this post we'll cover" framing.
        - Never start with "Ah", "Ah yes", "Ah, what a", or any variation.
        - If you catch yourself being too clever or too structured, break the pattern.
        """
    # Add formatting requirements
    full_system_content = system_prompt + f"""
Hard requirements for {platform.upper()}:
- TOTAL CHARACTER LIMIT: {max_chars} characters. YOU MUST NOT EXCEED THIS.
- No Markdown (** or __). No hashtags in body. No labels like 'HOOK:'.
- NEVER start a caption with "Ah", "Ah yes", "Ah, what a", or any variation.
- Write conversationally. Think: text message, not blog post.
- IF YOU EXCEED THE CHARACTER LIMIT, THE POST WILL FAIL.
"""
    if platform.lower() == "youtube":
        full_system_content += """
YouTube-specific rules:
- YouTube is visual-first. The audience watches, they don't read essays.
- Hook in the FIRST line or they scroll past.
- 1-2 sentences max for the body. Bullet points if needed, but keep them punchy.
- End with 1 short CTA: like, comment, or link in description.
- Do NOT write long paragraphs. Use line breaks for scanability.
- Output must feel like a quick voiceover note, not a blog post.
"""
    if platform.lower() == "linkedin":
        full_system_content += f"""
LinkedIn-specific rules:
- The feed shows ~140 chars before "see more". Your FIRST line must be a sharp hook.
- STRICTLY BANNED OPENERS: "Ah", "Ah yes", "Ah, what a", or any lazy variation. Delete and restart if you catch yourself.
- Open with a concrete observation, a counterintuitive claim, or a specific real-world example.
- End with a short, specific question that invites professionals to share their experience. No generic "What do you think?"
- Use 2-3 hashtags max, or skip them entirely. No hashtag soup.
- Voice: Max Wigman's author voice. Grounded, philosophical, slightly literary, warm but not parental — like The Nine Stitches energy: reflective, precise, occasionally wry. Strip any Digital Guardian phrasing, teen/game/family anecdotes, or book-pitching language.
- Body can be longer (up to {max_chars} chars) — but write it like you're sharing a thought, not drafting an article.
- Do NOT mention {BOOK_TITLE}, "out now", "link in bio", or any purchase/plug language.
- Do NOT use markdown. Do NOT write in all caps.
"""
    if platform.lower() == "instagram":
        full_system_content += f"""
Instagram-specific rules:
- Caption is secondary to the visual. Keep it under {max_chars} chars.
- Hook in the first line. One or two body sentences max.
- End with a short question or let the image speak. No long endings.
- 2-3 hashtags only, placed at the very end.
- Write like a quick observation, not a mini-essay.
"""
    if platform.lower() == "threads":
        full_system_content += """
Threads-specific rules:
- Cut to the point. Keep the hook and one body line. Drop the warmth sentence if needed for length.
- End with a short question or open thought.
"""
    if platform.lower() == "facebook":
        full_system_content += f"""
Facebook-specific rules:
- More personal than LinkedIn. Shift the anecdote one notch toward conversational tone.
- Keep the one warmth sentence if it fits. It reads naturally here.
"""
    if platform.lower() == "pinterest":
        full_system_content += """
Pinterest-specific rules:
- Pin title is the hook. Pin description expands it.
- No more than 2-3 sentences in the description. One question close.
"""

    context_prompt = f"Context: {book_context}\n\nPrompt: {caption_prompt}" if book_context else caption_prompt

    # Exclusive AI Horde Loop (3 attempts)
    for attempt in range(3):
        print(f"Attempting AI Horde caption generation (Attempt {attempt+1}/3)...")
        try:
            raw_caption = _generate_text_ai_horde(context_prompt, system_prompt=full_system_content)
            if not raw_caption:
                # Generation unavailable after its own retries — further
                # attempts here would just repeat the same failure.
                break

            # Step 1: Intelligent AI Verification/Repair
            result = _ai_verify_caption(raw_caption, platform, max_chars)

            if result:
                # If Critic returns a summary or the original text, it's approved
                print(f"✓ AI Critic approved {'(Original)' if result == raw_caption else '(Summarized)'} caption.")
                return _process_caption_output(result, target_platform=platform)
            else:
                print(f"⚠ AI Critic rejected output as JUNK. Retrying...")

        except Exception as e:
            print(f"⚠ AI Horde generation attempt failed: {e}")
            if attempt < 2: time.sleep(10)

    raise RuntimeError("Failed to generate a high-quality caption via AI Horde after all retries.")


def _sanitize_profanity(text: str) -> str:
    """Replace explicit profanity with cleaner alternatives.

    Word-boundary aware. A bare substring replace turned "ass" into "jerk"
    inside ordinary words, which shipped "rejerkembling" (reassembling) and
    "mjerkive" (massive) as published copy. Every replacement is anchored to
    word boundaries so only the standalone word is touched.
    """
    import re
    replacements = {
        "fuck-ups": "mistakes",
        "fuck up": "mistake",
        "fucked up": "messed up",
        "fucking": "damn",
        "fuck": "freak",
        "shit": "junk",
        "bullshit": "nonsense",
        "bitch": "pain",
        "bastard": "rogue",
        "ass": "jerk",
        "damn": "darn",
        "hell": "heck",
        "crap": "mess",
        "screw-up": "mistake",
    }
    for bad, clean in replacements.items():
        # \b fails around hyphens, so anchor on "not a word character" instead.
        pattern = r"(?<![A-Za-z])" + re.escape(bad) + r"(?![A-Za-z])"
        text = re.sub(pattern, clean, text, flags=re.IGNORECASE)
    return text



# -------------------------
# Persistence helpers
# -------------------------
def _read_state() -> dict:
    try:
        if os.path.exists("state.json"):
            with open("state.json", "r", encoding="utf-8") as f:
                state = json.load(f)
                if isinstance(state.get("used_ids"), list):
                    old_used = state["used_ids"]
                    state["used_ids"] = {p: list(old_used) for p in ["instagram","linkedin","pinterest","youtube","threads","bluesky"]}
                if isinstance(state.get("used_ids"), dict):
                    for p in ["youtube", "threads", "bluesky"]:
                        state["used_ids"].setdefault(p, [])
                state.setdefault("content_queue", [])
                return state
    except Exception as e:
        print(f"Error reading state.json: {e}")
    return {
        "used_ids": {"instagram": [], "linkedin": [], "pinterest": [], "youtube": [], "threads": [], "bluesky": []},
        "last_cta": "", "cta_history": [], "last_hashtag_cluster": "", "last_hashtags": [], "last_pillar": "", "pillar_history": [],
    }

def _write_state(_state: dict) -> None:
    try:
        with open("state.json", "w", encoding="utf-8") as f:
            json.dump(_state, f, indent=4)
    except Exception as e:
        print(f"Error writing state.json: {e}")

# --- Pending-bundle helpers for mid-run failure recovery ---
def _save_pending(state, pending_data):
    state["pending_bundle"] = pending_data
    _write_state(state)

def _load_and_clear_pending(state):
    pending = state.pop("pending_bundle", None)
    if pending:
        _write_state(state)
    return pending

def _try_resume_pending(state, platforms):
    pending = _load_and_clear_pending(state)
    if not pending:
        return False
    emoji = "🔄"
    print("\nResuming pending bundle: post_id=%s" % pending.get("post_id"))
    media_paths = ["image", "reel", "story"]
    media_ok = all(pending.get(p) and os.path.exists(pending[p]) for p in media_paths)
    post = pending.get("post")
    master_reflection = pending.get("master_reflection")
    if not media_ok or not master_reflection or not post:
        print("  ❌ Cannot resume: incomplete pending bundle")
        return False
    print("  ✓ Pending bundle OK, continuing from last saved progress.")
    return True


# -------------------------
# Caption/CTA/hashtag helpers
# -------------------------
def _looks_like_agent_reasoning(text: str) -> bool:
    """True when the agent's working notes leaked into the caption field.

    The agent writes its reasoning before the copy: markdown checkbox lists,
    first-person planning ("Okay, so the user wants me to..."), and
    self-annotation ("Answered within the character limit", "### Output:").
    Each new bundle seems to invent a fresh phrasing, so rather than
    blacklist them one at a time we measure how much of the text is
    reasoning. Anything past the thresholds is rejected outright and the
    caller regenerates with the deterministic editor.
    """
    import re
    if not text or not text.strip():
        return False

    stripped = text.strip()
    stripped = (
        stripped.replace('’', "'")
        .replace('“', '"')
        .replace('”', '"')
    )
    lines = [l for l in stripped.splitlines() if l.strip()]
    if not lines:
        return False

    # 1. Checkbox walls: "- [ ] ..." / "[ ] ..." / "- [x] ..." task lists.
    checkbox_lines = [l for l in lines if re.match(r"^\s*[-*]?\s*\[[ xX]\]", l)]
    checkbox_ratio = len(checkbox_lines) / len(lines)

    # 2. First-person reasoning about the task itself.
    reasoning_markers = [
        r"okay,?\s+so\s+the\s+user",
        r"the\s+user\s+wants\s+me\s+to",
        r"let\s+me\s+(start|begin|create|draft|write)",
        r"i'?ll\s+(create|draft|write|now)",
        r"answered\s+within\s+the\s+character\s+limit",
        r"^###\s*output\s*:?\s*$",
        r"^###\s*caption\s*:?\s*$",
        # Dec 12-14 prompt/format/process leaks. Curly quotes are normalized
        # above, so these catch the same text in ASCII and curly form.
        r"feel\s+free\s+to\s+provide\s+feedback",
        r"let\s+me\s+craft\b",
        r"^\s*deliverables\s*:",
        r"^\s*\((?:bold claim|specific story|curiosity gap)\s*\)",
        r"here\s+is\s+a\s+linkedin\s+post\s+caption",
        r"first\s+i\s+will\s+start\b",
        r"checklist\s+compliance",
        # The agent introduces its output with "Here's a LinkedIn caption for
        # you:", "Here's my take on this Instagram caption:", "Here's an
        # optimized caption for X:". All name a caption/post/draft and end the
        # line with a colon. "Here's the paradox — when speed becomes the only
        # metric..." is ordinary prose and must not match, so require either an
        # output noun or a trailing colon.
        r"^\s*here'?s\s+(?:a|an|the|my|your|our)\s+\w*\s*(?:caption|post|draft|version|take|option|response|reply|copy|text)\b",
        r"^\s*here'?s\s+(?:a|an|the|my|your|our)\b[^\n]{0,60}:",
        r"this\s+caption\s*:",
        r"i\s+need\s+to\s+(create|write|draft|make)",
        r"the\s+task\s+is\s+to",
        r"based\s+on\s+the\s+(topic|theme|pillar)",
        # Self-review blocks the agent appends after the copy. These are the
        # tell that a caption is really a work-in-progress note: the agent
        # explains its own choices and offers to revise.
        r"would\s+you\s+like\s+me\s+to",
        r"notes?\s*(&|and)\s*justification",
        r"character\s+count\s*:",
        r"kept\s+it\s+under\s+\d+\s+character",
        r"under\s+\d+\s+characters?\b",
        r"adjust\s+if\s+needed",
        r"self[-\s]?correction\s+note",
        r"self[-\s]?correction\b",
        r"note\s+to\s+(the\s+)?generator",
        r"this\s+will\s+be\s+a\s+thread",
        r"following\s+all\s+requirements",
        r"here\s+are\s+several\s+options",
        r"^option\s+\d+\s*:",
        r"i\s+must\s+structure",
        r"the\s+request\s+asks\s+for",
        # Draft-menu output: the agent returns several variants plus headers
        # instead of one finished caption.
        r"post\s+drafts?\b",
        r"\d+\s+variants?\s+(provided|below|included)",
        r"^hook\s+\d+\s*\(",
        r"^variant\s+\d+\s*[:.]",
        r"^draft\s+\d+\s*[:.]",
        r"on\s+my\s+part\s*\)",
        # Unfilled template placeholders: "[Specific Milestone/Title]",
        # "[Your Name]", "[Insert X]". These publish literally if not caught.
        r"\[(?:your|specific|insert|name|company|topic|product|milestone|title|placeholder)[^\]]{0,40}\]",
        r"\{\{[^}]{1,40}\}\}",
        # Image descriptions the agent wrote for itself: "(Image: A slightly
        # blurred photo of ...)". Never part of the copy.
        r"\(\s*image\s*:",
        r"\(\s*(?:photo|picture|visual|graphic)\s*:",
        # Draft menus and thread scaffolding. The earlier variant pattern
        # required ':' or '.' straight after the number, so
        # "Variant 1 (Provocative Hook):" slipped through.
        r"here\s+are\s+(?:three|two|four|five|\d+)\s+caption",
        r"^\s*variant\s+\d+\s*[\(:.]",
        r"^\s*thread\s+start\s*:",
        r"^\s*part\s+\d+\s*:",
        r"^\s*(?:hook|draft|option|version)\s+\d+\s*[\(:.]",
        # Placeholder self-commentary and agent self-description:
        # "(This is where the prompt would be generated.)", "My Analysis:",
        # "Assembling this Marketing Content Creator Agent's profile reveals...".
        r"\(\s*this\s+is\s+where\b",
        r"^\s*my\s+analysis\s*:",
        r"assembling\s+this\s+\w+\s+agent",
        r"agent'?s\s+profile\s+reveals",
        r"catalog\s+of\s+capabilit",
        r"^\s*\(?\s*this\s+is\s+where\s+the\s+prompt",
        # Instruction-recital and formatting directives. The agent restates
        # the brief instead of writing the caption:
        # "A well-crafted LinkedIn post should have: 1. A clear hook...",
        # "[Visual Aesthetic: Minimalist Grid]",
        # "For best results, this response will need @mentioning...",
        # "Feel free to adjust based on tone and style preferences".
        r"^\s*\[?\s*(?:visual|image|design|formatting)\s+(?:aesthetic|style|direction|note)\s*:",
        r"a\s+well[-\s]crafted\s+\w+\s+post\s+should\s+have",
        r"^\s*for\s+best\s+results\b",
        r"this\s+response\s+will\s+need\b",
        r"feel\s+free\s+to\s+adjust\b",
        r"based\s+on\s+(?:tone|style|your)\s+preference",
        r"please\s+provide\s+those\s+details\b",
        r"^\s*\(?\s*note\s*:\s*this\s+is\s+what\s+we",
        r"^\s*here\s+is\s+(?:a|the|your)\s+\w*\s*(?:draft|version|post|caption)",
        r"^\s*\d+\.\s+a\s+clear\s+hook\b",
    ]
    reasoning_hits = sum(
        1 for p in reasoning_markers if re.search(p, stripped, re.IGNORECASE | re.MULTILINE)
    )

    # 3. Markdown scaffolding that never belongs in a published caption.
    markdown_scaffolding = len(re.findall(r"^\s*#{1,6}\s+", stripped, re.MULTILINE))
    markdown_scaffolding += len(re.findall(r"^\s*[-*]\s+\[[ xX]\]", stripped, re.MULTILINE))
    markdown_scaffolding += len(re.findall(r"^```", stripped, re.MULTILINE))
    # Reject when any signal is unambiguous.
    if checkbox_ratio >= 0.25:
        return True
    if reasoning_hits >= 2:
        return True
    if markdown_scaffolding >= 2:
        return True
    # A single reasoning marker is enough regardless of length. The earlier
    # "< 500 chars" guard let bundle 314 through: every caption carried exactly
    # one self-review marker ("Would you like me to adjust the tone?",
    # "Character count: 398", "Notes & Justification") and, being long, was
    # accepted. Length is not evidence of a real caption — a 1500-char
    # LinkedIn draft with "Notes & Justification" appended is still notes.
    if reasoning_hits >= 1:
        return True
    return False


def sanitize_agent_caption(text: str, platform: str) -> str:
    """Clean a caption that arrived pre-made in an agent bundle.

    The agent-bundle path stores captions generated upstream and previously
    published them verbatim, so none of the cleaning that applies to the
    AI-Horde/Cloudflare path ran. That shipped model process-notes as visible
    copy: "Here's my take on this Instagram caption:", markdown '---' rules,
    "[250 characters]" self-annotations, trailing "This caption:" checklists,
    and 35-tag hashtag walls.

    Applies the same cleaning as _ai_verify_caption plus hard length
    enforcement, so a bundle's captions are safe regardless of origin.
    """
    import re
    if not text:
        return text

    limit = _PLATFORM_CHAR_LIMITS.get(platform.lower(), 3000)

    # Reject reasoning-heavy output instead of trying to clean it.
    #
    # The agent emits its working notes before the actual caption: markdown
    # checkbox lists ("- [ ] ..."), first-person reasoning ("Okay, so the
    # user wants me to..."), and self-annotation ("Answered within the
    # character limit", "### Output:"). Blacklisting each pattern is
    # whack-a-mole — the agent keeps inventing new ones — so instead measure
    # how much of the text is reasoning and refuse to clean it. The caller
    # falls back to the deterministic Brand Guardian editor.
    if _looks_like_agent_reasoning(text):
        print(f"  ⚠ [{platform}] caption is agent reasoning, not copy — rejecting")
        sys.stdout.flush()
        return ""

    # Reuse the deterministic editor, which already strips meta-commentary,
    # markdown artifacts, platform headers and self-evaluation blocks.
    cleaned = _ai_verify_caption(text, platform, limit)

    # _ai_verify_caption can return "" when everything was meta-commentary.
    if not cleaned:
        cleaned = text.strip()

    # Drop a hashtag wall: keep at most the first 5 tags, drop the rest.
    def _trim_tags(s: str) -> str:
        tags = re.findall(r"#\w+", s)
        if len(tags) <= 5:
            return s
        keep = set(tags[:5])
        out_lines = []
        for line in s.splitlines():
            if len(re.findall(r"#\w+", line)) > 5 and line.strip().startswith("#"):
                continue  # whole line is a tag wall
            out_lines.append(line)
        s2 = "\n".join(out_lines).strip()
        # Any remaining surplus tags get removed from the tail.
        remaining = re.findall(r"#\w+", s2)
        for t in remaining[5:]:
            s2 = s2.replace(t, "").strip()
        return re.sub(r"\n{3,}", "\n\n", s2).strip()

    cleaned = _trim_tags(cleaned)

    # Strip stray bracketed self-annotations like "[250 characters]".
    cleaned = re.sub(r"\[\s*\d+\s*characters?\s*\]", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()

    # Hard length enforcement, preserving a trailing CTA/hashtag block.
    if len(cleaned) > limit:
        sep = "\n\n" if "\n\n" in cleaned else "\n"
        parts = cleaned.split(sep)
        tail = parts.pop() if len(parts) > 1 else ""
        body = sep.join(parts).strip()
        budget = max(60, limit - (len(tail) + (len(sep) if tail else 0)))
        if len(body) > budget:
            cut = body[:budget]
            for punct in (". ", "? ", "! ", "\n"):
                idx = cut.rfind(punct)
                if idx > budget * 0.5:
                    cut = cut[: idx + 1]
                    break
            else:
                cut = cut.rsplit(" ", 1)[0]
            body = cut.strip()
        cleaned = (sep.join([body, tail]) if tail else body).strip()
        if len(cleaned) > limit:
            cleaned = cleaned[: limit - 3].rsplit(" ", 1)[0].strip() + "..."

    return cleaned.strip()


def clean_caption_formatting(text: str) -> str:
    """
    Aggressively strips numbering, labels, and Markdown artifacts from LLM output.
    """
    import re
    text = text.replace("**", "").replace("*", "").replace("__", "").replace("_", "")
    # Strip markdown header markers ("# Title"). The master_reflection is
    # markdown prose, but a published caption must not carry literal "# "
    # headers — LinkedIn/IG render them as plain text and the content judge
    # rejects markdown headers. Hashtags (#Tag, no space after #) are preserved.
    text = re.sub(r"(?m)^#{1,6}[ \t]+", "", text)
    # Platform-tag artifacts some models append as if they were brand hashtags.
    # They are not part of any brand cluster and read as raw model scaffolding.
    text = re.sub(r"(?im)^[ \t]*#(?:LinkedIn|Instagram|Facebook|Threads|Bluesky|YouTube)\b[ \t]*$", "", text)
    structural_labels = (
        r"(HOOK|INSIGHT|TAKEAWAY|BODY|CAPTION|POST|BRIDGE|OUTRO|STEP\s*\d+|"
        r"CTA/CLOSING|CTA|CLOSING|PUNCHY|RELATABLE|HOOK LINE|EYE-CATCHING|"
        r"EMOTIONAL|CURIOSITY PULL|PUNCHY LINE|CAPTIVATING|TITLE|THEME|METAPHOR|"
        r"PUNCHY BODY LINE|FINAL CTA|VISUAL|DESCRIPTION|PROMPT)"
    )
    lines = text.splitlines()
    cleaned_lines = []
    for line in lines:
        l = line.strip()
        if not l:
            cleaned_lines.append("")
            continue
        if re.fullmatch(rf"(?i){structural_labels}[:\\s\\-]*", l):
            continue
        while True:
            old_l = l
            l = re.sub(r"^\(?\d+[\.\)\:]\s*", "", l)
            l = re.sub(rf"(?i)^{structural_labels}[:\\s\\-]*", "", l)
            l = re.sub(r"^[\-\•\*\+]\s*", "", l)
            if l == old_l:
                break
        if l:
            cleaned_lines.append(l)
    final_text = "\n".join(cleaned_lines).strip()
    final_text = re.sub(rf"(?i)\b{structural_labels}:\s*", "", final_text)
    final_text = re.sub(rf"(?i)\.({structural_labels})", ". ", final_text)
    final_lines = []
    for line in final_text.splitlines():
        l = line.strip()
        if not l:
            final_lines.append("")
            continue
        if re.match(rf"(?i)^{structural_labels}[:\\s\\-]*", l):
            l = re.sub(rf"(?i)^{structural_labels}[:\\s\\-]*", "", l).strip()
            if not l:
                continue
        final_lines.append(l)
    return "\n".join(final_lines).strip()


# Caption/CTA/hashtag helpers
# Hard per-platform character limits. Enforced on the *assembled* caption
# (body + CTA + hashtags) — see the trim step in the per-platform loop.
_PLATFORM_CHAR_LIMITS = {
    "instagram": 2200,
    "linkedin": 2000,
    "threads": 420,
    "bluesky": 300,
    "youtube": 5000,
    "pinterest": 500,
    "facebook": 63206,
}

CTA_BY_CATEGORY = {
    "engagement": ["What do you think?", "Have you experienced this?", "Does this resonate?"],
    "save": ["Save this for later.", "Bookmark this insight."],
    "share": ["Share this with someone who needs to hear it.", "Re-post this if it got you thinking."],
    "book": [f"Grab your copy of {BOOK_TITLE} and see why readers say it changed how they see themselves.", "The next chapter is waiting. {BOOK_TITLE} is available now. {BOOK_URL}"],
}
CTA_CATEGORY_WEIGHTS = {"engagement": 0.5, "save": 0.2, "share": 0.2, "book": 0.1}
CTA_HISTORY_WINDOW = 8
LINKEDIN_COMMENT_PROMPTS = [
    "Drop a note in the comments if this sounds familiar.",
    "What’s your take on this?",
    "Who else has seen this pattern?",
    "Agree or disagree? Let’s discuss.",
]

def choose_next_cta(state: dict, preferred_category=None):
    all_items = []
    for category, ctas in CTA_BY_CATEGORY.items():
        for cta in ctas:
            all_items.append({"category": category, "text": cta})
    if not all_items:
        return ""
    last_cta = str(state.get("last_cta", "") or "").strip()
    raw_hist = state.get("cta_history", [])
    if not isinstance(raw_hist, list):
        raw_hist = []
    history = [str(x) for x in raw_hist if isinstance(x, str)]
    if len(history) > CTA_HISTORY_WINDOW:
        history = history[-CTA_HISTORY_WINDOW:]
        state["cta_history"] = history
    cta_to_cat = {item["text"]: item["category"] for item in all_items}
    cat_counts = {k: 0 for k in CTA_BY_CATEGORY.keys()}
    for cta in history:
        cat = cta_to_cat.get(cta)
        if cat in cat_counts:
            cat_counts[cat] += 1
    window = max(1, min(CTA_HISTORY_WINDOW, len(history)))
    categories = [c for c in CTA_CATEGORY_WEIGHTS.keys() if CTA_BY_CATEGORY.get(c)]
    if not categories:
        categories = list(CTA_BY_CATEGORY.keys())
    if not categories:
        return random.choice([item["text"] for item in all_items if item["text"] != last_cta] or [all_items[0]["text"]])
    cat_weights = []
    for cat in categories:
        base = CTA_CATEGORY_WEIGHTS.get(cat, 0.25)
        expected = base * window if history else base
        actual = cat_counts.get(cat, 0)
        delta = expected - actual
        factor = max(0.60, min(1.40, 1.0 + (delta / max(1.0, window))))
        cat_weights.append(max(0.001, base * factor))
    total = sum(cat_weights) or 1.0
    cat_weights = [w / total for w in cat_weights]
    if preferred_category and preferred_category in CTA_BY_CATEGORY and CTA_BY_CATEGORY.get(preferred_category):
        chosen_category = preferred_category
        options = list(CTA_BY_CATEGORY.get(chosen_category, []))
        filtered = [c for c in options if c != last_cta]
        chosen_cta = random.choice(filtered) if filtered else random.choice(options)
    else:
        chosen_category = random.choices(categories, weights=cat_weights, k=1)[0]
        options = list(CTA_BY_CATEGORY.get(chosen_category, []))
        filtered = [c for c in options if c != last_cta]
        if filtered:
            chosen_cta = random.choice(filtered)
        else:
            global_options = [item["text"] for item in all_items if item["text"] != last_cta]
            chosen_cta = random.choice(global_options if global_options else [options[0]])
    state["last_cta"] = chosen_cta
    history.append(chosen_cta)
    state["cta_history"] = history[-CTA_HISTORY_WINDOW:]
    return chosen_cta


def render_cta(text: str) -> str:
    url = os.environ.get("BOOK_URL", BOOK_URL)
    url_suffix = f" → {url}" if url else ""
    return (
        text.replace("{BOOK_TITLE}", BOOK_TITLE)
        .replace("{BOOK_AUTHOR}", BOOK_AUTHOR)
        .replace("{BOOK_URL}", url_suffix)
    )


def choose_hashtags(state: dict, pillar: str = "", platform: str = "instagram"):
    if platform.lower() == "bluesky":
        return []
    pillar_key = pillar if pillar in HASHTAG_CLUSTERS else "micro_philosophy"
    cluster = list(HASHTAG_CLUSTERS.get(pillar_key, HASHTAG_CLUSTERS["micro_philosophy"]))
    canonical_book = "#TheNineStitches"
    if canonical_book not in cluster:
        cluster.insert(0, canonical_book)
    if platform.lower() == "linkedin":
        k = random.randint(3, 5)
    elif platform.lower() in ["instagram", "threads", "pinterest", "youtube"]:
        k = 4
    else:
        k = random.randint(8, 12)
    pool = [t for t in cluster if t != canonical_book]
    k = max(1, min(k, 1 + len(pool)))
    sampled = random.sample(pool, k=max(0, k - 1))
    chosen = [canonical_book] + sampled
    state["last_hashtags"] = chosen
    return chosen


def _process_caption_output(caption: str, target_platform: str = "instagram") -> str:
    """Final surgical cleanup of markdown, hashtags, and leading/trailing junk symbols."""
    # 1. Initial strip of common AI artifacts and brackets
    text = caption.strip().strip('{}[]"\'' ' ')

    # 1a. Deterministic filter: strip banned lazy openers regardless of model output.
    banned_openers = ("ah, ", "ah yes", "ah, what a", "ah—", "ah.")
    first_line = text.splitlines()[0].strip().lower() if text.splitlines() else ""
    if any(first_line.startswith(b) for b in banned_openers):
        rest = [ln for ln in text.splitlines()[1:] if ln.strip()]
        if rest:
            text = "\n".join(rest).strip()
        else:
            if target_platform.lower() == "linkedin":
                text = "Here's the uncomfortable truth about stability: it dissolves faster than we admit.\n\n" + text
            else:
                text = "Stability is a story we tell ourselves.\n\n" + text

    # 2. Remove markdown artifacts
    final = text.replace("**", "").replace("*", "").replace("__", "").replace("_", "")
    
    # 2b. Sanitize profanity
    final = _sanitize_profanity(final)
    
    # 3. Filter lines for hashtags and meta-chatter
    lines = final.split('\n')
    cleaned_lines = []
    
    # Patterns for lines to skip (intro/outro meta-talk)
    skip_patterns = [
        r'^here we go', r'^---', r'^word count:', r'^character limit:',
        r"^i'll write", r"^i will write", r"^here is a caption", r"^sure, here",
        r"^following your instructions"
    ]
    
    for line in lines:
        stripped = line.strip()
        if not stripped:
            cleaned_lines.append("")
            continue
            
        # Skip accidental hashtags
        if stripped.startswith('#') and ' ' not in stripped:
            continue
            
        # Skip intro/outro meta-lines
        if any(re.search(pat, stripped, re.IGNORECASE) for pat in skip_patterns):
            continue
            
        cleaned_lines.append(line)
    
    # Final rejoin and strip any remaining boundary junk
    return "\n".join(cleaned_lines).strip().strip('{}[]"\' ')



def _strip_json_fences(content: str) -> str:
    """Remove markdown ``` fences."""
    text = content.strip()
    if not text.startswith("```"):
        return text
    i = 3
    while i < len(text) and text[i] in " \t":
        i += 1
    # Content starts immediately (``` [ or ``` {)
    if i < len(text) and text[i] not in "[{":
        nl = text.find("\n", i)
        if nl != -1:
            i = nl + 1
        else:
            scan_start = i
            while i < len(text) and text[i] not in "[{":
                i += 1
            # No bracket on same line: keep text after opening fence for errors / logs (do not return "")
            if i >= len(text):
                i = scan_start
    text = text[i:]
    text = text.strip()
    if text.endswith("```"):
        text = text[:-3].strip()
    return text


def _extract_json_array(content: str) -> str:
    start = content.find("[")
    end = content.rfind("]")
    if start != -1 and end != -1 and end > start:
        return content[start : end + 1]
    return content


def _parse_posts_json_array(raw: str) -> List[Dict[str, Any]]:
    """Parse JSON array from LLM output; use json-repair when stdlib fails."""
    text = _strip_json_fences(raw)
    text = _extract_json_array(text)

    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        if json_repair is None:
            raise RuntimeError(f"Invalid JSON and json-repair not installed: {e}") from e
        try:
            data = json_repair.loads(text)
        except Exception as e2:
            raise RuntimeError(f"Invalid JSON: {e}; json-repair failed: {e2}") from e2

    if not isinstance(data, list):
        raise RuntimeError("Expected a JSON array of post objects")
    return data


def _repair_posts_json_via_llm(broken_text: str) -> List[Dict[str, Any]]:
    """Attempt to parse broken JSON locally; no external LLM repair."""
    try:
        return _parse_posts_json_array(broken_text)
    except Exception:
        return []


# Fallback content angles. The legacy posts.json has 520 rows but only 10 unique
# caption/image prompts (each repeated 52x), so the deterministic path kept
# shipping the same "feedback loop / tree roots" post. These pools give every
# post id a distinct pillar-appropriate angle and visual, without touching
# ids or used_ids bookkeeping.
_FALLBACK_ANGLES = {
    "micro_philosophy": [
        "the smallest decision you kept when nobody was watching",
        "the ordinary object you reach for without thinking",
        "what a single unremarkable minute actually costs",
        "why the quiet choice outlasts the loud one",
        "the detail you only notice on the second look",
    ],
    "nature_metaphor": [
        "what frost does before it breaks a branch",
        "how roots choose a path around stone",
        "the tide's refusal to hurry",
        "what a bare tree keeps through winter",
        "how weather leaves a record on everything",
    ],
    "systems_psychology": [
        "the loop hiding inside a daily irritation",
        "the incentive nobody says out loud",
        "what a metric quietly rewards",
        "the feedback no one bothers to log",
        "how a rule slowly becomes a reflex",
    ],
    "author_voice": [
        "the page abandoned at midnight",
        "one sentence that survived three drafts",
        "what writing badly teaches that writing well never does",
        "the quiet just after a chapter is finished",
        "why the rough draft is the honest one",
    ],
    "quote": [
        "a line you keep returning to",
        "the sentence that outlived the moment",
        "what a few words can hold",
        "why some sayings stick and others don't",
        "the quote you argue with",
    ],
}
_FALLBACK_VISUALS = [
    "macro photograph of rain on a dark window, blurred city lights, cool slate palette, cinematic",
    "single stone balanced on another in morning fog, muted greens and greys, minimal, cinematic",
    "empty wooden chair in a quiet room, low afternoon light, warm shadows, minimal, cinematic",
    "close-up of handwriting on torn paper, ink bleeding slightly, warm desk light, cinematic",
    "long-exposure river over smooth rocks at blue hour, soft motion blur, deep indigo, cinematic",
    "crack in old plaster filled with gold, dark background, macro detail, warm accent, cinematic",
    "a single lit window in a dark building at dusk, quiet atmosphere, deep shadows, cinematic",
    "dry leaves caught in a fence, early frost, desaturated ochre and slate, macro, cinematic",
]


def _refresh_fallback_post(post: dict, post_id) -> dict:
    """Give a legacy posts.json row a distinct, pillar-aware prompt.

    posts.json carries 10 unique templates repeated 52 times with the same
    generic 'productive failure' caption prompt. Deriving the prompt from the
    pillar + id at selection time makes each generated bundle different while
    leaving ids and used_ids bookkeeping untouched.
    """
    item = dict(post)
    pillar = str(item.get("pillar") or "micro_philosophy").strip()
    angles = _FALLBACK_ANGLES.get(pillar, _FALLBACK_ANGLES["micro_philosophy"])
    try:
        idx = int(post_id) - 1
    except (TypeError, ValueError):
        idx = 0
    angle = angles[idx % len(angles)]
    visual = _FALLBACK_VISUALS[(idx // len(angles)) % len(_FALLBACK_VISUALS)]
    title = str(item.get("title") or "").strip()
    # posts.json's legacy titles carry the exact stale framing the user sees
    # ("Feedback Loops", "circuit diagram merged with tree roots"). Drop them.
    stale = ("feedback loop", "productive failure", "tree roots", "circuit diagram")
    if not title or any(s in title.lower() for s in stale):
        title = pillar.replace("_", " ").title()
    else:
        title = title.rsplit(" #", 1)[0]
    item["caption_prompt"] = (
        f"Write about {title.lower()} through {angle}. "
        "Say something specific and stop before you explain it. "
        "End with one concrete question. #TheNineStitches"
    )
    item["image_prompt"] = visual
    return item


def _generate_new_posts() -> List[Dict[str, Any]]:
    """Generate new post ideas deterministically from local templates."""
    pillars = ["micro_philosophy", "nature_metaphor", "systems_psychology", "author_voice", "quote"]
    templates = [
        ("micro_philosophy", "The Art of Starting Over", "abstract water droplets on stone, morning light"),
        ("nature_metaphor", "Ripples and Resonance", "calm lake surface at dawn, soft reflections"),
        ("author_voice", "Notes from a Professional Failure Expert", "open notebook, handwritten, warm desk lamp"),
        ("quote", "Wabi-Sabi in the Age of Algorithms", "weathered ceramic, gold repair lines, textured paper"),
        ("micro_philosophy", "The Courage to Pause", "still forest path with a single beam of sunlight, mist"),
        ("nature_metaphor", "Roots Before Branches", "ancient tree with deep exposed roots, golden hour"),
        ("systems_psychology", "The Space Between Stimulus and Response", "abstract neural pathway, soft gradient, calm"),
        ("author_voice", "Lessons from the Quiet", "empty chair by a window, rain on glass, warm tones"),
        ("quote", "Imperfection as Invitation", "cracked pottery repaired with gold, dark background"),
        ("micro_philosophy", "The Weight of Small Things", "single feather on dark slate, macro photography"),
        ("nature_metaphor", "Tides and Timing", "ocean waves at dusk, long exposure, soft blur"),
        ("systems_psychology", "Compounding Patience", "stacked stones in zen garden, morning fog"),
        ("author_voice", "What Remains When You Stop Performing", "empty stage with a single spotlight, dust motes"),
        ("quote", "Enough Is a Full Sentence", "minimalist white space, single ink stroke on paper"),
        ("micro_philosophy", "The Geometry of Letting Go", "origami crane unfolding, warm backlight"),
        ("nature_metaphor", "Silence as Signal", "snow-covered pine forest, blue hour, stillness"),
    ]
    posts = []
    for i in range(20):
        pillar, title, image_prompt = templates[i % len(templates)]
        posts.append({
            "pillar": pillar,
            "title": f"{title} #{i + 1}",
            "image_prompt": image_prompt,
            "caption_prompt": (
                f"Write about {title.lower()} through "
                f"{_FALLBACK_ANGLES[pillar][i % len(_FALLBACK_ANGLES[pillar])]}. "
                "Say something specific and stop before you explain it. "
                "End with one concrete question. #TheNineStitches"
            ),
        })
    return posts


# type: ignore[reportReturnType] — _is_image_censored can return "unknown" on OCR failures
def _is_image_censored(image_path: str) -> Union[bool, str]:
    """Checks if an image contains explicit censorship messages using OCR.space API.
    Returns True if censored, False if safe, or "unknown" if the check could not be completed.
    """
    if not OCR_SPACE_API_KEY:
        print("Warning: OCR_SPACE_API_KEY is not set. Skipping censorship check.")
        return False

    try:
        with open(image_path, "rb") as f:
            image_data = f.read()
        
        if len(image_data) < 5000:
            print(f"Image {image_path} is too small, likely an error.")
            return True

        headers = {"apikey": OCR_SPACE_API_KEY}
        payload = {"OCREngine": 2, "scale": True}
        files = {"file": ("image.jpg", image_data, "image/jpeg")}

        response = requests.post("https://api.ocr.space/parse/image",
                                 headers=headers,
                                 data=payload,
                                 files=files,
                                 timeout=60)
        response.raise_for_status()
        result = response.json()

        parsed_text = ""
        if result.get("ParsedResults"):
            for pr in result["ParsedResults"]:
                if pr.get("ParsedText"):
                    parsed_text += pr["ParsedText"] + " "
        
        parsed_text = parsed_text.lower()
        if any(kw in parsed_text for kw in ["nsfw content detected", "blocked by client", "nsfw", "sexually explicit", "censored"]):
            print(f"Censorship text detected in {image_path}")
            return True

    except requests.exceptions.Timeout:
        # Network timeout: cannot verify safety. Mark as UNKNOWN and allow
        # the caller to decide — do NOT auto-reject the image on OCR timeout.
        print(f"OCR check timed out for {image_path}. Marking as unknown (will retry once).")
        return "unknown"
    except requests.exceptions.HTTPError as e:
        status = e.response.status_code if e.response else 0
        # 5xx server errors: unknown, not necessarily unsafe — allow retry.
        if 500 <= status < 600:
            print(f"OCR server error ({status}) for {image_path}. Marking as unknown (will retry once).")
            return "unknown"
        # 4xx client errors: assume safe and skip — the image is fine, OCR side is the problem.
        print(f"OCR client error ({status}) for {image_path}. Assuming safe, skipping check.")
        return False
    except Exception as e:
        # Unexpected errors: unknown, not necessarily unsafe.
        print(f"OCR check unexpected error: {e}. Marking as unknown (will retry once).")
        return "unknown"
    
    return False


# Max estimated horde queue wait (seconds) before abandoning AI Horde for the
# fallback. queue_position is kudos-relative, so a long wait == low priority.
# Cancelling a still-queued job refunds its upfront kudos, so bailing early
# costs ~nothing instead of burning kudos on doomed retries. Tune via env.
HORDE_MAX_WAIT_S = int(os.environ.get("HORDE_MAX_WAIT_S", "150"))


class HordeQueueTooLong(RuntimeError):
    """Non-retryable: horde queue wait exceeds HORDE_MAX_WAIT_S (low priority)."""


def _cancel_horde_request(status_url: str, api_key: str) -> None:
    """Best-effort cancel of a pending horde job (refunds upfront kudos while queued)."""
    try:
        requests.delete(status_url, headers={"apikey": api_key}, timeout=30)
    except Exception as e:
        print(f"  ⚠ Could not cancel horde request: {e}")


def _generate_image_ai_horde(prompt: str) -> str:
    """Generates a high-quality cinematic image using the AI Horde API with SDXL models."""
    # Pre-check: is the horde reachable?
    if not _check_horde_health():
        raise RuntimeError("AI Horde health check failed — skipping image generation.")
    _log_horde_kudos("image generation")

    url = "https://stablehorde.net/api/v2/generate/async"
    api_key = os.environ.get("AI_HORDE_API_KEY", "0000000000")
    
    clean_prompt = sanitize_image_prompt(prompt)
    
    eye_candy_mod = (
        "shot on 35mm lens, f/1.8, cinematic lighting, ultra-detailed textures, "
        "natural bokeh, professional color grading, Kodak Portra 400 aesthetic, "
        "sharp focus, 8k resolution, incredible depth of field"
    )
    final_prompt = f"{clean_prompt}, {eye_candy_mod}"
    print(f"AI Horde (SDXL) prompt: {final_prompt[:120]}...")

    payload = {
        "prompt": final_prompt,
        "params": {
            "sampler_name": "k_dpmpp_2m",
            "cfg_scale": 7.0,
            "width": 1024,
            "height": 1280, 
            "steps": 20,
        },
        "models": [
            "Juggernaut XL", "RealVisXL_V4.0", "AlbedoBase XL",
            "DreamShaper XL"
        ],
        "nsfw": False,
        "censor_nsfw": True
    }
    
    headers = {"apikey": api_key, "Content-Type": "application/json"}
    
    response = requests.post(url, headers=headers, json=payload, timeout=90)
    if response.status_code == 403:
        print(f"  AI Horde 403 response body: {response.text[:500]}")
        print(f"  API key last 4: {api_key[-4:] if api_key else 'NONE'}")
        print(f"  Models requested: {payload.get('models', [])}")
    response.raise_for_status()
    request_id = response.json().get("id")

    if not request_id:
        raise RuntimeError("AI Horde did not return a request ID")

    check_url = f"https://stablehorde.net/api/v2/generate/check/{request_id}"
    status_url = f"https://stablehorde.net/api/v2/generate/status/{request_id}"

    # Adaptive polling: start fast (10s) and back off toward 60s. Most jobs
    # finish in 20-40s, so a fixed 60s first wait wasted up to a minute per
    # image. Slow jobs still get the same ~14 min ceiling.
    _poll_waits = [10, 15, 20, 30, 45] + [60] * 9
    for i, wait in enumerate(_poll_waits):
        time.sleep(wait)
        status_response = requests.get(check_url, timeout=30)
        status_data = status_response.json()

        if status_data.get("done"):
            status_response = requests.get(status_url, timeout=30)
            full_status = status_response.json()
            generations = full_status.get("generations", [])

            if generations and generations[0].get("state") == "ok":
                img_data = generations[0].get("img")
                if not isinstance(img_data, str) or not img_data.strip():
                    raise RuntimeError("AI Horde returned ok state but missing image payload")
                final_path = get_output_path(ext="png")

                if img_data.startswith("http"):
                    img_res = requests.get(img_data, timeout=120)
                    with open(final_path, "wb") as f:
                        f.write(img_res.content)
                else:
                    if "," in img_data: img_data = img_data.split(",")[1]
                    img_bytes = base64.b64decode(img_data)
                    with open(final_path, "wb") as f:
                        f.write(img_bytes)

                return final_path

        q_pos = status_data.get('queue_position', 'unknown')
        wait_est = status_data.get('wait_time', 'unknown')
        kudos = status_data.get('kudos', 'unknown')
        print(f"  AI Horde Status [Poll {i+1}]: Pos={q_pos} | Est={wait_est}s | Kudos={kudos}")
        # Low-priority bail: on the first poll, if the estimated wait is too long,
        # cancel (refund) and fall back rather than burning kudos on a slow queue.
        if i == 0 and isinstance(wait_est, (int, float)) and wait_est > HORDE_MAX_WAIT_S:
            print(f"  ⚠ Horde queue wait ~{wait_est}s > {HORDE_MAX_WAIT_S}s (low priority). "
                  f"Cancelling and using fallback.")
            _cancel_horde_request(status_url, api_key)
            raise HordeQueueTooLong(f"queue wait {wait_est}s exceeds {HORDE_MAX_WAIT_S}s")

    # Queue did not drain within the polling ceiling: cancel (refund) and treat
    # as low-priority so the caller falls back instead of resubmitting.
    _cancel_horde_request(status_url, api_key)
    raise HordeQueueTooLong("AI Horde generation timed out (queue did not drain)")


def _weighted_post_choice(posts: list[dict], state: dict, platform: str = "instagram") -> dict:
    if not posts:
        raise RuntimeError(f"No posts available for weighted selection on {platform}.")
    active_series = state.get("active_series", {}).get(platform)
    if active_series:
        s_name = active_series.get("name")
        next_part = active_series.get("next_part", 1)
        series_match = None
        for post in posts:
            if post.get("series") == s_name and post.get("part") == next_part:
                series_match = post
                break
        if series_match:
            print(f"Continuing series '{s_name}' — Part {next_part}")
            return series_match
        state["active_series"][platform] = None
    if not state.get("active_series", {}).get(platform):
        new_series_candidates = [post.get("series") for post in posts if post.get("series") and post.get("part") == 1]
        if new_series_candidates and random.random() < 0.20:
            chosen_s = random.choice(new_series_candidates)
            for post in posts:
                if post.get("series") == chosen_s and post.get("part") == 1:
                    print(f"Starting new series: {chosen_s}")
                    state.setdefault("active_series", {}).setdefault(platform, {})
                    state["active_series"][platform] = {"name": chosen_s, "next_part": 1}
                    return post
    grouped: dict = {}
    for post in posts:
        pillar = str(post.get("pillar", "micro_philosophy") or "micro_philosophy").strip()
        grouped.setdefault(pillar, []).append(post)
    history_raw = state.get("pillar_history", [])
    if not isinstance(history_raw, list):
        history_raw = []
    history = [str(x) for x in history_raw if isinstance(x, str)]
    if len(history) > PILLAR_HISTORY_WINDOW:
        history = history[-PILLAR_HISTORY_WINDOW:]
        state["pillar_history"] = history
    candidates = [pillar for pillar in PILLAR_WEIGHTS.keys() if grouped.get(pillar)]
    if not candidates:
        return random.choice(posts)
    history_counts = {pillar: 0 for pillar in PILLAR_WEIGHTS.keys()}
    for pillar in history:
        if pillar in history_counts:
            history_counts[pillar] += 1
    window = max(1, min(PILLAR_HISTORY_WINDOW, len(history)))
    def _corrected_weight(pillar: str) -> float:
        base = PILLAR_WEIGHTS[pillar]
        if not history:
            return base
        expected = base * window
        actual = history_counts.get(pillar, 0)
        delta = expected - actual
        factor = max(0.55, min(1.45, 1.0 + (delta / max(1.0, window))))
        return max(0.001, base * factor)
    weights = [_corrected_weight(pillar) for pillar in candidates]
    total = sum(weights) or 1.0
    weights = [weight / total for weight in weights]
    chosen_pillar = random.choices(candidates, weights=weights, k=1)[0]
    last_pillar = str(state.get("last_pillar", "") or "").strip()
    if len(candidates) > 1 and chosen_pillar == last_pillar:
        alt_candidates = [pillar for pillar in candidates if pillar != last_pillar]
        alt_weights = [PILLAR_WEIGHTS[pillar] for pillar in alt_candidates]
        alt_total = sum(alt_weights) or 1.0
        alt_weights = [weight / alt_total for weight in alt_weights]
        chosen_pillar = random.choices(alt_candidates, weights=alt_weights, k=1)[0]
    chosen_post = random.choice(grouped[chosen_pillar])
    history.append(chosen_pillar)
    state["pillar_history"] = history[-PILLAR_HISTORY_WINDOW:]
    return chosen_post


def _image_cache_path() -> str:
    """Path to the raw (un-branded) AI Horde image cache."""
    return os.path.join(os.getcwd(), "images", ".horde_cache.png")


def _load_cached_image(max_age_minutes: int = 30) -> Optional[str]:
    """Return a recently generated raw image from the cache, if still fresh.

    A run can die after AI Horde returns an image but before branding/publishing
    completes. Reusing that image on the next run avoids paying kudos twice.
    """
    cache = _image_cache_path()
    if not os.path.exists(cache):
        return None
    age_minutes = (time.time() - os.path.getmtime(cache)) / 60.0
    if age_minutes > max_age_minutes:
        print(f"  Image cache stale ({age_minutes:.0f} min old); ignoring.")
        return None
    dest = get_output_path(ext="png")
    shutil.copy(cache, dest)
    print(f"  ✓ Reusing cached image ({age_minutes:.0f} min old) — no kudos spent.")
    return dest


def _save_image_cache(src_path: str) -> None:
    """Store a freshly generated raw image so a failed run can reuse it."""
    try:
        cache = _image_cache_path()
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        shutil.copy(src_path, cache)
    except Exception as e:
        print(f"  ⚠ Could not write image cache: {e}")


def _generate_image_cloudflare(prompt: str) -> str:
    """Primary image route: Cloudflare Workers AI (flux-1-schnell by default).

    Fast, no queue, 10k Neurons/day free (~900 flux-schnell images). Returns ""
    when unconfigured or on any failure (incl. daily-budget exhaustion) so the
    caller falls through to AI Horde. Dormant until CLOUDFLARE_ACCOUNT_ID and
    CLOUDFLARE_API_TOKEN are set. Model overridable via CLOUDFLARE_IMAGE_MODEL.
    """
    account_id = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
    api_token = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
    if not account_id or not api_token:
        return ""
    model = os.environ.get("CLOUDFLARE_IMAGE_MODEL", "@cf/black-forest-labs/flux-1-schnell")
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}"
    clean_prompt = sanitize_image_prompt(prompt)
    try:
        r = requests.post(url, headers={"Authorization": f"Bearer {api_token}"},
                          json={"prompt": clean_prompt}, timeout=120)
        if r.status_code != 200:
            print(f"  ⚠ Cloudflare image HTTP {r.status_code} — falling back to AI Horde. {r.text[:160]}")
            return ""
        final_path = get_output_path(ext="jpg")
        if "image" in r.headers.get("content-type", ""):
            with open(final_path, "wb") as f:
                f.write(r.content)
        else:
            img = r.json().get("result", {}).get("image", "")
            if not img:
                print("  ⚠ Cloudflare returned no image payload — falling back to AI Horde.")
                return ""
            with open(final_path, "wb") as f:
                f.write(base64.b64decode(img))
        print(f"  ✓ Cloudflare image ({model}): {final_path}")
        return final_path
    except Exception as e:
        print(f"  ⚠ Cloudflare image failed ({e}) — falling back to AI Horde.")
        return ""


def generate_image(prompt: str, deadline_seconds: int = 900) -> str:
    """Generate image with retries and censorship checks.

    Route order: Cloudflare Workers AI (primary, fast/no queue) -> AI Horde
    (secondary, kudos-guarded) -> stub fallback. Cloudflare is dormant until
    CLOUDFLARE_* creds are set, so without them this behaves exactly as before.

    `deadline_seconds` bounds the TOTAL wall-clock time across all attempts
    (default 15 min). On expiry we stop retrying and fall through to the stub
    fallback rather than raising, so a stall degrades to a usable image.
    """
    cached = _load_cached_image()
    if cached:
        return cached
    # Primary: Cloudflare Workers AI. One attempt; on failure/censorship fall
    # through to the AI Horde retry loop below.
    cf_path = _generate_image_cloudflare(prompt)
    if cf_path:
        if _is_image_censored(cf_path) is not True:
            _save_image_cache(cf_path)
            return cf_path
        print("  ⚠ Cloudflare image censored — falling back to AI Horde.")
    started = time.time()
    MAX_RETRIES = 2
    unknown_retry_done = False
    for attempt in range(MAX_RETRIES):
        if time.time() - started > deadline_seconds:
            print(f"  ⚠ Image generation deadline ({deadline_seconds}s) exceeded — "
                  f"abandoning AI Horde and using fallback.")
            break
        try:
            image_path = _generate_image_ai_horde(prompt)
            censorship = _is_image_censored(image_path)
            if censorship is True:
                print(f"Image attempt {attempt + 1} was censored. Retrying...")
                continue
            if censorship == "unknown":
                if unknown_retry_done:
                    # Second "unknown" — accept the image rather than looping forever.
                    print(f"OCR check unknown for {image_path} on retry; accepting image.")
                    _save_image_cache(image_path)
                    return image_path
                unknown_retry_done = True
                print(f"OCR check unknown for {image_path}; one retry remaining before accepting.")
                continue
            _save_image_cache(image_path)
            return image_path
        except HordeQueueTooLong as e:
            print(f"  ⚠ {e} — going straight to fallback (no resubmit).")
            break
        except Exception as e:
            print(f"Attempt {attempt + 1} failed: {e}")
            if attempt < MAX_RETRIES - 1:
                print("Waiting 5s before next attempt...")
                time.sleep(5)
    # If all AI Horde retries failed, try stub fallback before giving up.
    stub = _pick_stub_image(dest_path=f"images/post_stub_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg")
    if stub:
        print(f"  ✓ Stub fallback image used: {stub}")
        return stub
    raise RuntimeError("Failed to generate a valid image after retries and no stub fallback available.")

USED_STUBS_PATH = "used_stubs.json"


def _load_used_stubs() -> set:
    """Load the set of stub images already used in the current cycle."""
    try:
        with open(USED_STUBS_PATH, encoding="utf-8") as fh:
            data = json.load(fh)
        return set(data.get("used", []))
    except Exception:
        return set()


def _save_used_stubs(used: set) -> None:
    """Persist the used-stub tracker."""
    try:
        with open(USED_STUBS_PATH, "w", encoding="utf-8") as fh:
            json.dump({"used": sorted(used)}, fh, indent=2)
    except Exception as exc:
        print(f"  ⚠ Could not persist used-stub tracker: {exc}")


def _pick_stub_image(dest_path: str = "images/post_stub.jpg") -> Optional[str]:
    """Pick a random existing clean post_ image and copy it to dest_path,
    for use as a fallback when AI Horde image generation fails or is unreachable.
    Returns the destination path on success, or None if no clean images are available.
    Only uses pre-branding _clean.jpg files (no WIGMAN logo) and verified clean
    _unique.jpg files. Excludes branded post_*.jpg and _unique.jpg files with
    embedded text (post_3003_unique.jpg / post_2003_unique.jpg have "AH, YES" meme).
    """
    candidates: list[str] = []

    # Pre-branding clean images (no WIGMAN PUBLISHERS logo, no text overlays)
    for f in sorted(glob.glob("images/post_*_clean.jpg")):
        # Skip tiny/blank stubs (<50KB)
        if os.path.getsize(f) < 50000:
            continue
        candidates.append(f)

    # Verified clean _unique.jpg files (no embedded meme text)
    # post_3003_unique.jpg and post_2003_unique.jpg contain "AH, YES" text -> excluded
    clean_unique = [
        "images/post_3002_unique.jpg",
        "images/post_2002_unique.jpg",
    ]
    for f in clean_unique:
        if os.path.exists(f) and os.path.getsize(f) >= 50000:
            candidates.append(f)

    # Raw AI Horde PNGs that passed the 1024x1280 + non-blank check. These are
    # un-branded (no logo, no overlay) and are the bulk of the fallback pool —
    # without them the picker finds nothing in forwilma/, which has no
    # _clean.jpg files at all.
    for f in sorted(glob.glob("images/post_*.png")):
        try:
            if os.path.getsize(f) < 50000:
                continue
            with Image.open(f) as im:
                if im.size != (1024, 1280):
                    continue
            candidates.append(f)
        except Exception:
            continue

    if not candidates:
        print("  ⚠ No clean stub images available for fallback.")
        return None

    # Never repeat a stub until the whole pool has been used. random.choice
    # alone repeats within a handful of picks (birthday paradox) — the same
    # base showing up on consecutive posts is the symptom being reported.
    # The tracker is CWD-relative, so main (repo root) and Wilma (forwilma/)
    # each get their own pool and their own cycle.
    used = _load_used_stubs()
    fresh = [c for c in candidates if c not in used]
    if not fresh:
        print(f"  ♻️ All {len(candidates)} stub images used — starting a new cycle")
        used = set()
        fresh = list(candidates)

    picked = random.choice(fresh)
    used.add(picked)
    _save_used_stubs(used)
    remaining = len(candidates) - len(used)
    print(
        f"  → Fallback: copying clean stub image {os.path.basename(picked)} "
        f"→ {dest_path} ({remaining} unused left)"
    )
    try:
        shutil.copy(picked, dest_path)
        return dest_path
    except Exception as e:
        print(f"  ⚠ Failed to copy stub image {picked}: {e}")
        return None


def generate_images_batch(prompt: str, n: int) -> List[str]:
    """Generates a batch of images with varied prompts, gracefully handling failures."""
    paths: List[str] = []
    modifiers = list(BRAND_MODIFIERS if BRAND_MODE else GENERIC_MODIFIERS)
    random.shuffle(modifiers)
    
    for i in range(n):
        mod = modifiers[i % len(modifiers)]
        varied_prompt = f"{prompt}, {mod}"
        print(f"Generating image {i+1}/{n} with variation: {mod}")
        try:
            p = generate_image(varied_prompt)
            paths.append(p)
        except Exception as e:
            print(f"Skipping image {i+1} due to repeated failures: {e}")
            
    if not paths:
        raise RuntimeError("Failed to generate ANY images in the batch.")
    return paths


_SLIDE_LABEL_RE = re.compile(
    r'^\s*\(?\s*'
    r'(?:s?lide\s*\d+|post[_\s]*caption|footer|cta|call\s*to\s*action|action|'
    r'hook|context|reframe|truth|image|visual|background|design|layout|text)'
    r'\s*\)?\s*[:.\-]\s*',
    re.IGNORECASE,
)
_SLIDE_NUMBER_RE = re.compile(r'^\s*\d+\s*[).:\-]\s*')
# A slide that is nothing but a label is not copy.
_SLIDE_LABEL_ONLY_RE = re.compile(
    r'^(?:s?lide\s*\d+|post[_\s]*caption|footer|cta)\s*[:.\-]?$', re.IGNORECASE
)


def _strip_slide_labels(text: str) -> str:
    """Remove every leading slide label from model output.

    Models emit nested and numbered forms ("1) slide1: Slide 1: copy"), so a
    single pass is not enough — loop until the line stops changing. Published
    slides have carried raw labels ("Slide 1:", "FOOTER:", "slide1:") precisely
    because one pass left the inner label behind. The truncated "lideN:" form
    is included because it has reached a published slide.
    """
    s = text
    for _ in range(6):
        before = s
        s = _SLIDE_NUMBER_RE.sub('', s)
        s = _SLIDE_LABEL_RE.sub('', s)
        s = s.lstrip()
        if s == before:
            break
    return s


def _carousel_narrative_ok(narrative: dict) -> bool:
    """True when a carousel narrative carries no agent-leak patterns.

    Slides and the post caption go straight onto published carousel images,
    so LLM output that leaks process notes (placeholders, persona headers,
    markdown scaffolding) must fall through to the next route rather than
    reach a slide.
    """
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))
        from brand_guardian import has_agent_leak  # type: ignore[import-not-found]
    except Exception:
        return True  # gate unavailable — do not block on it
    for line in list(narrative.get("slides") or []) + [narrative.get("post_caption") or ""]:
        if has_agent_leak(str(line)):
            return False
    slides = [str(s).strip() for s in (narrative.get("slides") or [])]
    if len(slides) == 5:
        import difflib
        import re as _re
        s4, s5 = slides[3].lower(), slides[4].lower()
        # Slide 5 is a callback closure, not a second instruction or a CTA.
        if _re.match(r"^(pick|start|try|save|comment|share|choose|swipe)\b", s5):
            return False
        if difflib.SequenceMatcher(None, s4, s5).ratio() > 0.6:
            return False
    return True


def _normalize_carousel(narrative: Optional[dict]) -> Optional[dict]:
    """Clean an LLM carousel narrative into publishable shape.

    Slides render on a 1000px image, so each slide must stay under ~16
    words. LLMs ignore brevity instructions and emit paragraphs; take the
    first sentence when a slide runs long. Also:
      - drop channel control tokens some models leak (<|channel|>...)
      - reject an empty/degenerate post caption (synthesize from slides)
    Returns None when the narrative is unusable (caller falls through).
    """
    import re
    if not narrative:
        return None

    raw_slides = [str(s).strip() for s in (narrative.get("slides") or []) if str(s).strip()]

    # Channel control tokens (liquid/2.6B emits "<|channel|>thought" mid-copy)
    slides = []
    for s in raw_slides:
        if re.search(r'<\|\w+\|>', s):
            continue
        slides.append(s)
    if len(slides) < 5:
        return None

    slides = slides[:5]
    norm = []
    for s in slides:
        # Markdown emphasis renders as literal asterisks on PIL — strip it
        # BEFORE label removal: a label wrapped in **...** ("**Slide 1:** copy")
        # only becomes visible as a label once the asterisks are gone.
        s = re.sub(r'\*+', '', s)
        s = re.sub(r'\s*_([^_]+)_\s*', r' \1 ', s)
        # Strip every leading label, repeatedly (see _strip_slide_labels).
        s = _strip_slide_labels(s)
        # Slides are statements, not dialogue — drop quote marks (also kills
        # unbalanced quotes from the model)
        s = re.sub(r'["\u201c\u201d]', '', s)
        s = re.sub(r'\s{2,}', ' ', s).strip().rstrip('.,;:').strip()
        # A slide that is nothing but a label ("slide1:", "FOOTER:") is not
        # copy — the model sometimes emits the label on its own line.
        if _SLIDE_LABEL_ONLY_RE.match(s) or len(s.split()) < 3:
            continue
        # First sentence only when the slide runs long
        if len(s.split()) > 16:
            m = re.match(r'^(.{5,160}?[.!?])(?:\s|$)', s)
            if m and len(m.group(1).split()) <= 22:
                s = m.group(1)
            else:
                # No sentence end in range — cut at the last clause boundary
                # (comma / dash) inside the word limit rather than mid-phrase
                words = s.split()
                cut = words[:16]
                last_break = max((i for i, w in enumerate(cut) if w.endswith((",", ";", "—", "-"))), default=None)
                if last_break:
                    cut = cut[:last_break + 1]
                s = " ".join(cut).rstrip(".,;:—-") + "."
        if s:
            norm.append(s)
    if len(norm) < 5:
        return None

    caption = str(narrative.get("post_caption") or "").strip().strip('"\u201c\u201d\u2018\u2019')
    caption = re.sub(r'<\|\w+\|>', '', caption).strip()
    if len(caption) < 20:
        # Degenerate caption — synthesize from the hook + reframe slides
        caption = f"{norm[0]}\n\n{norm[2]}\n\nSave this for when you need it."
    return {"slides": norm, "post_caption": caption}


_CAROUSEL_HASHTAGS = {
    "wilma": "#DigitalGuardian #DigitalParenting #DigitalSafety #ParentingTips",
    "dark": "#TheNineStitches",
}


def _with_carousel_signature(caption: str, style: str) -> str:
    """Replace any trailing hashtag line with exactly one canonical brand line."""
    import re as _re
    body = (caption or "").strip()
    body = _re.sub(r"(?:\n\s*)?#\w+(?:\s+#\w+)*\s*$", "", body).rstrip()
    tags = _CAROUSEL_HASHTAGS.get(style, _CAROUSEL_HASHTAGS["dark"])
    return f"{body}\n\n{tags}" if body else tags


def _build_carousel_narrative(pillar: str, topic: str, style: str = "dark") -> dict:
    """
    Build a structured carousel narrative from pillar/topic.
    Returns dict with:
      - slides: list of 5 slide texts [hook, context, truth, action, closure]
      - post_caption: combined narrative string for the post body
    Style presets:
      - "dark"   → main carousel (concise, bold, sans-serif)
      - "wilma"  → Wilma cream paper (slightly longer, serif, reflective)

    Route 1 (preferred): hosted model via Cloudflare ("playground" route) —
    better copy, no AI Horde kudos consumed. Encodes the carousel anatomy
    that outperforms: hook-as-promise, context/stakes, reframe, action, CTA.
    Route 2: AI Horde (kept as fallback while kudos last).
    Route 3: deterministic templates — topic-aware, never generic boilerplate.
    """
    pillar_title = pillar.replace('_', ' ').title()
    topic_clean = topic.strip().rstrip('.')
    t = topic_clean.lower()
    voice = "Max Wigman: grounded, slightly literary, reflective, occasionally wry." if style == "dark" else "Warm, reflective, plain-spoken, a parent figuring it out alongside you."
    imagery = (
        "Soft, moody winter-nature photography with a dark editorial overlay: quiet, "
        "observant, slightly literary. The caption should feel like a note left in a "
        "book, not an ad."
        if style == "dark" else
        "Warm, sunlit, cream-toned lifestyle photography: a calm home, a parent and "
        "child outdoors, gentle and unhurried. The caption should feel like one parent "
        "telling another what actually worked, not a lecture."
    )

    # Route 1: hosted model (Cloudflare)
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))
        import cloudflare_captions as _orc  # type: ignore[import-not-found]
        narrative = _normalize_carousel(_orc.carousel_narrative(topic_clean, voice=voice, imagery=imagery))
        if narrative and _carousel_narrative_ok(narrative):
            print("  🤖 Carousel narrative via Cloudflare")
            narrative["post_caption"] = _with_carousel_signature(narrative["post_caption"], style)
            return narrative
        print("  ⚠ Cloudflare narrative failed the leak floors — falling through")
    except Exception as _e:
        print(f"  ⚠ Cloudflare carousel route unavailable ({_e})")

    # Route 2: AI Horde
    system_prompt = (
        f"You are a social-media editor for {voice}\n"
        "Write 5 short carousel slides plus one short editorial post caption.\n"
        "Each slide must do different narrative work: provocative opener, "
        "assumption challenge, unspoken truth, counterintuitive action, callback "
        "closure that resolves the opener. Slide 5 is the payoff, NOT another "
        "instruction and not a CTA: never repeat slide 4 or start with Pick, "
        "Start, Try, Save, Comment or Share.\n"
        "The caption is 2-3 short paragraphs (70-110 words), not a recap: open "
        "with the sharpest version of the hook, develop the tension the slides only "
        "name, close with one specific question. Match the quiet, intentional "
        "imagery: calm, observant, unhurried.\n"
        "No recycled phrases. No hashtags. No marketing language. No 'swipe'."
    )
    prompt = (
        f"Pillar: {pillar_title}\n"
        f"Topic: {topic_clean}\n"
        f"Style: {style}\n"
        f"Visual mood: {imagery}\n\n"
        "Return exactly 5 slide lines, then a line containing only ---CAPTION---, "
        "then the post caption. The caption may span several lines.\n"
        "1) slide1\n2) slide2\n3) slide3\n4) slide4\n5) slide5\n---CAPTION---\n"
        "post caption here"
    )
    try:
        text = _generate_text_ai_horde(prompt, system_prompt=system_prompt, max_tokens=512)
    except Exception:
        text = ""
    if text:
        import re
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        cleaned = []
        for line in lines:
            # Drop production directions ("Image: ...", "Art direction: ...") —
            # they are design notes, not slide copy.
            if re.match(r'^\s*(image|visual|background|art\s*direction|design|layout)\s*:', line, re.IGNORECASE):
                continue
            # Strip every leading label, repeatedly — AI Horde nests them
            # ("1) slide1: Slide 1: copy") and a single pass left the inner
            # label behind on published slides.
            line = _strip_slide_labels(line)
            line = line.strip().strip('"\u201c\u201d\u2018\u2019\'')
            if line and not _SLIDE_LABEL_ONLY_RE.match(line):
                cleaned.append(line)
        # Split on the delimiter before stripping slide labels, so caption
        # paragraphs are preserved verbatim.
        cap_at = next((i for i, line in enumerate(cleaned)
                       if line.strip().lower().startswith("---caption---")), None)
        if cap_at is not None:
            slide_lines = cleaned[:cap_at]
            caption_text = "\n\n".join(l for l in cleaned[cap_at + 1:] if l)
        else:
            slide_lines = cleaned[:5]
            caption_text = cleaned[5] if len(cleaned) > 5 else ""
        if len(slide_lines) >= 5 and caption_text:
            candidate = _normalize_carousel({"slides": slide_lines[:5], "post_caption": caption_text})
            if candidate and _carousel_narrative_ok(candidate):
                print("  🤖 Carousel narrative via AI Horde")
                candidate["post_caption"] = _with_carousel_signature(candidate["post_caption"], style)
                return candidate
            if candidate:
                print("  ⚠ AI Horde narrative failed the leak floors — falling through")
        elif cleaned:
            print(f"  ⚠ AI Horde returned {len(cleaned)} usable lines (need 5 + caption) — falling through")

    # Route 3: deterministic fallback — topic-aware, each slide does distinct
    # work. The old fallback was the same generic boilerplate for every topic
    # ("Most people create content to be heard..."), which is why carousels
    # looked interchangeable when the LLM routes were exhausted.
    print("  📝 Carousel narrative via deterministic editor")
    if style == "wilma":
        slides = [
            f"Nobody tells you the hard part of {t}.",
            "We think it needs walls, restrictions, big swings.",
            "The quiet part: small inputs create massive outcomes.",
            "Show up when it doesn't feel cinematic.",
            "Start with one small input this week.",
        ]
        post_caption = (
            f"{topic_clean}\n\n"
            f"We tend to make {t} harder than it needs to be. More rules, more "
            "vigilance, more second-guessing. That is what worry looks like when "
            "it has nowhere else to go.\n\n"
            "What actually changes things is smaller and quieter: one boundary "
            "said out loud and kept on an ordinary Tuesday. Not a system. A habit. "
            "The kind that stops feeling like a restriction once everyone knows "
            "why it is there.\n\n"
            "What is the one small boundary your family has actually kept?"
        )
    else:
        _DARK_SLIDE_OPENERS = [
            f"The real cost of {t} isn't what you think.",
            f"Everyone talks about {t}. Nobody talks about this.",
            f"{t} looks different once you stop optimizing for the obvious.",
            f"The part of {t} nobody warns you about.",
            f"We keep getting {t} wrong. Here's why.",
        ]
        _DARK_OPENERS_IDX = int(hashlib.md5(t.encode()).hexdigest(), 16) % len(_DARK_SLIDE_OPENERS)
        opener = _DARK_SLIDE_OPENERS[_DARK_OPENERS_IDX]
        # Slide 5 resolves the opener instead of repeating slide 4's action.
        _DARK_CLOSURES = [
            "The cost was never the minutes. It was the attention.",
            "It was never the device. It was what the device replaced.",
            "The rule was never the point. The conversation was.",
            "What changed wasn't the hours. It was the attention.",
            "The noise was never outside. It was our permission for it.",
        ]
        closure = _DARK_CLOSURES[_DARK_OPENERS_IDX]
        slides = [
            opener,
            "We optimize for the wrong thing and call it discipline.",
            "Depth needs time, silence, and the luxury of boredom.",
            "Pick one thing today and let the rest wait.",
            closure,
        ]
        post_caption = (
            f"{topic_clean}\n\n"
            f"There is a version of {t} that gets discussed in grand terms — "
            "frameworks, rules, a complete reset. Most of it is noise. What lasts "
            "is usually one unglamorous choice made on a day nobody was watching.\n\n"
            "That is the part worth paying attention to. Not the plan, but the "
            "small input you would still repeat if no one saw the result. It is "
            "slower than a promise and far more reliable than a burst of effort.\n\n"
            "Which small input in your own routine would still be there if nobody "
            "noticed?"
        )

    return {
        "slides": slides,
        "post_caption": _with_carousel_signature(post_caption, style),
    }


def generate_carousel(pillar: str, topic: str, timestamp: str, footer_text: str = "M.W.E. WIGMAN | THE NINE STITCHES", slides: Optional[List[str]] = None) -> List[str]:
    """
    Generate a 5-slide LinkedIn/Instagram carousel from a pillar/topic.
    Style: dark minimalist quote card — pure black framing bars, dark charcoal
    center, soft blurred orb, white sans-serif text centered, attribution footer.
    Slides follow high-performing carousel anatomy:
    - 4:5 ratio (1080x1350)
    - Slide 1 = hook question
    - Slide 2 = quick context/lens
    - Slide 3 = reframe or pivot
    - Slide 4 = actionable system/framework
    - Slide 5 = callback closure that resolves the hook (not a second CTA)
    Returns list of 5 image paths.
    """
    try:
        from PIL import Image, ImageDraw, ImageFont, ImageFilter
        import textwrap
    except Exception as e:
        print(f"Carousel generation skipped (missing PIL): {e}")
        return []

    pillar_title = pillar.replace('_', ' ').title()
    topic_clean = topic.strip().rstrip('.')
    if slides is None:
        narrative = _build_carousel_narrative(pillar, topic, style="dark")
        slides = list(narrative.get("slides", []))
    base_dir = "images"
    paths: List[str] = []

    # Palette
    BG_TOP_BOTTOM = (8, 8, 8)
    BG_CENTER = (28, 30, 36)
    INSET_BORDER = (60, 64, 72)
    ORB_COLOR = (50, 58, 80)
    TEXT_COLOR = (240, 240, 240)
    FOOTER_COLOR = (160, 165, 175)

    def _load_sans(size: int):
        font_paths = [
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/calibri.ttf",
            "C:/Windows/Fonts/tahoma.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "DejaVuSans.ttf",
            "Arial.ttf",
        ]
        for path in font_paths:
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
        return ImageFont.load_default()

    def _load_sans_bold(size: int):
        font_paths = [
            "C:/Windows/Fonts/arialbd.ttf",
            "C:/Windows/Fonts/calibrib.ttf",
            "C:/Windows/Fonts/tahomabd.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "DejaVuSans-Bold.ttf",
        ]
        for path in font_paths:
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
        return ImageFont.load_default()

    for i, text in enumerate(slides):
        out_path = f"{base_dir}/carousel_{timestamp}_slide_{i+1}.jpg"
        os.makedirs(base_dir, exist_ok=True)

        w, h = 1080, 1350
        img = Image.new("RGB", (w, h), BG_TOP_BOTTOM)

        # Central panel
        margin_x = 70
        margin_y = 170
        panel = (margin_x, margin_y, w - margin_x, h - margin_y)
        draw = ImageDraw.Draw(img)
        draw.rectangle(panel, fill=BG_CENTER)

        # Inset border
        inset = 18
        draw.rectangle(
            (
                panel[0] + inset,
                panel[1] + inset,
                panel[2] - inset,
                panel[3] - inset,
            ),
            outline=INSET_BORDER,
            width=2,
        )

        # Soft orb behind text
        orb_size = min(w, h) // 3
        orb_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        od = ImageDraw.Draw(orb_layer)
        od.ellipse(
            (
                (w - orb_size) / 2 - orb_size * 0.15,
                (h - orb_size) / 2 - orb_size * 0.05,
                (w + orb_size) / 2 + orb_size * 0.15,
                (h + orb_size) / 2 + orb_size * 0.15,
            ),
            fill=(*ORB_COLOR, 120),
        )
        orb_layer = orb_layer.filter(ImageFilter.GaussianBlur(radius=70))
        img = Image.alpha_composite(img.convert("RGBA"), orb_layer).convert("RGB")
        draw = ImageDraw.Draw(img)

        # Font sizing
        is_cta = i == 4
        header_size = 68 if is_cta else 62
        footer_size = 28
        font = _load_sans(header_size)
        font_bold = _load_sans_bold(header_size)
        font_footer = _load_sans(footer_size)

        # Wrap text — cap at 3 lines to prevent overlap with footer
        max_text_width = panel[2] - panel[0] - inset * 2 - 40
        raw = text.split("\n")[0]
        wrap_width = max(16, int(max_text_width / (header_size * 0.45)))
        wrapped_lines = textwrap.wrap(raw, width=wrap_width)
        # Truncate to 3 lines max — anything longer overlaps the footer
        if len(wrapped_lines) > 3:
            wrapped_lines = wrapped_lines[:3]
            # Add ellipsis to last line
            wrapped_lines[-1] = wrapped_lines[-1].rstrip() + "…"

        # Recalculate metrics
        line_hs = []
        for line in wrapped_lines:
            bbox = draw.textbbox((0, 0), line, font=font)
            line_hs.append(bbox[3] - bbox[1])
        line_h = max(line_hs) if line_hs else 40
        line_spacing = 26
        th = line_h * len(wrapped_lines) + line_spacing * max(0, len(wrapped_lines) - 1)

        # Place text block in the middle of the panel, above footer
        footer_space = 80 if i == 4 else 110
        available_h = (panel[3] - footer_space) - (panel[1] + 40)
        block_y = panel[1] + 40 + (available_h - th) / 2
        block_x = panel[0] + 40

        # Draw main quote
        for line_idx, line in enumerate(wrapped_lines):
            lf = font_bold if is_cta else font
            line_w = draw.textbbox((0, 0), line, font=lf)[2] - draw.textbbox((0, 0), line, font=lf)[0]
            line_x = block_x + (max_text_width - line_w) / 2
            line_y = block_y + line_idx * (line_h + line_spacing)
            draw.text((line_x, line_y), line, font=lf, fill=TEXT_COLOR)

        # Footer attribution (slides 1-4); slide 5 keeps the CTA text itself prominent
        if i < 4:
            footer_text = footer_text or "M.W.E. WIGMAN | THE NINE STITCHES"
            fbbox = draw.textbbox((0, 0), footer_text, font=font_footer)
            fw = fbbox[2] - fbbox[0]
            fh = fbbox[3] - fbbox[1]
            fx = panel[0] + (panel[2] - panel[0] - fw) / 2
            fy = panel[3] - inset - 20 - fh
            draw.text((fx, fy), footer_text, font=font_footer, fill=FOOTER_COLOR)

        img.save(out_path, format="JPEG", quality=95, optimize=True)
        paths.append(out_path)

    return paths


def generate_wilma_carousel(
    pillar: str,
    topic: str,
    timestamp: str,
    footer_text: str = "DIGITAL GUARDIAN | WILMA",
    slides: Optional[List[str]] = None,
) -> List[str]:
    """
    Wilma-specific carousel: textured cream paper background, centered serif text,
    no highlight, footnote footer. 1080x1350, 5 slides.
    """
    try:
        from PIL import Image, ImageDraw, ImageFont, ImageFilter
        import textwrap, random
    except Exception as e:
        print(f"Wilma carousel generation skipped (missing PIL): {e}")
        return []

    pillar_title = pillar.replace('_', ' ').title()
    topic_clean = topic.strip().rstrip('.')
    if slides is None:
        narrative = _build_carousel_narrative(pillar, topic, style="wilma")
        slides = list(narrative.get("slides", []))

    base_dir = "images"
    paths: List[str] = []

    BG = (245, 242, 235)
    TEXT_COLOR = (18, 18, 18)
    FOOTER_COLOR = (90, 85, 78)

    def _load_serif(size: int):
        font_paths = [
            "C:/Windows/Fonts/times.ttf",
            "C:/Windows/Fonts/timesbd.ttf",
            "C:/Windows/Fonts/georgia.ttf",
            "C:/Windows/Fonts/georgiab.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
            "DejaVuSerif.ttf",
        ]
        for path in font_paths:
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
        return ImageFont.load_default()

    def _load_serif_bold(size: int):
        font_paths = [
            "C:/Windows/Fonts/timesbd.ttf",
            "C:/Windows/Fonts/georgiab.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
            "DejaVuSerif-Bold.ttf",
        ]
        for path in font_paths:
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
        return ImageFont.load_default()

    for i, text in enumerate(slides):
        out_path = f"{base_dir}/carousel_{timestamp}_slide_{i+1}.jpg"
        os.makedirs(base_dir, exist_ok=True)

        w, h = 1080, 1350
        img = Image.new("RGB", (w, h), BG)

        # subtle paper grain
        if i < 4:
            grain = Image.new("RGB", (w, h), BG)
            gdraw = ImageDraw.Draw(grain)
            for _ in range(18000):
                x = random.randint(0, w - 1)
                y = random.randint(0, h - 1)
                shade = random.randint(-12, 12)
                px = tuple(max(0, min(255, c + shade)) for c in BG)
                gdraw.point((x, y), fill=px)
            grain = grain.filter(ImageFilter.GaussianBlur(radius=1.2))
            img = Image.blend(img, grain, alpha=0.18)

        draw = ImageDraw.Draw(img)

        is_cta = i == 4
        header_size = 66 if is_cta else 60
        footer_size = 26
        font = _load_serif(header_size)
        font_bold = _load_serif_bold(header_size)
        font_footer = _load_serif(footer_size)

        panel_x = 80
        panel_y = 160
        max_text_width = w - panel_x * 2
        raw = text.split("\n")[0]
        wrap_width = max(14, int(max_text_width / (header_size * 0.52)))
        wrapped_lines = textwrap.wrap(raw, width=wrap_width)

        line_hs = []
        for line in wrapped_lines:
            bbox = draw.textbbox((0, 0), line, font=font_bold if is_cta else font)
            line_hs.append(bbox[3] - bbox[1])
        line_h = max(line_hs) if line_hs else 38
        line_spacing = 24
        th = line_h * len(wrapped_lines) + line_spacing * max(0, len(wrapped_lines) - 1)

        footer_space = 90 if is_cta else 110
        available_h = (h - panel_y - footer_space) - (panel_y + 40)
        block_y = panel_y + 40 + (available_h - th) / 2
        block_x = panel_x

        for line_idx, line in enumerate(wrapped_lines):
            lf = font_bold if is_cta else font
            line_w = draw.textbbox((0, 0), line, font=lf)[2] - draw.textbbox((0, 0), line, font=lf)[0]
            line_x = block_x + (max_text_width - line_w) / 2
            line_y = block_y + line_idx * (line_h + line_spacing)
            draw.text((line_x, line_y), line, font=lf, fill=TEXT_COLOR)

        if is_cta:
            footer_text = footer_text or "DIGITAL GUARDIAN | WILMA"
            fbbox = draw.textbbox((0, 0), footer_text, font=font_footer)
            fw = fbbox[2] - fbbox[0]
            fh = fbbox[3] - fbbox[1]
            fx = (w - fw) / 2
            fy = h - panel_y - 20 - fh
            draw.text((fx, fy), footer_text, font=font_footer, fill=FOOTER_COLOR)

        img.save(out_path, format="JPEG", quality=95, optimize=True)
        paths.append(out_path)

    return paths


# -------------------------
# Main flow
# -------------------------

def extract_text_from_pdf(pdf_path: str) -> str:
    """Extracts all text from a given PDF file."""
    if not os.path.exists(pdf_path):
        print(f"Warning: The PDF file '{pdf_path}' does not exist.")
        return ""

    full_text = []
    try:
        with open(pdf_path, 'rb') as file:
            reader = PyPDF2.PdfReader(file)
            for page_num in range(len(reader.pages)):
                page = reader.pages[page_num]
                text = page.extract_text()
                if text:
                    full_text.append(text)
    except Exception as e:
        print(f"Error extracting text from PDF: {e}")
        return ""
    
    return "\n".join(full_text)


def extract_book_insights(text: str) -> dict:
    """Extract key themes and structure from book for better context."""
    insights = {
        "central_question": "What happens if you try to fail and succeed?",
        "epigraph": "To become, be calm. To be calm, pretend to be calm.",
        "chapters": [],
        "key_concepts": [
            "intention vs outcome", "productive failure", "adversity-growth cycles",
            "antifragility", "wabi-sabi", "kintsugi", "keystone species"
        ]
    }
    
    if text:
        import re
        chapter_matches = re.findall(r"(?:Chapter|CHAPTER)\s+(\d+)\s*[:.-]?\s*(.*)", text[:10000])
        for num, title in chapter_matches[:5]:
            insights["chapters"].append({"number": int(num), "title": title.strip()})
            
    if not insights["chapters"]:
        insights["chapters"] = [
            {"number": 1, "title": "The One in Time", "theme": "Intention vs. Outcome"},
            {"number": 2, "title": "If you can't evade it, embrace it", "theme": "Adversity and Growth"}
        ]
        
    return insights


def add_static_text_overlay(image_path: str, text_overlay: str) -> str:
    """
    Bold, massive high-legibility text overlay for maximum impact.
    """
    try:
        from PIL import Image, ImageDraw, ImageFont, ImageFilter
        import textwrap
    except Exception as e:
        print(f"Static text overlay skipped (missing deps): {e}")
        return image_path

    overlay = (text_overlay or "").strip().replace("\n", " ")
    if not overlay:
        return image_path

    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    w, h = img.size

    def _load_font(size: int):
        # Professional font search for Windows and Linux (GitHub Actions)
        paths = [
            "DejaVuSans-Bold.ttf",
            "Arial Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "C:/Windows/Fonts/segoeuib.ttf",
            "Arial Bold.ttf"
        ]
        for path in paths:
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
        return ImageFont.load_default()

    font_size = 75 if len(overlay) < 25 else 60
    font = _load_font(font_size)

    # If text is too tall, reduce font and rewrap until it fits within the usable panel bounds.
    # The panel itself will be clamped to max_box_h/max_box_w, so font reduction must honor
    # the true available text height below the panel padding, otherwise text is cropped.
    pad_x, pad_y = 60, 50
    max_box_w = w - 40
    max_box_h = h - 40
    max_text_w = max_box_w - pad_x * 2
    max_text_h = max_box_h - pad_y * 2

    # Wrap text using the max available text width so the panel never exceeds image bounds.
    words = overlay.upper().split()
    lines = []
    current = ""
    for word in words:
        test = (current + " " + word).strip()
        test_bbox = draw.textbbox((0, 0), test, font=font)
        if (test_bbox[2] - test_bbox[0]) > max_text_w and current:
            lines.append(current)
            current = word
        else:
            current = test
    if current:
        lines.append(current)
    wrapped = "\n".join(lines)

    bbox = draw.multiline_textbbox((0, 0), wrapped, font=font, spacing=20, align="center")
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]

    # Reduce font until both wrapped width and height fit inside the usable panel.
    while (tw > max_text_w or th > max_text_h) and font_size > 28:
        font_size -= 4
        font = _load_font(font_size)
        lines = []
        current = ""
        for word in words:
            test = (current + " " + word).strip()
            test_bbox = draw.textbbox((0, 0), test, font=font)
            if (test_bbox[2] - test_bbox[0]) > max_text_w and current:
                lines.append(current)
                current = word
            else:
                current = test
        if current:
            lines.append(current)
        wrapped = "\n".join(lines)
        bbox = draw.multiline_textbbox((0, 0), wrapped, font=font, spacing=20, align="center")
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]

    box_w = tw + pad_x * 2
    box_h = th + pad_y * 2
    box_w = min(box_w, max_box_w)
    box_h = min(box_h, max_box_h)
    box_x = int((w - box_w) // 2)
    box_y = int((h - box_h) // 2 - (h * 0.05))
    box_x = max(20, min(box_x, w - box_w - 20))
    box_y = max(20, min(box_y, h - box_h - 20))

    overlay_layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay_layer)
    odraw.rectangle((box_x, box_y, box_x + box_w, box_y + box_h), fill=(0, 0, 0, 150))
    img = Image.alpha_composite(img.convert("RGBA"), overlay_layer).convert("RGB")
    draw = ImageDraw.Draw(img)

    tx = (w - tw) // 2
    ty = box_y + pad_y
    draw.multiline_text((tx, ty), wrapped, font=font, fill=(255, 255, 255), spacing=20, align="center")

    img.save(image_path, format="JPEG", quality=95, optimize=True)
    return image_path


def _build_deterministic_caption(post: dict, master_reflection: str, platform: str,
                                 state: dict, platforms: list) -> str:
    """Generate a caption with the deterministic editor + CTA + hashtags.

    Used when no agent bundle supplied captions, and as the fallback when an
    agent caption is rejected as reasoning rather than copy.
    """
    import random
    p = platform
    try:
        limits = {"bluesky": 250, "threads": 450, "instagram": 1400,
                  "linkedin": 1800, "pinterest": 450, "youtube": 400, "facebook": 500}
        hard_total_limits = {"bluesky": 300, "threads": 500, "pinterest": 500,
                             "instagram": 1600, "linkedin": 2000, "youtube": 600, "facebook": 600}
        max_c = limits.get(p.lower(), 1800)

        try:
            cta = choose_next_cta(state, preferred_category="engagement" if p.lower() == "linkedin" else None)
            cta = render_cta(cta)
            tags = choose_hashtags(state, post.get("pillar", ""), platform=p)
            linkedin_comment = random.choice(LINKEDIN_COMMENT_PROMPTS) if p.lower() == "linkedin" else ""
        except Exception as _cta_exc:
            print(f"  ⚠ CTA/hashtag setup failed: {_cta_exc}")
            cta = ""
            tags = []
            linkedin_comment = ""

        _reserved = 0
        if p.lower() == "bluesky":
            _reserved = len("\n\nWant to read more?... check out my LinkedIn")
        elif p.lower() == "linkedin":
            _reserved += len("\n\n" + (cta or ""))
            _reserved += len("\n\n" + " ".join(tags)) if tags else 0
            _reserved += len("\n\n" + linkedin_comment) if linkedin_comment else 0
        elif p.lower() == "youtube":
            if cta:
                _reserved += len("\n\n" + cta)
            if tags:
                _reserved += len("\n\n" + " ".join(tags))
        else:
            if cta:
                _reserved += len("\n\n" + cta)
            if p.lower() != "threads" and tags:
                _reserved += len("\n\n" + " ".join(tags))
        max_c = max(100, max_c - _reserved)

        tailored_cap = None
        try:
            _sys_path_hack = os.path.join(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__))), "scripts")
            if _sys_path_hack not in sys.path:
                sys.path.insert(0, _sys_path_hack)
            import cloudflare_captions as _orc  # type: ignore[import-not-found]
            if _orc.configured():
                _pillar = str(post.get("pillar") or "").strip()
                _lens = PILLAR_CAPTION_LENSES.get(_pillar, "")
                tailored_cap = _orc.tailor(master_reflection, p, max_c, lens=_lens)
        except Exception as _orc_exc:
            print(f"  ⚠ Cloudflare import/call failed ({_orc_exc})")

        # Reject leaky tailoring before it ships. Cloudflare sometimes returns
        # the model's working notes (a "Hook 1/2/3" menu + "Final Post:"
        # scaffolding, a "Caption:" label) instead of finished copy. The
        # deterministic editor on the clean master_reflection is the safe
        # fallback — and it is what the publish gate rebuilds from, so it must
        # itself be leak-free or the gate aborts instead of healing.
        if tailored_cap is not None:
            try:
                from brand_guardian import has_agent_leak, AGENT_LEAK_PATTERNS
                if has_agent_leak(tailored_cap, AGENT_LEAK_PATTERNS):
                    print(f"  ⚠ [{p}] tailored caption carries agent leak — using deterministic editor")
                    tailored_cap = None
            except Exception:
                pass
        if tailored_cap is None:
            tailored_cap = _ai_verify_caption(master_reflection, p, max_c)
        if tailored_cap is None:
            raise ValueError("AI editor returned None")
        final_cap = _strip_trailing_cta(tailored_cap.strip())

        if p.lower() == "bluesky":
            final_cap += "\n\nWant to read more?... check out my LinkedIn"
        elif p.lower() == "linkedin":
            if cta: final_cap += "\n\n" + cta
            if tags: final_cap += "\n\n" + " ".join(tags)
        else:
            if cta: final_cap += "\n\n" + cta
            if p.lower() != "threads" and tags:
                final_cap += "\n\n" + " ".join(tags)
        return clean_caption_formatting(final_cap)
    except Exception as e:
        print(f"  ⚠ Deterministic caption failed for {p}: {e}")
        return ""


def _generate_reel_via_ffmpeg(image_path: str, output_path: str, template: str, post_id=None) -> bool:
    """Generate a reel using scripts/generate_reel.py with the given template."""
    script = Path(__file__).parent / "scripts" / "generate_reel.py"
    if not script.exists():
        return False
    cmd = [
        sys.executable,
        str(script),
        "--template", template,
        "--post_id", str(post_id) if post_id else "unknown",
        "--output", output_path,
        # Reels posted silent get throttled on Reels/Shorts, so mix a
        # royalty-free track from audio/ under the video by default.
        "--audio",
        # Same seed as the template rotation: post_id picks the track, so a
        # bundle always ships with the same music and no state file is needed.
        "--audio-index", str((int(post_id) if post_id else 0) % 3),
    ]
    print(f"    Running: {' '.join(cmd)}")
    sys.stdout.flush()
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"    ffmpeg reel error: {result.stderr[-300:]}")
        return False
    if not os.path.exists(output_path):
        print(f"    Output not created: {output_path}")
        return False
    print(f"    ✓ {os.path.getsize(output_path) // 1024} KB")
    return True


def generate_reel(image_path: str, text_overlay: str, output_path: str = "reel.mp4", duration_s: float = 8.0, is_custom_brand: bool = False) -> tuple[str, str]:
    """
    Create a professional Reel (1080x1920) with mirrored-blur background,
    cinematic 'slow-drift' zoom, and massive, high-impact animated text.
    """
    from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageOps
    import textwrap

    if VideoClip is None or AudioFileClip is None:
        raise RuntimeError("MoviePy components not loaded correctly. Video generation failed.")

    audio_file, audio_title = _fetch_ambient_music("reel_audio.mp3")
    
    W, H = 1080, 1920
    fps = 30
    duration_s = float(max(6.0, min(10.0, duration_s)))
    base = Image.open(image_path).convert("RGB")

    def _load_font(size: int):
        # Professional font search with Linux fallbacks for GitHub Actions
        paths = [
            "DejaVuSans-Bold.ttf", 
            "Arial Bold.ttf", 
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "C:/Windows/Fonts/arialbd.ttf"
        ]
        for name in paths:
            try: return ImageFont.truetype(name, size=size)
            except Exception: continue
        # Massive fallback if no font found: PIL default is too small, 
        # but we can't do much without a file. 
        # We'll at least warn or try a generic name.
        try: return ImageFont.truetype("arial.ttf", size=size)
        except Exception: return ImageFont.load_default()

    # MASSIVE FONTS for YouTube/Reel impact - slightly reduced for better fit
    font_main = _load_font(75)
    font_sub = _load_font(48)
    font_cta = _load_font(38)

    overlay = (text_overlay or "").strip().replace("\n", " ")
    if len(overlay) > 110: overlay = overlay[:107] + "..."
    # Wider wrap for impact - reduced to 18 to avoid edge cropping
    text_lines = textwrap.wrap(overlay.upper(), width=18) if overlay else []

    # Cinematic vignette mask
    vignette = Image.new("L", (W, H), 255)
    v_draw = ImageDraw.Draw(vignette)
    for i in range(550):
        alpha = int(255 * (i / 550)**1.3)
        v_draw.ellipse([i-60, i-60, W-i+60, H-i+60], outline=255-alpha)
    vignette = vignette.filter(ImageFilter.GaussianBlur(radius=60))

    def _compose_frame(t: float) -> np.ndarray:
        # 1. Background
        bg = base.copy()
        bg_scale = W / bg.width
        bg = bg.resize((W, int(bg.height * bg_scale)), Image.Resampling.LANCZOS)
        bg = bg.crop((0, (bg.height - H) // 2, W, (bg.height + H) // 2))
        bg = bg.filter(ImageFilter.GaussianBlur(radius=70))
        
        # 2. Main Image: Cinematic Drift
        zoom = 1.02 + 0.12 * (t / duration_s)
        fg_w, fg_h = 1080, 1350
        fg = base.copy()
        f_scale = fg_w / fg.width
        fg = fg.resize((int(fg.width * f_scale * zoom), int(fg.height * f_scale * zoom)), Image.Resampling.LANCZOS)
        
        drift_x = int(20 * np.sin(t * 0.4))
        l, top = (fg.width - fg_w) // 2 + drift_x, (fg.height - fg_h) // 2
        fg = fg.crop((l, top, l + fg_w, top + fg_h))
        
        y_offset = (H - fg_h) // 2
        bg.paste(fg, (0, y_offset))
        
        # 3. Grade
        black = Image.new("RGB", (W, H), (5, 8, 12))
        bg = Image.composite(bg, black, vignette)
        
        # 4. Light Atmosphere & Pattern Interrupt (3s Flash)
        leak = Image.new("RGBA", (W, H), (0,0,0,0))
        ldraw = ImageDraw.Draw(leak)
        pulse = 0.5 + 0.5 * np.sin(t * 0.7)
        
        # Standard ambient leak
        ldraw.ellipse([-300, -300, 700, 700], fill=(255, 230, 200, int(40 * pulse)))
        
        # --- PATTERN INTERRUPT AT 3 SECONDS ---
        # A quick high-contrast flash to reset viewer attention
        if 3.0 <= t <= 3.3:
            flash_intensity = int(100 * np.sin((t - 3.0) * np.pi / 0.3))
            ldraw.rectangle([0, 0, W, H], fill=(255, 255, 255, flash_intensity))
            
        bg.paste(leak, (0,0), leak)

        # 5. Animated Massive Text
        if text_lines:
            draw = ImageDraw.Draw(bg)
            line_height = 120
            # Centered layout: start y based on total height of block
            total_text_h = len(text_lines) * line_height
            start_y = (H - total_text_h) // 2
            
            for i, line in enumerate(text_lines):
                line_start = 0.5 + i * 0.4
                line_alpha = max(0, min(1, (t - line_start) / 0.7))
                if line_alpha <= 0: continue
                
                current_font = font_main
                lw = draw.textlength(line, font=current_font)
                
                lx, ly = (W - lw) // 2, start_y + i * line_height
                
                # High-contrast backing plate - now more transparent (120 alpha)
                plate_pad = 40
                plate = Image.new("RGBA", (int(lw + plate_pad*2), int(line_height - 20)), (0, 0, 0, int(120 * line_alpha)))
                bg.paste(plate, (int(lx - plate_pad), int(ly)), plate)
                
                draw.text((lx, ly), line, font=current_font, fill=(255, 255, 255, int(255 * line_alpha)))
            
        # 6. Footer
        footer_alpha = max(0, min(1, (t - (duration_s * 0.7)) / 0.8))
        if footer_alpha > 0:
            draw = ImageDraw.Draw(bg)
            if not is_custom_brand:
                footer_text = f"\"{BOOK_TITLE.upper()}\""
                author_text = f"by {BOOK_AUTHOR}"
                draw.text((W//2, H - 280), footer_text, font=font_sub, fill=(224, 205, 156, int(255 * footer_alpha)), anchor="mm")
                draw.text((W//2, H - 210), author_text, font=font_cta, fill=(200, 200, 200, int(200 * footer_alpha)), anchor="mm")
            
            pill_w, pill_h = 400, 90
            px, py = (W - pill_w) // 2, H - 150
            pill = Image.new("RGBA", (pill_w, pill_h), (0, 0, 0, 0))
            pdraw = ImageDraw.Draw(pill)
            pdraw.rounded_rectangle((0, 0, pill_w, pill_h), radius=45, fill=(224, 205, 156, int(200 * footer_alpha)))
            bg.paste(pill, (px, py), pill)
            draw.text((W//2, H - 105), "LINK IN BIO", font=font_cta, fill=(15, 24, 36, int(255 * footer_alpha)), anchor="mm")

        return np.array(bg)

    if VideoClip is None or AudioFileClip is None:
        raise RuntimeError("MoviePy components not loaded correctly. Video generation failed.")

    clip = VideoClip(_compose_frame, duration=duration_s)
    
    if audio_file and os.path.exists(audio_file) and os.path.getsize(audio_file) > 1000:
        try:
            audio = AudioFileClip(audio_file)
            if audio.duration > duration_s:
                start = random.uniform(0, audio.duration - duration_s)
                audio = audio.subclip(start, start + duration_s)
            else:
                audio = audio.set_duration(duration_s)
            
            try:
                if hasattr(audio, 'audio_fadeout'): 
                    audio = audio.audio_fadeout(1.5) # type: ignore
                else:
                    from moviepy.audio.fx.all import audio_fadeout # type: ignore
                    audio = audio_fadeout(audio, 1.5) # type: ignore
            except Exception: pass
            
            clip = clip.set_audio(audio)
            print(f"✓ Audio attached to Reel.")
        except Exception as e:
            print(f"⚠ Audio attachment error: {e}")

    clip.write_videofile(
        output_path,
        fps=fps,
        codec="libx264",
        audio=True,
        audio_codec="aac",
        temp_audiofile='temp-audio.m4a',
        remove_temp=True,
        logger=None
    )
    
    return output_path, audio_title


def apply_logo_watermark(image_path: str, logo_path: str = "wp logo.png") -> str:
    """
    Apply a small bottom-right logo watermark to an image for brand consistency.

    Auto-selects the logo variant based on the image's background brightness
    at the placement region: dark background → white logo, light background → dark logo.
    Falls back to the requested logo_path if the alternate variant is missing.
    Only affects main bot assets; Wilma workflow does not call this.
    """
    try:
        from PIL import Image
    except Exception as e:
        print(f"Logo watermark skipped (missing PIL): {e}")
        return image_path

    try:
        base = Image.open(image_path).convert("RGBA")

        # ── Auto-select logo variant based on background brightness ──
        # Sample the bottom-right region where the logo will be placed.
        gray = np.array(base.convert("L"))
        h, w = gray.shape
        br_y1 = max(0, int(h * 0.80))
        br_y2 = max(1, h - 10)
        br_x1 = max(0, int(w * 0.76))
        br_x2 = max(1, w - 10)
        if br_y2 > br_y1 and br_x2 > br_x1:
            bg_brightness = gray[br_y1:br_y2, br_x1:br_x2].mean()
        else:
            bg_brightness = gray.mean()

        # Dark background → prefer white logo; light background → prefer dark logo.
        # Threshold of 115 gives safe margin on both sides (mid-gray ≈ 128).
        if bg_brightness < 115:
            white_logo = "wp_logo_white.png"
            if os.path.exists(white_logo) and white_logo != logo_path:
                logo_path = white_logo

        if not os.path.exists(logo_path):
            print(f"Logo watermark skipped: {logo_path} not found")
            return image_path

        logo = Image.open(logo_path).convert("RGBA")

        # Scale logo to ~160px wide
        logo_w = 160
        logo_h = int(logo.height * logo_w / logo.width)
        logo = logo.resize((logo_w, logo_h), Image.Resampling.LANCZOS)

        padding = 30
        x = base.width - logo_w - padding
        y = base.height - logo_h - padding

        base.paste(logo, (x, y), logo)

        # Save back as JPEG while preserving original background
        out = base.convert("RGB")
        out.save(image_path, format="JPEG", quality=95, optimize=True)
        return image_path
    except Exception as e:
        print(f"Logo watermark failed: {e}")
        return image_path


def _check_horde_health() -> bool:
    """Quick check whether the AI Horde is reachable and accepting requests.
    Returns True if the horde appears healthy, False otherwise.
    """
    try:
        r = requests.get("https://aihorde.net/api/v2/status/heartbeat", timeout=10)
        if r.status_code == 200:
            return True
        print(f"  AI Horde heartbeat returned status {r.status_code} — horde may be degraded.")
        return False
    except Exception as e:
        print(f"  AI Horde heartbeat failed: {e} — horde may be offline.")
        return False


def _get_horde_kudos() -> Optional[float]:
    """Query the AI Horde account kudos balance.

    Kudos determine queue priority: a healthy balance means faster fulfilment,
    while a low/negative balance gets the account throttled and deprioritized.
    Returns the balance, or None if it could not be determined.
    """
    api_key = os.environ.get("AI_HORDE_API_KEY", "")
    if not api_key:
        return None
    try:
        r = requests.get(
            "https://aihorde.net/api/v2/find_user",
            headers={"apikey": api_key},
            timeout=15,
        )
        if r.status_code != 200:
            return None
        return float(r.json().get("kudos", 0.0))
    except Exception:
        return None


def _log_horde_kudos(context: str = "") -> Optional[float]:
    """Log the current kudos balance so queue waits are explainable."""
    kudos = _get_horde_kudos()
    if kudos is None:
        print(f"  AI Horde kudos: unavailable{(' (' + context + ')') if context else ''}")
        return None
    label = f" ({context})" if context else ""
    if kudos < 100:
        print(f"  ⚠ AI Horde kudos LOW: {kudos:.0f}{label} — requests will be deprioritized.")
    else:
        print(f"  AI Horde kudos: {kudos:.0f}{label}")
    return kudos


def _get_available_horde_text_models() -> list[str]:
    api_key = os.environ.get("AI_HORDE_API_KEY", "0000000000")
    url = "https://aihorde.net/api/v2/status/models?type=text"
    headers = {"apikey": api_key}
    try:
        r = requests.get(url, headers=headers, timeout=30)
        if r.status_code != 200:
            return []
        data = r.json()
        models = [m.get("name") for m in data if m.get("name")]
        if models:
            print(f"  AI Horde text models detected: {len(models)} available")
        return models
    except Exception as e:
        print(f"  AI Horde text model discovery failed: {e}")
        return []


class _HordeTextRetryable(Exception):
    """Raised when a text generation failure is worth retrying (congestion,
    timeout, transient network/5xx). Non-retryable failures return "" instead."""


def _generate_text_ai_horde_once(prompt: str, system_prompt: str = "", max_tokens: int = 512) -> str:
    """Single AI Horde text generation attempt.

    Returns the generated text, or "" for a NON-retryable failure (403,
    no models, horde unhealthy). Raises _HordeTextRetryable for failures
    that a later attempt could plausibly succeed at (queue timeout, 5xx,
    transient network errors, empty completion).
    """
    # Pre-check: is the horde even reachable?
    if not _check_horde_health():
        print("  AI Horde health check failed. Skipping AI Horde text generation.")
        return ""

    full_prompt = f"### Instruction:\n{system_prompt}\n\n### Input:\n{prompt}\n\n### Response:\n"
    available_text_models = _get_available_horde_text_models()
    if not available_text_models:
        print("  No AI Horde text models available.")
        return ""

    preferred_prefixes = [
        "aphrodite/TheDrummer/",
        "koboldcpp/",
        "coder3101/",
        "aphrodite/SicariusSicariiStuff/",
    ]
    preferred_models = []
    remaining_models = list(available_text_models)
    for prefix in preferred_prefixes:
        for m in available_text_models:
            if m.startswith(prefix) and m in remaining_models:
                preferred_models.append(m)
                remaining_models.remove(m)
    preferred_models.extend(remaining_models)
    payload = {
        "prompt": full_prompt,
        "params": {"n": 1, "max_context_length": 4096, "max_length": max_tokens, "rep_pen": 1.1, "temperature": 0.75, "top_p": 0.9},
        "models": preferred_models[:10],
    }
    headers = {"apikey": os.environ.get("AI_HORDE_API_KEY", "0000000000"), "Content-Type": "application/json"}
    submit_url = "https://aihorde.net/api/v2/generate/text/async"
    try:
        r = requests.post(submit_url, headers=headers, json=payload, timeout=90)
        if r.status_code == 403:
            print("  AI Horde text 403. Skipping text generation.")
            return ""
        r.raise_for_status()
        job_id = r.json().get("id")
        if not job_id:
            raise _HordeTextRetryable("AI Horde text-gen did not return a job ID")
        status_url = f"https://aihorde.net/api/v2/generate/text/status/{job_id}"
        _text_api_key = os.environ.get("AI_HORDE_API_KEY", "0000000000")
        for _ in range(36):
            time.sleep(5)
            res = requests.get(status_url, timeout=30)
            data = res.json()
            if data.get("done"):
                generations = data.get("generations", [])
                if generations:
                    text = generations[0].get("text", "").strip()
                    if not text:
                        raise _HordeTextRetryable("AI Horde text-gen returned empty completion")
                    return text
                raise _HordeTextRetryable("AI Horde text-gen returned 'done' but no content")
            # Low-priority bail: long estimated wait on the first poll -> cancel
            # (refund) and return "" (non-retryable) so the caller falls back.
            if _ == 0:
                wt = data.get("wait_time")
                if isinstance(wt, (int, float)) and wt > HORDE_MAX_WAIT_S:
                    print(f"  ⚠ Horde text queue wait ~{wt}s > {HORDE_MAX_WAIT_S}s (low priority). "
                          f"Cancelling and using fallback.")
                    _cancel_horde_request(status_url, _text_api_key)
                    return ""
            if _ % 6 == 0:
                print(f"  AI Horde (Text) status: {data.get('queue_position', 'unknown')} in queue...")
        # Queue did not drain: cancel (refund) and fall back without resubmitting.
        _cancel_horde_request(status_url, _text_api_key)
        print("  ⚠ AI Horde text timed out (queue did not drain). Cancelling and using fallback.")
        return ""
    except requests.exceptions.HTTPError as e:
        status_ = e.response.status_code if e.response else 0
        if status_ == 403:
            print("  AI Horde text 403 after submit. Skipping text generation.")
            return ""
        # 5xx and other HTTP errors are worth retrying; 4xx (except 403) are not.
        if 500 <= status_ < 600:
            raise _HordeTextRetryable(f"AI Horde text HTTP {status_}")
        print(f"  AI Horde text generation failed: {e}")
        return ""
    except _HordeTextRetryable:
        raise
    except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
        raise _HordeTextRetryable(f"AI Horde text network error: {e}")
    except Exception as e:
        print(f"  AI Horde text generation failed: {e}.")
        return ""


def _generate_text_ai_horde(
    prompt: str,
    system_prompt: str = "",
    max_tokens: int = 512,
    max_attempts: int = 3,
) -> str:
    """Generate text via AI Horde with exponential backoff on retryable failures.

    Retryable failures (queue timeout, 5xx, transient network, empty output)
    are retried up to `max_attempts` times with 30s, 60s, ... backoff so a
    congested queue has time to drain. Non-retryable failures (403, no models,
    unhealthy horde) return "" immediately without wasting attempts.

    Returns the generated text, or "" if every attempt failed. Callers
    (including Brand Guardian's recovery chain) treat "" as "generation
    unavailable" and fall through to their own fallbacks.
    """
    backoff_seconds = 30
    for attempt in range(1, max_attempts + 1):
        try:
            text = _generate_text_ai_horde_once(prompt, system_prompt=system_prompt, max_tokens=max_tokens)
            if text:
                return text
            # "" means non-retryable — do not burn further attempts.
            return ""
        except _HordeTextRetryable as e:
            if attempt >= max_attempts:
                print(f"  ⚠ AI Horde text generation failed after {max_attempts} attempts: {e}")
                return ""
            print(f"  ⚠ AI Horde text attempt {attempt}/{max_attempts} failed ({e}); "
                  f"retrying in {backoff_seconds}s...")
            time.sleep(backoff_seconds)
            backoff_seconds *= 2
    return ""


def main():
    parser = argparse.ArgumentParser(description="ig-autobot Creator")
    parser.add_argument("--platform", type=str, default="instagram", 
                      choices=["instagram", "linkedin", "pinterest", "youtube", "threads", "bluesky"],
                      help="Target platform for single-post mode")
    parser.add_argument("--mode", type=str, default="single", choices=["single", "generate_all"],
                      help="Mode: single (legacy) or generate_all (unified content creation)")
    args = parser.parse_args()
    
    if args.mode == "generate_all":
        platforms = ["instagram", "linkedin", "pinterest", "youtube", "threads", "bluesky"]
        print(f"🚀 UNIFIED GENERATION MODE: Creating daily assets for {len(platforms)} platforms.")
    else:
        platforms = [args.platform]

    pdf_file_path = os.environ.get("PDF_BOOK_FILENAME", "The-Nine-Stitches.pdf")
    print(f"Using PDF: {pdf_file_path}")
    
    book_raw_text = extract_text_from_pdf(pdf_file_path)
    book_context = book_raw_text[:MAX_BOOK_CONTEXT_CHARS] if book_raw_text else ""
    book_insights = extract_book_insights(book_raw_text) if book_raw_text else None

    all_posts = _read_posts()
    state = _read_state()
    
    # --- CHECK FOR AGENT-GENERATED PENDING BUNDLE ---
    agent_bundle = None
    if state.get("pending_bundle"):
        pb = state["pending_bundle"]
        pb_captions = pb.get("captions", {})
        pb_reflection = pb.get("master_reflection")
        if pb_captions and pb_reflection:
            agent_bundle = pb
            print(f"\n🤖 ADOPTING AGENT BUNDLE: post_id={pb.get('post_id')}")
            print(f"   Captions: {list(pb_captions.keys())}")
            # Remove from pending — we'll process it now
            state.pop("pending_bundle", None)
            _write_state(state)
    
    # --- CONTENT QUEUE LOGIC ---
    # Main now runs daily like Wilma: one fresh bundle per day, published the
    # same day. The old 3-bundle buffer was designed for a 4x/week generator
    # feeding a daily publisher, which left stale bundles in the queue.
    target_buffer = 1
    current_buffer = len(state.get("content_queue", []))

    if args.mode == "generate_all":
        if not agent_bundle:
            if current_buffer >= target_buffer:
                print(f"✅ Content buffer is full ({current_buffer}/{target_buffer}). Nothing to generate.")
                return
            to_generate = target_buffer - current_buffer
        else:
            # Agent bundle adopted — always generate (it's a fresh bundle)
            to_generate = 1
        print(f"🔢 Buffer: {current_buffer}/{target_buffer}. Generating {to_generate} bundle(s)...")
    else:
        # Single mode: we just generate one and don't touch the queue (Legacy support)
        to_generate = 1

    generated = 0
    while generated < to_generate:
        print(f"\n📦 GENERATING BUNDLE {generated + 1}/{to_generate}...")
        
        # --- ADOPT AGENT BUNDLE or SELECT POST ---
        if agent_bundle:
            # Agent bundle: use pre-generated content
            post_id = agent_bundle.get("post_id")
            post = agent_bundle.get("post", {"title": "Agent-generated", "pillar": agent_bundle.get("pillar", "quote"), "topic": agent_bundle.get("topic", "")})
            timestamp = agent_bundle.get("timestamp", datetime.now().strftime("%Y%m%d_%H%M%S"))
            bundle_image = agent_bundle.get("image", f"images/post_{timestamp}.jpg")
            bundle_image_clean = agent_bundle.get("image_clean", f"images/post_{timestamp}_clean.jpg")
            bundle_reel = agent_bundle.get("reel", f"reels/reel_{timestamp}.mp4")
            bundle_story = agent_bundle.get("story", f"images/story_{timestamp}.jpg")
            
            pending = {
                "post_id": post_id,
                "timestamp": timestamp,
                "post": post,
                "platforms": platforms,
                "image": bundle_image,
                "image_clean": bundle_image_clean,
                "reel": bundle_reel,
                "story": bundle_story,
                "carousel": agent_bundle.get("carousel", []),
                "master_reflection": agent_bundle.get("master_reflection", ""),
                "captions": agent_bundle.get("captions", {}),
                "image_prompt": agent_bundle.get("image_prompt", ""),
            }
            print(f"  🤖 Adopted agent bundle: post_id={post_id}")
        else:
            # Monolithic path: select a post and generate everything
            primary_platform = "instagram"
            platform_used_ids = set(state.get("used_ids", {}).get(primary_platform, []))
            available_posts = [p for p in all_posts if p.get("id") not in platform_used_ids]
            if not available_posts:
                print("Queue empty. Generating new batch...")
                new_posts = _generate_new_posts()
                max_id = max((post.get("id", 0) for post in all_posts), default=0)
                for j, post_item in enumerate(new_posts):
                    post_item["id"] = max_id + j + 1
                    all_posts.append(post_item)
                _write_posts(all_posts)
                available_posts = new_posts

            post = _weighted_post_choice(available_posts, state, platform=primary_platform)
            post_id = post.get("id")
            # Derive a distinct pillar-aware prompt before anything is built
            # from this post (image, reel, story, captions all use these fields).
            post = _refresh_fallback_post(post, post_id)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            print(f"Selected post {post_id}: {post.get('title', 'Untitled')}")

            # Unique paths for this specific bundle
            bundle_image = f"images/post_{timestamp}.jpg"
            bundle_image_clean = f"images/post_{timestamp}_clean.jpg"
            bundle_reel = f"reels/reel_{timestamp}.mp4"
            bundle_story = f"images/story_{timestamp}.jpg"

            pending = {
                "post_id": post_id,
                "timestamp": timestamp,
                "post": post,
                "platforms": platforms,
                "image": bundle_image,
                "image_clean": bundle_image_clean,
                "reel": bundle_reel,
                "story": bundle_story,
                "carousel": [],
                "master_reflection": None,
                "captions": {},
            }

        # --- 1. MEDIA GENERATION (step-by-step with progress save) ---
        try:
            # Generate Master Image (CLEAN)
            raw_path = None
            import concurrent.futures as _cf
            image_prompt = pending.get("image_prompt") or post.get("image_prompt", "")
            try:
                with _cf.ThreadPoolExecutor(max_workers=1) as _exec:
                    _fut = _exec.submit(generate_image, image_prompt)
                    raw_path = _fut.result(timeout=1800)
            except _cf.TimeoutError:
                print("  ⚠ Master image generation timed out after 300s, skipping image for this bundle.")
                raw_path = None
            except Exception as _img_e:
                print(f"  ⚠ Master image generation failed: {_img_e}")
                raw_path = None

            if raw_path:
                _write_output_jpg(raw_path, bundle_image)
                print(f"✓ Master image generated: {bundle_image}")

                # Save a clean (pre-branding) copy. Platform brand scripts
                # (brand_linkedin_image.py, etc.) copy from this clean source
                # and apply branding themselves — prevents double-branding when
                # bot.py has already applied overlay+logo in-place below.
                shutil.copy(bundle_image, bundle_image_clean)
                print(f"✓ Clean source saved: {bundle_image_clean}")
            else:
                print("⚠ Proceeding without master image for this bundle.")
            _save_pending(state, pending)

            # --- MASTER REFLECTION (agent bundle already has one) ---
            if agent_bundle and pending.get("master_reflection"):
                master_reflection = pending["master_reflection"]
                print("  🤖 Master Reflection from agent bundle")
            else:
                print("Generating Master Reflection (AI Horde)...")
                master_system = f"""You are the 'Professional Failure Expert' persona for {BOOK_AUTHOR}. Write a deep, witty, and cynical reflection on the topic below. No length limit. Sound like a smart friend.

Style rules:
- If the content naturally connects to {BOOK_TITLE}, plant a subtle nod — never a hard sales pitch.
- Let ideas breathe. Do not summarize or truncate; the platform editor handles length later.
"""
                master_reflection = _generate_text_ai_horde(post["caption_prompt"], system_prompt=master_system)
                # Cloudflare fallback when AI Horde is down
                if not master_reflection:
                    try:
                        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))
                        import cloudflare_captions as _orc  # type: ignore[import-not-found]
                        if _orc.configured():
                            master_reflection = _orc.generate_text(post["caption_prompt"], system_prompt=master_system, max_tokens=512)
                            if master_reflection:
                                print("  ✓ Master Reflection from Cloudflare")
                    except Exception as _orc_e:
                        print(f"  ⚠ Cloudflare fallback failed: {_orc_e}")
                # Deterministic fallback
                if not master_reflection:
                    master_reflection = (
                        f"In a world obsessed with optimization, the art of kintsugi reminds us that "
                        f"breakage and repair are part of history — not something to hide. The golden "
                        f"seams are the story. {post.get('title', '')} is not a problem to solve but a "
                        f"tension to inhabit. The algorithms want us smooth. Wabi-sabi says the crack "
                        f"is where the light gets in."
                    )
                    print("  ✓ Master Reflection from deterministic fallback")
                pending["master_reflection"] = master_reflection
                _save_pending(state, pending)
                print(f"✓ Master Reflection acquired.")

            # --- CONTENT GATE checkpoint 1: validate the source ---
            # A contaminated master_reflection can never produce clean
            # captions — bundles 320 and 322 both shipped the agent's own
            # reasoning as the reflection, and every downstream asset (reel
            # overlay, captions) was built from that garbage. Reject and
            # recover: strip the process noise first, then rebuild the
            # reflection deterministically from the title/topic. Only a source
            # that still fails is rejected: no reel, no captions, no queue
            # entry.
            try:
                sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))
                from brand_guardian import (  # type: ignore[import-not-found]
                    judge_source,
                    strip_process_notes,
                    deterministic_reflection,
                )
                _src_ok, _src_reason = judge_source(master_reflection)
                if not _src_ok:
                    print(f"  ✗ CONTENT GATE: master_reflection rejected — {_src_reason}")
                    cleaned = strip_process_notes(master_reflection)
                    if cleaned and cleaned != master_reflection:
                        master_reflection = cleaned
                        pending["master_reflection"] = master_reflection
                        _save_pending(state, pending)
                        _src_ok, _src_reason = judge_source(master_reflection)
                        print(f"  ⚖️ Content gate: clean source retry — {_src_reason}")
                    if not _src_ok:
                        master_reflection = deterministic_reflection(
                            post.get("title") or post.get("topic"),
                            post.get("topic"),
                        )
                        pending["master_reflection"] = master_reflection
                        _save_pending(state, pending)
                        _src_ok, _src_reason = judge_source(master_reflection)
                        print(f"  ⚖️ Content gate: deterministic fallback — {_src_reason}")
                    if not _src_ok:
                        print("  ✗ Aborting this bundle: nothing is built from a contaminated source.")
                        state.pop("pending_bundle", None)
                        _write_state(state)
                        break
                print("  ⚖️ Content gate: master_reflection PASS")
            except Exception as _gate_e:
                # Gate unavailable is not a green light — but it is also not a
                # reason to lose the bundle. Log loudly and proceed; the
                # publish-time gate (checkpoint 2) will judge the captions.
                print(f"  ⚠ Content gate checkpoint 1 unavailable ({_gate_e}) — proceeding")

            # Generate Master Reel Hook from the Master Reflection
            media_hook = extract_hook_text(_ai_verify_caption(master_reflection, "instagram", 100))
            
            # --- REEL (rotating templates via scripts/generate_reel.py) ---
            # Rotates: hook_blast → cinematic_quote → word_ripple → ...
            # MoviePy fallback if ffmpeg script unavailable/fails.
            #
            # The rotation is seeded from post_id, not from reel_rotation.json.
            # That file is gitignored, so the counter reset to 0 on every CI run
            # and the "rotation" always picked hook_blast. post_id is unique per
            # bundle, travels with it, and needs no persisted state — so the same
            # bundle always renders the same template, reproducibly.
            _reel_templates = ["hook_blast", "cinematic_quote", "word_ripple"]
            _reel_post_id = pending.get("post_id") or 0
            _reel_index = int(_reel_post_id) % len(_reel_templates)
            _reel_template = _reel_templates[_reel_index]
            print(f"Generating Reel ({_reel_template}, seed={_reel_post_id})...")
            sys.stdout.flush()
            _reel_ok = _generate_reel_via_ffmpeg(
                bundle_image, bundle_reel, _reel_template, pending.get("post_id")
            )
            if not _reel_ok:
                print("  ffmpeg reel failed, falling back to MoviePy...")
                generate_reel(bundle_image, media_hook, bundle_reel, duration_s=6.0)
            print(f"✓ Reel generated: {bundle_reel}")

            print("Generating Story Image...")

            # --- STATIC OVERLAY (Finalizes the static bundle_image) ---
            # NOTE: Platform workflows now own branding via dedicated
            # brand_*_image.py steps. Keep this here as a fallback so
            # locally-generated bundles are still branded, but the CI
            # branding steps will apply their own branding on top.
            # (CI steps copy the source fresh, so no double-brand occurs.)
            print("Adding static text overlay to master image...")
            add_static_text_overlay(bundle_image, media_hook)
            print(f"✓ Final static asset prepared.")

            # --- LOGO WATERMARK (Main bot only; Wilma never reaches here) ---
            apply_logo_watermark(bundle_image)
            print(f"✓ Logo watermark applied.")

            # --- LINKEDIN CAROUSEL REMOVED: now handled by separate workflow ---
            bundle_carousel = []
            pending["carousel"] = bundle_carousel
            _save_pending(state, pending)

        except Exception as e:
            print(f"❌ Media generation failed: {e}. Progress saved, will resume next run.")
            _save_pending(state, pending)
            return  # Exit cleanly — main bot platforms need image/video

        # --- 2. GENERATE PLATFORM-SPECIFIC CAPTIONS ---
        if agent_bundle and pending.get("captions"):
            # Agent bundles carry captions generated upstream. They used to be
            # published verbatim, which shipped model process-notes as copy.
            # Sanitize each one so the bundle path is as safe as the
            # AI-Horde/Cloudflare path.
            bundle_captions = {}
            for p, cap in pending["captions"].items():
                fixed = sanitize_agent_caption(cap, p)
                if fixed != cap:
                    print(f"  🧹 [{p}] sanitized agent caption: {len(cap)} -> {len(fixed)} chars")
                if not fixed:
                    # The agent's output was reasoning, not copy. Fall back to
                    # the deterministic editor so the platform still gets a
                    # real caption instead of an empty one.
                    print(f"  ⚠ [{p}] agent caption rejected — using deterministic editor")
                    fixed = _build_deterministic_caption(
                        pending.get("post", {}),
                        pending.get("master_reflection") or "",
                        p, state, platforms,
                    )
                bundle_captions[p] = clean_caption_formatting(fixed)
            pending["captions"] = bundle_captions
            _save_pending(state, pending)
            print("  🤖 Captions from agent bundle (sanitized, skipping AI Horde)")
        else:
            bundle_captions = {}
            for p in platforms:
                print(f"  Tailoring for {p.upper()}...")
                final_cap = _build_deterministic_caption(
                    post, master_reflection or "", p, state, platforms
                )
                if not final_cap:
                    raise ValueError(f"Deterministic caption failed for {p}")

                # Hard length enforcement. The per-platform limit is a hard
                # platform constraint, not a target: Pinterest shipped at
                # 1757/500 and Bluesky at 701/300 because nothing checked the
                # final assembled length (body + CTA + hashtags).
                #
                # Strategy: split off the trailing CTA/hashtag block, then
                # trim the *body* from the end at a sentence/line boundary
                # so the CTA and hashtags always survive intact.
                _limit = _PLATFORM_CHAR_LIMITS.get(p.lower())
                if _limit and len(final_cap) > _limit:
                    _sep = "\n\n" if "\n\n" in final_cap else "\n"
                    _parts = final_cap.split(_sep)
                    _tail = _parts.pop() if len(_parts) > 1 else ""
                    _body = _sep.join(_parts).strip()
                    _tail_len = len(_tail) + (len(_sep) if _tail else 0)
                    _budget = max(60, _limit - _tail_len)

                    if len(_body) > _budget:
                        _cut = _body[:_budget]
                        for _punct in (". ", "? ", "! ", "\n"):
                            _idx = _cut.rfind(_punct)
                            if _idx > _budget * 0.5:
                                _cut = _cut[: _idx + 1]
                                break
                        else:
                            _cut = _cut.rsplit(" ", 1)[0]
                        _body = _cut.strip()

                    final_cap = (_sep.join([_body, _tail]) if _tail else _body).strip()
                    if len(final_cap) > _limit:
                        final_cap = final_cap[: _limit - 3].rsplit(" ", 1)[0].strip() + "..."
                    print(f"  ⚠ [{p}] trimmed to {len(final_cap)} (limit {_limit})")

                bundle_captions[p] = clean_caption_formatting(final_cap)
                pending["captions"][p] = bundle_captions[p]
                _save_pending(state, pending)
                print(f"  ✓ Caption for {p}: {len(final_cap)} chars")

        # --- 3. ADD TO QUEUE ---
        # Carry the bundle's content metadata, not just its media paths.
        # Without topic/title/pillar/master_reflection the queue entry is a
        # shell: the reel generator falls back to a placeholder ("Bundle N"),
        # the deterministic caption editor has no body to work from, and a
        # later repost cannot rebuild the copy. Bundle 319 shipped a 186-char
        # LinkedIn caption for exactly this reason.
        new_bundle = {
            "post_id": post_id,
            "timestamp": timestamp,
            # Topic persistence: read the title first. The orchestrator's post
            # dict carries the short title ("The Cost of Always Being
            # Reachable") but never a "topic" key — reading post["topic"]
            # silently produced "" for every agent bundle, which blanked
            # posted_bundle_content.topic, blinded _recent_topics()' dedup,
            # and made the stub pool re-pick the same topic (321 → 322 both
            # "The Cost of Always Being Reachable"). The title is also what
            # the reel displays (topic.upper()[:30]) and what the dedup guard
            # compares, so title-first keeps all three consumers consistent
            # with the 312/313/319 backfill convention.
            "topic": (post or {}).get("title") or (post or {}).get("topic") or pending.get("topic") or "",
            "title": (post or {}).get("title") or "",
            "pillar": (post or {}).get("pillar") or "",
            "master_reflection": pending.get("master_reflection") or "",
            "post": post,
            "image": bundle_image,
            "image_clean": bundle_image_clean,
            "reel": bundle_reel,
            "story": bundle_story,
            "carousel": bundle_carousel,
            "captions": bundle_captions,
            "platforms_posted": []
        }
        
        if args.mode == "generate_all":
            state["content_queue"].append(new_bundle)
            # Mark post_id as used for THIS platform's selection logic
            for p in platforms:
                if post_id not in state["used_ids"][p]:
                    state["used_ids"][p].append(post_id)
            
            state["last_pillar"] = str(post.get("pillar", "micro_philosophy")).strip()
            _write_state(state) # Save after each bundle to prevent data loss on crash
            
            # Clear pending on success
            state.pop("pending_bundle", None)
            _write_state(state)
            
            print(f"✅ Bundle {post_id} added to queue. Queue size: {len(state['content_queue'])}")
            generated += 1
        else:
            # Legacy single mode: write files directly to root for immediate consumption
            shutil.copy(bundle_image, "output.jpg")
            shutil.copy(bundle_reel, "reel.mp4")
            shutil.copy(bundle_story, "story.jpg")
            with open("captions_bundle.json", "w", encoding="utf-8") as f:
                json.dump(bundle_captions, f, indent=2)
            # Create flags for single mode
            for p in platforms:
                with open(f"{p}_ready.flag", "w") as f: f.write(timestamp)
            print("✓ Single mode assets prepared in root.")
            return # Exit after one

    print(f"✓ Generation cycle complete. Current buffer: {len(state['content_queue'])} items.")


if __name__ == "__main__":
    main()
