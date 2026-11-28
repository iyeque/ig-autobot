#!/usr/bin/env python3
"""
Agent Orchestrator for ig-autobot.

Reads specialist agents from agents/ and uses their instructions as LLM context
to generate content bundles. Replaces the monolithic template-based generation
in bot.py with multi-agent orchestration.

Usage:
    python scripts/agent_orchestrator.py --brand main --dry-run
    python scripts/agent_orchestrator.py --brand wilma --day 12
    python scripts/agent_orchestrator.py --brand main --output state.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import textwrap
from datetime import datetime
from pathlib import Path
from typing import Any

# ── Paths ────────────────────────────────────────────────────────────────
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))  # so `import bot` works from scripts/
AGENTS_DIR = REPO / "agents"
FORWILMA_DIR = REPO / "forwilma"
STATE_PATH = REPO / "state.json"
WILMA_STATE_PATH = FORWILMA_DIR / "state.json"
SCHEDULE_PATH = FORWILMA_DIR / "schedule.json"
IMAGES_DIR = REPO / "images"
WILMA_IMAGES_DIR = FORWILMA_DIR / "images"

# ── Brand-specific constants ─────────────────────────────────────────────
BRAND = {
    "main": {
        "name": "WP WIGMAN",
        "book_title": "The Nine Stitches",
        "book_author": "M.W.E. WIGMAN",
        "hashtag": "#TheNineStitches",
        "persona": "Professional Failure Expert",
        "state_path": STATE_PATH,
        "images_dir": IMAGES_DIR,
        "platforms": ["instagram", "linkedin", "pinterest", "youtube", "threads", "bluesky"],
    },
    "wilma": {
        "name": "DigitalGuard",
        "book_title": "",
        "book_author": "",
        "hashtag": "#DigitalGuard",
        "persona": "Digital wellness guide for families",
        "state_path": WILMA_STATE_PATH,
        "images_dir": WILMA_IMAGES_DIR,
        "platforms": ["linkedin", "bluesky"],
    },
}


# ── Agent loading ────────────────────────────────────────────────────────
def load_agent(slug: str) -> dict | None:
    """Load one agent by slug from agents/ directory."""
    for path in AGENTS_DIR.rglob("*.md"):
        text = path.read_text(encoding="utf-8")
        if not text.startswith("---"):
            continue
        parts = text.split("---", 2)
        if len(parts) < 3:
            continue
        fm = {}
        for line in parts[1].splitlines():
            if ":" in line and not line.startswith((" ", "\t")):
                k, v = line.split(":", 1)
                fm[k.strip()] = v.strip().strip('"').strip("'")
        name = fm.get("name", "")
        agent_slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") if name else ""
        if agent_slug == slug:
            return {
                "slug": agent_slug,
                "name": name,
                "description": fm.get("description", ""),
                "vibe": fm.get("vibe", ""),
                "body": parts[2].lstrip("\n"),
            }
    return None


def load_all_agents() -> list[dict]:
    """Load all agent .md files."""
    agents = []
    for path in sorted(AGENTS_DIR.rglob("*.md")):
        text = path.read_text(encoding="utf-8")
        if not text.startswith("---"):
            continue
        parts = text.split("---", 2)
        if len(parts) < 3:
            continue
        fm = {}
        for line in parts[1].splitlines():
            if ":" in line and not line.startswith((" ", "\t")):
                k, v = line.split(":", 1)
                fm[k.strip()] = v.strip().strip('"').strip("'")
        name = fm.get("name", "")
        if not name:
            continue
        slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
        agents.append({
            "slug": slug,
            "name": name,
            "description": fm.get("description", ""),
            "vibe": fm.get("vibe", ""),
            "body": parts[2].lstrip("\n"),
        })
    return agents


# ── LLM helpers ──────────────────────────────────────────────────────────
def _load_env():
    """Load .env file if present."""
    env_path = REPO / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def llm_call(system_prompt: str, user_prompt: str, max_tokens: int = 500) -> str:
    """
    Call the LLM using AI Horde — reuses bot.py's _generate_text_ai_horde
    (proven payload format, model selection, 403/KudosUpfront handling).
    Falls back to empty string if no API key or call fails.
    """
    _load_env()
    api_key = os.environ.get("AI_HORDE_API_KEY", "")
    if not api_key:
        return ""  # No key — return empty for caller to handle

    # Import bot.py's proven implementation (repo root is on sys.path)
    import bot
    try:
        return bot._generate_text_ai_horde(
            user_prompt,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
        )
    except Exception as e:
        print(f"  ⚠ LLM call failed: {e}")
        return ""


# ── Content generation via agents ───────────────────────────────────────
_STUB_TOPICS = [
    {
        "pillar": "micro_philosophy",
        "title": "The Quiet Rebellion of Enough",
        "topic": "In a world that demands more — more speed, more output, more perfection — what if the most radical act is to stop?",
    },
    {
        "pillar": "systems_psychology",
        "title": "The Cost of Always Being Reachable",
        "topic": "We built a culture where replying instantly is a virtue. What does that availability cost us in attention, presence and depth?",
    },
    {
        "pillar": "nature_metaphor",
        "title": "What Winter Teaches About Fallow Seasons",
        "topic": "Nothing in nature blooms year-round. The fallow season is not failure — it is where the next growth is quietly assembled.",
    },
    {
        "pillar": "author_voice",
        "title": "On Finishing Things Badly",
        "topic": "A finished imperfect thing teaches more than a perfect unfinished one. On the discipline of shipping before you feel ready.",
    },
    {
        "pillar": "micro_philosophy",
        "title": "The Myth of the Perfect Moment",
        "topic": "Waiting for the right conditions is the most respectable form of avoidance. The moment is made, not found.",
    },
    {
        "pillar": "systems_psychology",
        "title": "Why We Mistake Motion for Progress",
        "topic": "Activity feels like achievement. On the difference between being busy and moving toward something that matters.",
    },
    {
        "pillar": "nature_metaphor",
        "title": "Rivers Do Not Rush Their Bends",
        "topic": "A river accepts every curve as part of its path. What if the detours we resent are the route itself?",
    },
    {
        "pillar": "author_voice",
        "title": "The Work You Do When Nobody Watches",
        "topic": "Consistency in obscurity is the real test. On the unglamorous practice that eventually becomes visible.",
    },
    {
        "pillar": "micro_philosophy",
        "title": "Enough Is a Decision, Not an Amount",
        "topic": "Enough is not a number you reach — it is a line you draw. On choosing sufficiency in a culture built on more.",
    },
    {
        "pillar": "systems_psychology",
        "title": "The Stories We Inherit About Work",
        "topic": "Most of our beliefs about effort were handed to us before we could question them. Which ones still deserve to be kept?",
    },
    {
        "pillar": "nature_metaphor",
        "title": "Trees Share What They Make",
        "topic": "Forests thrive through exchange, not accumulation. What would our work look like if we treated it the same way?",
    },
    {
        "pillar": "author_voice",
        "title": "Writing the Second Draft of Your Life",
        "topic": "The first draft is never the point. On the revision that happens after you know better.",
    },
    {
        "pillar": "systems_psychology",
        "title": "The Meeting That Should Have Been a Note",
        "topic": "Most decisions do not need a room. On the cost of gathering people to decide things already decided.",
    },
    {
        "pillar": "nature_metaphor",
        "title": "The Garden Does Not Grow Faster for Watching",
        "topic": "Attention is not a growth hormone. On the patience that real progress quietly requires.",
    },
    {
        "pillar": "author_voice",
        "title": "What You Stop Doing Is the Decision",
        "topic": "Strategy is mostly subtraction. On the things that had to end for anything to begin.",
    },
    {
        "pillar": "systems_psychology",
        "title": "The Notifications Were Never the Problem",
        "topic": "The phone was only ever the fastest answer to an older question. On what it was answering.",
    },
    {
        "pillar": "nature_metaphor",
        "title": "Stone Wears Away Water",
        "topic": "The soft thing outlasts the hard one. On persistence that looks like gentleness.",
    },
    {
        "pillar": "author_voice",
        "title": "The Unsent Draft",
        "topic": "Some of the most important things we write are the ones we never send. On restraint as its own act.",
    },
    {
        "pillar": "systems_psychology",
        "title": "You Do Not Have a Time Problem",
        "topic": "The calendar is honest about what you actually chose. On reading it back to yourself.",
    },
    {
        "pillar": "nature_metaphor",
        "title": "The River Cuts the Valley, Not the Day",
        "topic": "No single day decides anything. On the slow work that looks like nothing is happening.",
    },
    {
        "pillar": "author_voice",
        "title": "The Tool You Stop Noticing",
        "topic": "The best technology disappears into the task. On the tools that quietly took over your life.",
    },
    {
        "pillar": "systems_psychology",
        "title": "The Default Is the Decision",
        "topic": "You have already chosen most things — by never choosing. On making the invisible explicit.",
    },
    {
        "pillar": "author_voice",
        "title": "The Last Page of the First Draft",
        "topic": "Finishing badly is still finishing. On why the first draft deserves to exist.",
    },
]


def _recent_topics(brand: dict, limit: int = 12) -> list:
    """Collect recently published topic titles for a brand, newest first.

    Reads the brand's state.json and walks the sources a topic can survive in:
    active_bundle, content_queue, pending_bundle and posted_bundle_content.
    Returns [] when nothing is found, so callers can skip the history block.
    """
    import json
    from pathlib import Path

    state_path = Path(brand.get("state_path", "state.json"))
    if not state_path.exists():
        return []
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:
        return []

    found = []

    def _collect(bundle):
        if not isinstance(bundle, dict):
            return
        # Collect BOTH title and topic description. The dedup guards compare
        # candidate TITLES against this list, so a title-only entry is what
        # makes the comparison work — but older entries (and agent bundles)
        # may carry only one of the two, and appending both keeps every shape
        # covered.
        for key in ("title", "topic"):
            val = bundle.get(key)
            if isinstance(val, str) and val.strip() and val.strip().lower() not in (
                "none", "bundle", "unknown",
            ):
                found.append(val.strip())

    for key in ("active_bundle", "pending_bundle"):
        _collect(state.get(key))
    for b in (state.get("content_queue") or []):
        _collect(b)
    for b in (state.get("posted_bundle_content") or {}).values():
        _collect(b)

    # Dedupe while preserving order, newest first.
    # The sources above are walked oldest-first (posted_bundle_content is
    # insertion-ordered by post_id), so the raw list is oldest-first. Slicing
    # out[:limit] here returned the OLDEST topics and dropped the newest ones —
    # the exact repeats the guard exists to catch (bundles 332/333/334 all came
    # out as "Writing the Second Draft of Your Life"). Reverse first.
    seen, out = set(), []
    for t in reversed(found):
        low = t.lower()
        if low not in seen:
            seen.add(low)
            out.append(t)
    return out[:limit]


def generate_topic_with_content_creator(brand: dict, day: int | None = None, stub: bool = False) -> dict:
    """Use Content Creator agent to pick a fresh topic."""
    if stub:
        return {
            "pillar": "micro_philosophy",
            "title": "The Quiet Rebellion of Enough",
            "topic": "In a world that demands more — more speed, more output, more perfection — what if the most radical act is to stop?",
        }
    agent = load_agent("content-creator") or load_agent("marketing-content-creator")
    system = f"""You are a content strategist for {brand['name']}.
{agent['body'] if agent else ''}

Pick ONE specific, fresh topic for today's social media post.
The topic should be a single, specific idea — not broad.
Return ONLY a JSON object: {{"pillar": "...", "title": "...", "topic": "..."}}
Where pillar is one of: micro_philosophy, nature_metaphor, systems_psychology, author_voice, quote
and title is the post title (max 8 words) and topic is a one-sentence description."""

    # The agent has no memory of what has already been published. Without this
    # list it happily re-picks the same topic — bundle 313 came out as
    # "The Art of Starting Over", identical to the already-posted bundle 312.
    # Feed it the recent topics and reject anything too close.
    recent_topics = _recent_topics(brand)
    if recent_topics:
        history_block = (
            "\n\nTopics already published — do NOT reuse or closely repeat any of these:\n"
            + "\n".join(f"- {t}" for t in recent_topics)
            + "\nPick something clearly different from all of them."
        )
    else:
        history_block = ""
    user = (
        f"Generate a unique topic for day {day or 'today'}. "
        f"Avoid repeating common themes.{history_block}"
    )
    result = llm_call(system, user, max_tokens=256)
    try:
        data = json.loads(result)
    except Exception:
        data = None

    # Hard guard: a prompt hint is not enough. If the agent still returns a
    # topic that is already published, drop it and fall back to a stub topic so
    # the bundle is never a silent re-post of an earlier one.
    if isinstance(data, dict):
        title = str(data.get("title") or "").strip()
        if title and any(title.lower() == t.lower() for t in recent_topics):
            print(f"  ⚠ Agent repeated topic '{title}' — rejecting")
            data = None

    if isinstance(data, dict) and data.get("title"):
        return data

    # The stub must not itself be a repeat. The previous hardcoded stub was
    # "The Quiet Rebellion of Enough", so when the agent repeated that topic
    # and was rejected, the fallback re-introduced it and bundle 320 came out
    # identical to 319. Pick the first stub whose title is not already
    # published, and only fall back to the pool head if all of them are.
    print("  ⚠ Content Creator returned no usable topic — using stub")
    published = {t.lower() for t in recent_topics}
    for candidate in _STUB_TOPICS:
        if candidate["title"].lower() not in published:
            print(f"    → stub topic: {candidate['title']}")
            return dict(candidate)
    print("    → all stub topics already published; re-asking Content Creator")
    # The stub pool is finite (8 topics) while the bundle queue is not, so the
    # pool exhausts — 18 bundles have been posted. Reusing the pool head is
    # exactly what produced bundles 332/333/334, all "Writing the Second Draft
    # of Your Life". Re-ask the Content Creator with the published list spelled
    # out and demand a fresh topic; accept only a genuinely new one.
    retry = llm_call(
        system,
        (
            f"Generate a unique topic for day {day or 'today'}. "
            "Every one of these has ALREADY been published — pick something new:\n"
            + "\n".join(f"- {t}" for t in recent_topics)
            + "\nDo not reuse any of them. Return JSON "
            '{"title": ..., "topic": ..., "pillar": ...}.'
        ),
        max_tokens=256,
    )
    try:
        data = json.loads(retry)
    except Exception:
        data = None
    if isinstance(data, dict):
        title = str(data.get("title") or "").strip()
        if title and not any(title.lower() == t.lower() for t in recent_topics):
            print(f"    → fresh topic: {title}")
            return data
        if title:
            print(f"    ⚠ Content Creator again repeated '{title}' — rejecting")

    # Nothing left. Rotate the last pool entry with a distinct angle so the
    # bundle is never a byte-identical re-post of an earlier one.
    head = dict(_STUB_TOPICS[-1])
    head["title"] = f"{head['title']} — A Different Angle"
    print(f"    → no fresh topic available; using rotated stub: {head['title']}")
    return head


def generate_stub_caption(platform: str, topic: dict, master_reflection: str, brand: dict) -> str:
    """Generate a stub caption for dry-run testing (no LLM)."""
    title = topic.get("title", "")
    ref = (master_reflection or topic.get("topic", ""))[:150].strip()
    hashtag = brand["hashtag"]

    if platform == "linkedin":
        return (
            f"I used to think more was the answer — more effort, more polish, more output.\n\n"
            f"Then I learned about kintsugi: the Japanese art of repairing broken pottery with gold.\n\n"
            f"The break is not a flaw. It becomes the most valuable part.\n\n"
            f"{ref}\n\n"
            f"What if your cracks are not bugs to fix but features to frame?\n\n"
            f"{hashtag} #WabiSabi"
        )
    elif platform == "instagram":
        return (
            f"The gold repair lines tell the story.\n\n"
            f"{ref}\n\n"
            f"{hashtag} #TheNineStitches"
        )
    elif platform == "threads":
        return (
            f"The gold repair lines tell the story.\n\n"
            f"{ref}"
        )
    elif platform == "bluesky":
        return (
            f"The gold repair lines tell the story.\n\n"
            f"{ref}"
        )
    elif platform == "pinterest":
        return (
            f"The Japanese art of kintsugi: repairing broken pottery with gold. "
            f"The break becomes the most valuable part.\n\n"
            f"{hashtag}"
        )
    elif platform == "youtube":
        return (
            f"What if your cracks are not bugs to fix but features to frame?\n\n"
            f"{ref}\n\n"
            f"{hashtag}"
        )
    else:
        return f"{title}\n\n{ref}\n\n{hashtag}"


def generate_image_prompt(topic: dict, brand: dict) -> str:
    """Use Image Prompt Engineer agent to craft a detailed image prompt."""
    agent = load_agent("image-prompt-engineer") or load_agent("design-image-prompt-engineer")
    system = f"""You are an Image Prompt Engineer.
{agent['body'] if agent else ''}

Craft a detailed, evocative prompt for AI image generation.
The prompt should be 50-150 words, highly specific, and include:
subject, environment, lighting, style, and technical specs.
Return ONLY the prompt text — no explanation."""

    user = f"Create an image prompt for: {topic.get('title', '')} — {topic.get('topic', '')}\nBrand: {brand['name']}\nStyle: dark, textured, gold accents, cinematic."
    return llm_call(system, user, max_tokens=512) or "dark background, textured surface, gold kintsugi lines, cinematic lighting"


def _reflection_caption(platform: str, topic: dict, master_reflection: str, limit: int) -> str:
    """Build a caption from the master reflection.

    The agent path carries a maximum length but no minimum, and bundle 334
    shipped a 471-char generic LinkedIn caption while its reflection was 2323
    chars. When the model returns something too thin, fall back to the
    reflection itself — the same source the longer captions on other days drew
    from, and the only input that carries the actual book voice.
    """
    body = (master_reflection or topic.get("topic", "")).strip()
    if not body:
        return generate_stub_caption(platform, topic, master_reflection, {})
    # Strip a leading screenplay direction the model sometimes opens with,
    # e.g. "(A slightly rumpled, perpetually tired man sits at a desk...)".
    body = re.sub(r"^\([^)]*\)\s*", "", body).strip()
    body = re.sub(r"^\s*ah[,\s—]\s*", "", body, flags=re.IGNORECASE).strip()
    if len(body) > limit:
        body = body[: limit - 3].rstrip() + "..."
    return body


# Minimum acceptable length per platform. The agent prompt only sets a MAXIMUM,
# so a compliant-but-lazy model can return a few hundred characters of filler
# and it ships. Bundle 334's LinkedIn post was 471 chars of generic copy against
# a 2323-char reflection; the floor below forces a retry or a reflection fallback.
MIN_LENGTHS = {
    "linkedin": 900, "instagram": 200, "threads": 200,
    "bluesky": 100, "pinterest": 200, "youtube": 200,
}


def generate_caption_for_platform(
    platform: str,
    topic: dict,
    master_reflection: str,
    brand: dict,
) -> str:
    """Use platform-specific agent to generate a caption."""
    # Pick the right agent for the platform
    if platform == "linkedin":
        agent = load_agent("linkedin-content-creator") or load_agent("marketing-linkedin-content-creator")
    elif platform == "instagram":
        agent = load_agent("instagram-curator") or load_agent("marketing-instagram-curator")
    elif platform in ("bluesky", "threads"):
        agent = load_agent("twitter-engager") or load_agent("marketing-twitter-engager")
    elif platform == "pinterest":
        agent = load_agent("seo-specialist") or load_agent("marketing-seo-specialist")
    elif platform == "youtube":
        agent = load_agent("video-optimization-specialist") or load_agent("marketing-video-optimization-specialist")
    else:
        agent = load_agent("content-creator") or load_agent("marketing-content-creator")

    limits = {
        "bluesky": 250, "threads": 450, "instagram": 1400,
        "linkedin": 1800, "pinterest": 450, "youtube": 400,
    }
    max_c = limits.get(platform, 1800)

    system = f"""You are a {platform.upper()} content specialist for {brand['name']}.
{agent['body'] if agent else ''}

Write a {platform} post about: {topic.get('title', '')}
Master reflection: {master_reflection[:500] if master_reflection else topic.get('topic', '')}

Rules:
- Stay under {max_c} characters
- Use brand hashtag {brand['hashtag']}
- Be specific, never vague
- Have a point of view
- End with a question or CTA"""

    user = f"Write a {platform} caption for: {topic.get('title', '')}"
    # Cap at 500 tokens (AI Horde kudos limit); captions fit within this
    gen_tokens = min(max_c, 500)
    cap = _clean_caption_text(llm_call(system, user, max_tokens=gen_tokens) or "", platform)
    # Minimum-length floor: a max-only prompt lets the model return a few
    # hundred characters of generic copy (bundle 334's LinkedIn post was 471
    # chars against a 2323-char reflection). Retry once, then fall back to the
    # reflection so a thin caption can never ship.
    floor = MIN_LENGTHS.get(platform, 0)
    if len(cap) < floor:
        retry = _clean_caption_text(
            llm_call(system, user, max_tokens=gen_tokens) or "", platform
        )
        if len(retry) >= floor:
            cap = retry
        else:
            print(
                f"  ⚠ {platform} caption too short ({len(cap)} chars < {floor}) "
                f"— using reflection fallback"
            )
            cap = _reflection_caption(platform, topic, master_reflection, max_c)
    return cap or f"{topic.get('title', '')}\n\n{topic.get('topic', '')}"


def _clean_llm_text(text: str) -> str:
    """Drop <think> reasoning and leading process labels from an LLM answer."""
    text = (text or "").strip()
    low = text.lower()
    if "</think>" in low:
        text = text[low.index("</think>") + len("</think>"):]
    elif "<think>" in low:
        text = text[low.index("<think>") + len("<think>"):]
    text = re.sub(r"^\s*(thinking process|reasoning|analysis)\s*:?\s*", "", text, flags=re.I)
    return text.strip()


def _extract_platform_caption(data, platform: str):
    """Pull the human caption out of an agent's structured JSON answer."""
    keys = {
        "instagram": ("instagrampost", "caption", "text", "post"),
        "linkedin": ("linkedinpost", "caption", "text", "post"),
        "threads": ("threadspost", "caption", "text", "post"),
        "bluesky": ("blueskypost", "caption", "text", "post"),
        "youtube": ("youtubepost", "title", "caption", "text"),
        "pinterest": ("pinterestpost", "description", "caption", "text"),
    }.get(platform, ("caption", "text", "post", "description"))
    node = data
    for key in keys:
        if isinstance(node, dict) and key in node:
            node = node[key]
            break
    if isinstance(node, str):
        return node.strip()
    if isinstance(node, dict):
        for key in ("caption", "text", "description", "content", "post"):
            if isinstance(node.get(key), str):
                return node[key].strip()
    return ""


def _clean_caption_text(text: str, platform: str = "") -> str:
    """Strip agent scaffolding from an LLM caption before it is published.

    Agents sometimes return a fenced JSON object full of production notes
    (visualconcept, ctastrategy, hashtagmix) or a menu of variants. Only the
    actual post copy may ship — everything else is a meta leak.
    """
    text = _clean_llm_text(text or "")
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```[a-zA-Z]*\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped).strip()
        text = stripped.rstrip("`").strip()
    if text.startswith("{"):
        try:
            data = json.loads(text)
            extracted = _extract_platform_caption(data, platform)
            if extracted:
                text = extracted
        except (ValueError, TypeError):
            # Agents sometimes emit truncated JSON — recover the caption field
            # directly instead of shipping the whole broken object.
            match = re.search(
                r'"(?:caption|description|text)"\s*:\s*"((?:\\.|[^"\\])*)(?:"|$)', text
            )
            if match:
                try:
                    text = json.loads('"' + match.group(1) + '"')
                except (ValueError, TypeError):
                    text = match.group(1).replace("\\n", "\n")

    # Variant menus: "Here are three options..." / "Option 1 (Most Direct): ..."
    # Keep only the first option's copy, not the menu or the other options.
    if re.search(r"here\s+are\s+(?:three|two|four|five|\d+)\s+options", text, re.I):
        parts = re.split(r"\boption\s*\d+\b[^\n:]*:\s*", text, flags=re.I)
        if len(parts) > 1:
            text = parts[1].strip()
    text = re.sub(r"^\s*option\s*\d+\b[^\n:]*:\s*", "", text, flags=re.I)
    return text.strip()


def generate_master_reflection(topic: dict, brand: dict) -> str:
    """Generate a master reflection using Content Creator + brand persona."""
    agent = load_agent("content-creator") or load_agent("marketing-content-creator")
    system = f"""You are the '{brand['persona']}' persona for {brand['name']}.
Write a deep, witty, and cynical reflection on the topic below.

Style rules:
- If the content naturally connects to {brand.get('book_title', '')}, plant a subtle nod — never a hard sales pitch.
- Let ideas breathe. Do not summarize or truncate.

{agent['body'] if agent else ''}"""

    user = f"Topic: {topic.get('title', '')} — {topic.get('topic', '')}"
    # NOTE: max_tokens capped at 500 — AI Horde requires 1133+ kudos for
    # >512 tokens. The account balance sits below that threshold, so longer
    # generations would 403 with KudosUpfront. Re-check with _get_horde_kudos().
    reflection = _clean_llm_text(llm_call(system, user, max_tokens=500))
    # brand_guardian.judge_source() rejects reflections shorter than 100
    # chars, and bot.py then aborts the whole bundle before captions/reel are
    # built. A failed/short LLM call used to silently kill the daily post.
    # Retry once with an explicit length instruction, then use real prose.
    if len(reflection) < 140:
        retry_user = (
            user
            + "\n\nWrite the reflection itself now: at least 3 sentences and "
            "no fewer than 140 characters. No reasoning, no headers, no "
            "instructions — first-person prose only."
        )
        reflection = _clean_llm_text(llm_call(system, retry_user, max_tokens=500))
    if len(reflection) < 100:
        title = (topic.get("title") or topic.get("topic") or "this idea").strip()
        angle = (topic.get("topic") or "").strip()
        reflection = (
            f"I keep returning to {title}. It is easy to admire the tidy "
            "version of it, the one that fits neatly into a caption, but the "
            f"real thing is slower and less convincing. {angle} "
            "What changes is not the idea itself but what I am willing to "
            "notice about my own part in it."
        )
    return reflection


# ── State management ─────────────────────────────────────────────────────
def load_state(path: Path) -> dict:
    """Load state.json."""
    if path.exists():
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_state(path: Path, state: dict):
    """Write state.json atomically."""
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
        f.write("\n")
    tmp.replace(path)


def get_next_post_id(state: dict) -> int:
    """Get the next post ID.

    `used_ids` is a per-platform mapping ({"instagram": [1, 2, ...], ...}),
    but older states stored a flat list. Handle both, and fall back to the
    highest ID seen anywhere in state before the hardcoded default — otherwise
    every bundle collides with an already-posted ID and publishers skip it.
    """
    used = state.get("used_ids", [])

    # Collect candidate IDs from either shape.
    candidates: list[int] = []
    if isinstance(used, dict):
        for v in used.values():
            if isinstance(v, list):
                candidates.extend(i for i in v if isinstance(i, int))
    elif isinstance(used, list):
        candidates.extend(i for i in used if isinstance(i, int))

    # Also consider IDs recorded in posting history, which is the most
    # authoritative record of what has actually gone out.
    history = state.get("platform_posted_bundles", {})
    if isinstance(history, dict):
        for v in history.values():
            if isinstance(v, list):
                candidates.extend(i for i in v if isinstance(i, int))

    # And the queue / active / pending bundles.
    for key in ("content_queue", "active_bundle", "pending_bundle"):
        val = state.get(key)
        bundles = val if isinstance(val, list) else [val]
        for b in bundles:
            if isinstance(b, dict) and isinstance(b.get("post_id"), int):
                candidates.append(b["post_id"])

    if candidates:
        # The history mixes the real sequential series (e.g. 75..309) with
        # legacy/test IDs (2001-4001, 9999). Using a raw max() would jump to
        # 10000 and desync the sequence, so ignore implausible outliers.
        plausible = [c for c in candidates if c < 1000]
        if plausible:
            return max(plausible) + 1
        return max(candidates) + 1

    pending = state.get("pending_bundle", {})
    if pending and pending.get("post_id"):
        return pending["post_id"] + 1
    active = state.get("active_bundle", {})
    if active and active.get("post_id"):
        return active["post_id"] + 1
    return 299


def get_next_wilma_day(state: dict) -> int:
    """Get the next Wilma day index."""
    return state.get("current_day_index", 0) + 1


# ── Main orchestration ──────────────────────────────────────────────────
def orchestrate_main(brand: dict, state: dict, dry_run: bool = False, stub: bool = False) -> dict:
    """Generate a main brand bundle using specialist agents."""
    post_id = get_next_post_id(state)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f"[orchestrator] Generating main bundle post_id={post_id} (stub={stub})")

    # Step 1: Pick a topic
    print("[orchestrator] Step 1: Content Creator → topic selection...")
    topic = generate_topic_with_content_creator(brand, stub=stub)
    print(f"  → Topic: {topic.get('title', '')}")

    # Step 2: Generate image prompt
    print("[orchestrator] Step 2: Image Prompt Engineer → image prompt...")
    image_prompt = generate_image_prompt(topic, brand) if not stub else "dark background, textured ceramic, gold kintsugi lines, cinematic lighting, 4k"
    print(f"  → Prompt: {image_prompt[:80]}...")

    # Step 3: Generate master reflection
    print("[orchestrator] Step 3: Master Reflection generation...")
    master_reflection = generate_master_reflection(topic, brand) if not stub else f"In a world obsessed with optimization, the Japanese art of kintsugi reminds us that breakage and repair are part of history — not something to hide. The golden seams are the story. {topic.get('title', '')} is not a problem to solve but a tension to inhabit. The algorithms want us smooth. Wabi-sabi says the crack is where the light gets in."
    print(f"  → Reflection: {master_reflection[:80]}...")

    # Step 4: Generate platform-specific captions
    print("[orchestrator] Step 4: Platform caption generation...")
    captions = {}
    for platform in brand["platforms"]:
        if stub:
            cap = generate_stub_caption(platform, topic, master_reflection, brand)
        else:
            cap = generate_caption_for_platform(platform, topic, master_reflection, brand)
        captions[platform] = cap
        print(f"  → {platform}: {len(cap)} chars")

    # Build bundle
    bundle = {
        "post_id": post_id,
        "timestamp": timestamp,
        "post": {
            "pillar": topic.get("pillar", "quote"),
            "title": topic.get("title", ""),
            "image_prompt": image_prompt,
            "caption_prompt": f"Reflect on {topic.get('title', '').lower()}. What does it teach us about productive failure? {brand['hashtag']}",
            "id": post_id,
        },
        "pillar": topic.get("pillar", "quote"),
        "topic": topic.get("topic", ""),
        "platforms": brand["platforms"],
        "image": f"images/post_{timestamp}.jpg",
        "image_clean": f"images/post_{timestamp}_clean.jpg",
        "image_prompt": image_prompt,
        "reel": f"reels/reel_{timestamp}.mp4",
        "story": f"images/story_{timestamp}.jpg",
        "carousel": [],
        "master_reflection": master_reflection,
        "captions": captions,
        "platforms_prepared": [],
        "platforms_posted": [],
    }

    if dry_run:
        print("\n[orchestrator] DRY RUN — not writing to state.json")
        print(json.dumps(bundle, indent=2)[:2000])
        return bundle

    # Write to state.json (preserve existing content_queue!)
    state["pending_bundle"] = bundle
    save_state(brand["state_path"], state)
    print(f"\n[orchestrator] ✓ Written to {brand['state_path']}")
    return bundle


def orchestrate_wilma(brand: dict, state: dict, day: int | None = None, dry_run: bool = False, stub: bool = False) -> dict:
    """Generate a Wilma bundle using specialist agents."""
    target_day = day or get_next_wilma_day(state)
    print(f"[orchestrator] Generating Wilma bundle day={target_day} (stub={stub})")

    # Read schedule for the day's topic hint
    schedule_topic = ""
    if SCHEDULE_PATH.exists():
        try:
            schedule = json.loads(SCHEDULE_PATH.read_text(encoding="utf-8"))
            if isinstance(schedule, list):
                for item in schedule:
                    if item.get("day") == target_day:
                        schedule_topic = item.get("topic", "")
                        break
        except Exception:
            pass

    # Step 1: Pick angle via Social Media Strategist
    if stub:
        angle_data = {"angle": schedule_topic or "digital wellness for families", "topic": schedule_topic or "screen time management", "hook": f"Day {target_day}"}
    else:
        agent = load_agent("social-media-strategist") or load_agent("marketing-social-media-strategist")
        system = f"""You are a social media strategist for {brand['name']} (DigitalGuard).
{agent['body'] if agent else ''}

Given the schedule topic, pick a specific angle for today's post.
Return ONLY a JSON object: {{"angle": "...", "topic": "...", "hook": "..."}}"""

        user = f"Schedule topic: {schedule_topic or 'digital wellness for families'}"
        result = llm_call(system, user, max_tokens=256)
        try:
            angle_data = json.loads(result)
        except Exception:
            angle_data = {"angle": schedule_topic, "topic": schedule_topic, "hook": f"Day {target_day}"}

    # Step 2: Image prompt
    print("[orchestrator] Step 2: Image Prompt Engineer → image prompt...")
    image_prompt = generate_image_prompt({"title": angle_data.get("topic", ""), "topic": angle_data.get("angle", "")}, brand) if not stub else "dark background, teal/cyan gradient, digital shield icon, cinematic"
    print(f"  → Prompt: {image_prompt[:80]}...")

    # Step 3: Master reflection
    print("[orchestrator] Step 3: Master Reflection generation...")
    master_reflection = generate_master_reflection({"title": angle_data.get("topic", ""), "topic": angle_data.get("angle", "")}, brand) if not stub else f"When the classroom banned phones for a semester, something unexpected happened. The kids didn't just survive — they remembered what boredom felt like. And boredom, it turns out, is where creativity begins."
    print(f"  → Reflection: {master_reflection[:80]}...")

    # Step 4: Captions
    print("[orchestrator] Step 4: Platform caption generation...")
    captions = {}
    for platform in brand["platforms"]:
        if stub:
            cap = generate_stub_caption(platform, angle_data, master_reflection, brand)
        else:
            cap = generate_caption_for_platform(platform, angle_data, master_reflection, brand)
        captions[platform] = cap
        print(f"  → {platform}: {len(cap)} chars")

    bundle = {
        "post_id": f"day_{target_day}",
        "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "day": target_day,
        "image": f"images/day{target_day}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg",
        "image_clean": f"images/day{target_day}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_clean.jpg",
        "bundle_captions": captions,
        "angle": angle_data.get("angle", ""),
        "master_reflection": master_reflection,
        "platforms_posted": [],
    }

    if dry_run:
        print("\n[orchestrator] DRY RUN — not writing to state.json")
        print(json.dumps(bundle, indent=2)[:2000])
        return bundle

    # Write to Wilma state.json
    state.setdefault("content_queue", [])
    state["content_queue"].append(bundle)
    state["current_day_index"] = target_day
    save_state(brand["state_path"], state)
    print(f"\n[orchestrator] ✓ Written to {brand['state_path']}")
    return bundle


# ── CLI ──────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Multi-agent content orchestrator for ig-autobot")
    parser.add_argument("--brand", choices=["main", "wilma"], default="main", help="Brand to generate for")
    parser.add_argument("--day", type=int, default=None, help="Wilma day number (auto-detects if omitted)")
    parser.add_argument("--dry-run", action="store_true", help="Print bundle without writing to state.json")
    parser.add_argument("--stub", action="store_true", help="Use stub LLM responses (no API calls)")
    parser.add_argument("--agents", action="store_true", help="List available agents and exit")
    args = parser.parse_args()

    if args.agents:
        agents = load_all_agents()
        print(f"Available agents ({len(agents)}):")
        for a in agents:
            print(f"  {a['slug']:45s} {a['name']}")
        return

    brand = BRAND[args.brand]
    state = load_state(brand["state_path"])

    if args.brand == "main":
        orchestrate_main(brand, state, dry_run=args.dry_run, stub=args.stub)
    else:
        orchestrate_wilma(brand, state, day=args.day, dry_run=args.dry_run, stub=args.stub)


if __name__ == "__main__":
    main()
