"""Shared reflection-derived slide text for Wilma carousels.

The regular post generator owns the hero image, the master reflection and the
captions. The Friday/Sunday carousel workflow owns the carousel. The only
thing the two paths need to share is the slide text, so it lives here instead
of being duplicated in wilma_bot.py and generate_carousel_from_bundle.py.

Five slides, in order: hook, scene, mechanism, action, question. A reflection
shorter than 200 characters or with fewer than four substantive sentences is
treated as too thin; the caller falls back to its normal narrative path.
"""

import re


def _wilma_slide_shorten(text: str, limit: int = 180) -> str:
    """Collapse whitespace and trim at a word boundary so slide text stays usable."""
    clean = " ".join((text or "").split())
    if len(clean) <= limit:
        return clean.rstrip(" ,;:")
    cut = clean[:limit]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:") + "…"


def _wilma_carousel_slides_from_reflection(
    reflection: str, topic: str, pillar: str
) -> list[str] | None:
    """Turn a finished reflection into five unique slides: hook, scene,
    mechanism, action and question. Returns None when the source is too thin
    so the caller can use its narrative fallback."""
    clean = " ".join((reflection or "").split())
    if len(clean) < 200:
        return None
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", clean)
        if len(s.strip()) > 20
    ]
    if len(sentences) < 4:
        return None
    hook = sentences[0]
    scene = sentences[1]
    mechanism = sentences[2]
    action = sentences[3]
    question = next(
        (s for s in sentences[4:] if s.endswith("?")),
        "What's one change you'd make in your house?",
    )
    slides: list[str] = []
    for candidate in (hook, scene, mechanism, action, question):
        line = _wilma_slide_shorten(candidate, 180)
        if line and line.lower() not in {s.lower() for s in slides}:
            slides.append(line)
    while len(slides) < 5:
        slides.append("What's one change you'd make in your house?")
    return slides[:5]