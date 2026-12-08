#!/usr/bin/env python3
"""Publish the existing 15s bundle-382-15s reel to Threads and YouTube.

The standard publisher expects a fully formed active bundle in state.json.
This one-off job temporarily activates the 15s asset, records the posts, and
restores the previous active bundle so the normal queue is untouched.

Usage:
    python scripts/publish_reel_other_platforms.py
    python scripts/publish_reel_other_platforms.py --dry-run
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATE = ROOT / "state.json"
PREVIOUS = ROOT / ".previous_active_bundle.json"
ORIGINAL_STATE = ROOT / ".original_state.json"
BUNDLE_ID = "382-15s"
REEL = "reels/reel_382_15s.mp4"


def load_state() -> dict:
    return json.loads(STATE.read_text(encoding="utf-8"))


def save_state(state: dict) -> None:
    STATE.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def build_bundle(state: dict, source: dict) -> dict:
    global_posted = state.get("platform_posted_bundles") or {}
    already = [p for p, ids in global_posted.items() if BUNDLE_ID in (ids or [])]
    platforms = sorted(set(["instagram"] + already))
    return {
        "post_id": BUNDLE_ID,
        "topic": source.get("topic", ""),
        "pillar": source.get("pillar") or "author_voice",
        "image": source.get("image", ""),
        "reel": REEL,
        "format": "reel",
        "captions": source.get("captions", {}),
        "platforms_posted": platforms,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    state = load_state()
    source = (state.get("posted_bundle_content") or {}).get("382")
    if not source:
        print("✗ 382 source bundle not found in state.json")
        return 1

    previous_active = state.get("active_bundle")
    PREVIOUS.write_text(json.dumps(previous_active, ensure_ascii=False), encoding="utf-8")
    ORIGINAL_STATE.write_text(STATE.read_text(encoding="utf-8"), encoding="utf-8")

    try:
        bundle = build_bundle(state, source)
        state["active_bundle"] = bundle

        content_map = state.setdefault("posted_bundle_content", {})
        content = content_map.get(BUNDLE_ID)
        if not content:
            content = {
                "post_id": BUNDLE_ID,
                "topic": bundle["topic"],
                "master_reflection": source.get("master_reflection", ""),
                "captions": bundle["captions"],
                "image": bundle["image"],
                "reel": bundle["reel"],
                "pillar": bundle["pillar"],
                "platforms_posted": list(bundle["platforms_posted"]),
            }
            content_map[BUNDLE_ID] = content
        else:
            content.update(
                {
                    "post_id": BUNDLE_ID,
                    "topic": bundle["topic"],
                    "master_reflection": source.get(
                        "master_reflection", content.get("master_reflection", "")
                    ),
                    "captions": bundle["captions"],
                    "image": bundle["image"],
                    "reel": bundle["reel"],
                    "pillar": bundle["pillar"],
                }
            )
            content.setdefault("platforms_posted", list(bundle["platforms_posted"]))
        bundle["platforms_posted"] = list(
            content.get("platforms_posted", bundle["platforms_posted"])
        )
        state["active_bundle"] = bundle
        save_state(state)

        if args.dry_run:
            print(
                f"DRY RUN active={BUNDLE_ID} reel={REEL} "
                f"posted={bundle['platforms_posted']}"
            )
            return 0

        (ROOT / "threads_ready.flag").write_text("post_amplifier", encoding="utf-8")
        (ROOT / "youtube_ready.flag").write_text("post_amplifier", encoding="utf-8")

        sys.path.insert(0, str(ROOT))
        sys.path.insert(0, str(ROOT / "scripts"))
        failed = []

        if "threads" not in bundle["platforms_posted"]:
            (ROOT / "caption.txt").write_text(
                bundle["captions"].get("threads", ""), encoding="utf-8"
            )
            try:
                from publish_threads import publish_to_threads

                publish_to_threads()
            except SystemExit as exc:
                print(f"✗ Threads publish exited: {exc}")
                failed.append("threads")
            state = load_state()
            active = state.get("active_bundle") or {}
            bundle["platforms_posted"] = sorted(
                set(bundle["platforms_posted"] + (active.get("platforms_posted") or []))
            )
        else:
            print("⏭ Threads already posted for 382-15s")

        if "youtube" not in bundle["platforms_posted"]:
            (ROOT / "caption.txt").write_text(
                bundle["captions"].get("youtube", ""), encoding="utf-8"
            )
            try:
                from publish_youtube import publish_to_youtube

                publish_to_youtube()
            except SystemExit as exc:
                print(f"✗ YouTube publish exited: {exc}")
                failed.append("youtube")
            state = load_state()
            active = state.get("active_bundle") or {}
            bundle["platforms_posted"] = sorted(
                set(bundle["platforms_posted"] + (active.get("platforms_posted") or []))
            )
        else:
            print("⏭ YouTube already posted for 382-15s")

        print(f"Posted platforms: {', '.join(bundle['platforms_posted'])}")
        return 1 if failed else 0
    finally:
        if args.dry_run:
            if ORIGINAL_STATE.exists():
                STATE.write_text(
                    ORIGINAL_STATE.read_text(encoding="utf-8"), encoding="utf-8"
                )
        else:
            state = load_state()
            previous = (
                json.loads(PREVIOUS.read_text(encoding="utf-8"))
                if PREVIOUS.exists()
                else None
            )
            if previous is None:
                state.pop("active_bundle", None)
            else:
                state["active_bundle"] = previous
            save_state(state)
        for flag in ("threads_ready.flag", "youtube_ready.flag"):
            path = ROOT / flag
            if path.exists():
                path.unlink()
        (ROOT / "caption.txt").unlink(missing_ok=True)
        PREVIOUS.unlink(missing_ok=True)
        ORIGINAL_STATE.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())