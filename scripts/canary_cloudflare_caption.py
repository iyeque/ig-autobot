#!/usr/bin/env python3
"""Temporary Wilma caption ladder canary.

Runs the real Cloudflare ladder against a fixed reflection and prints the
source/model/finish/length for each attempt. Does not post, queue, or touch
production state. The workflow is manual-only and should be removed after
the check.
"""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "forwilma"))

import cloudflare_captions as orc  # noqa: E402
import wilma_bot as wb  # noqa: E402


REFLECTION = (
    "A message last week looked like it was from a courier. It knew the street, "
    "the window, and the exact fee it wanted. That specificity was the trick. "
    "I stopped, opened the app, and checked the order there. Nothing arrived, "
    "but nothing was taken. The lesson was to separate the story from the "
    "request. A specific detail can make a fake message feel real. "
    "What is the last urgent message you checked before you tapped?"
)

POST = {
    "topic": "The urgent message that looked like a courier",
    "pillar": "Safety",
}

LIMITS = {
    "bluesky": 250,
    "linkedin": 1800,
    "threads": 450,
    "instagram": 1400,
    "pinterest": 450,
    "youtube": 400,
    "facebook": 500,
}
HARD_LIMITS = {
    "bluesky": 300,
    "linkedin": 2000,
    "threads": 500,
    "instagram": 1600,
    "pinterest": 500,
    "youtube": 600,
    "facebook": 600,
}


class RealOrc:
    def configured(self):
        return orc.configured()

    def tailor(self, reflection, p, max_c, brand=None, voice=None):
        return orc.tailor(reflection, p, max_c, brand=brand, voice=voice)

    def finish_or_shorten(self, source, p, max_c, brand=None, voice=None, draft=False):
        return orc.finish_or_shorten(
            source, p, max_c, brand=brand, voice=voice, draft=draft
        )


class IncompleteAIOrc:
    """Force the first AI draft to be truncated, but use the real second chance."""

    def __init__(self, real):
        self.real = real

    def configured(self):
        return self.real.configured()

    def tailor(self, reflection, p, max_c, brand=None, voice=None):
        return (
            "A message last week looked like it was from a courier. "
            "It knew the street and the exact fee"
        )

    def finish_or_shorten(self, source, p, max_c, brand=None, voice=None, draft=False):
        return self.real.finish_or_shorten(
            source, p, max_c, brand=brand, voice=voice, draft=draft
        )


class FailAllOrc:
    def configured(self):
        return True

    def tailor(self, *args, **kwargs):
        return None

    def finish_or_shorten(self, *args, **kwargs):
        return None


def probe_model(model, platform):
    print(f"  · probe {model} / {platform}", flush=True)
    text = orc.tailor(REFLECTION, platform, LIMITS.get(platform, 1800), model=model)
    return {
        "model": model,
        "chars": len(text) if text else 0,
        "ok": bool(text),
    }


def run_case(platform, scenario):
    max_c = LIMITS.get(platform, 1800)
    hard_limit = HARD_LIMITS.get(platform, 2000)

    if scenario == "normal":
        orc_arg = RealOrc()
        ai_verify = wb._ai_verify_caption
    elif scenario == "force_ai_incomplete":
        orc_arg = IncompleteAIOrc(RealOrc())
        ai_verify = wb._ai_verify_caption
    elif scenario == "force_all_fail":
        orc_arg = FailAllOrc()
        ai_verify = wb._ai_verify_caption
    elif scenario == "force_last_resort":
        orc_arg = FailAllOrc()
        ai_verify = lambda *args, **kwargs: None
    else:
        raise ValueError(f"unknown scenario: {scenario}")

    print(f"--- {scenario} / {platform} ---", flush=True)
    final, source = wb._wilma_select_caption(
        REFLECTION,
        platform,
        max_c,
        POST,
        hard_limit,
        orc_arg,
        ai_verify,
    )
    problem = wb._wilma_caption_problem(final, platform)
    probes = []
    if scenario == "normal" and source != "ai":
        probes = [probe_model(model, platform) for model in orc.MODEL_CHAIN]
    elif scenario == "force_ai_incomplete" and source != "second-chance":
        probes = [probe_model(model, platform) for model in orc.MODEL_CHAIN]
    return {
        "scenario": scenario,
        "platform": platform,
        "source": source,
        "chars": len(final),
        "complete": wb._wilma_caption_complete(final),
        "problem": problem,
        "preview": final[:1200],
        "model_probes": probes,
    }


def main():
    platforms_arg = os.environ.get("PLATFORM", "both")
    scenario_arg = os.environ.get("SCENARIO", "all")
    platforms = ["linkedin", "bluesky"] if platforms_arg == "both" else [platforms_arg]
    scenarios = [
        "normal",
        "force_ai_incomplete",
        "force_all_fail",
        "force_last_resort",
    ] if scenario_arg == "all" else [scenario_arg]

    results = []
    for scenario in scenarios:
        for platform in platforms:
            try:
                results.append(run_case(platform, scenario))
            except Exception as exc:
                results.append({
                    "scenario": scenario,
                    "platform": platform,
                    "error": f"{type(exc).__name__}: {exc}",
                })

    expected_sources = {
        "normal": {"ai"},
        "force_ai_incomplete": {"second-chance"},
        "force_all_fail": {"local-editor", "last-resort"},
        "force_last_resort": {"last-resort"},
    }
    failures = []
    warnings = []
    for result in results:
        if "error" in result:
            failures.append(f"{result['scenario']}/{result['platform']}: {result['error']}")
            continue
        if result["problem"] is not None:
            failures.append(
                f"{result['scenario']}/{result['platform']}: {result['problem']}"
            )
        expected = expected_sources.get(result["scenario"], set())
        if result["source"] not in expected:
            failures.append(
                f"{result['scenario']}/{result['platform']}: "
                f"expected {sorted(expected)}, got {result['source']}"
            )

    output = Path("cloudflare_caption_canary.json")
    output.write_text(
        json.dumps(
            {"results": results, "failures": failures, "warnings": warnings},
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nCANARY SUMMARY", flush=True)
    for result in results:
        if "error" in result:
            print(f"  {result['scenario']}/{result['platform']}: ERROR {result['error']}")
        else:
            print(
                f"  {result['scenario']}/{result['platform']}: "
                f"source={result['source']} chars={result['chars']} "
                f"complete={result['complete']} problem={result['problem']}"
            )
            for probe in result.get("model_probes", []):
                print(
                    f"    probe {probe['model']}: chars={probe['chars']} ok={probe['ok']}"
                )
    for warning in warnings:
        print(f"  WARN {warning}")
    if failures:
        print("\nFAILURES", flush=True)
        for failure in failures:
            print(f"  - {failure}")
        raise SystemExit(1)
    print("\nCANARY PASSED", flush=True)


if __name__ == "__main__":
    main()