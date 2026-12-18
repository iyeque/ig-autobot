import importlib.util
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
TEMPLATES = ROOT / "hyperframes" / "compositions" / "templates"
COMPOSITIONS = ROOT / "hyperframes" / "compositions"

_spec = importlib.util.spec_from_file_location("generate_hyperframes_reel", ROOT / "scripts" / "generate_hyperframes_reel.py")
GEN = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(GEN)


class TestReelStyle(unittest.TestCase):
    def test_educational_save_has_no_full_screen_veil(self):
        html = (TEMPLATES / "educational-save.html").read_text(encoding="utf-8")
        assert "brightness(0.85)" in html
        assert "bg-veil" not in html
        assert "rgba(15,23,42,0.52)" not in html
        assert "rgba(254,242,242,.70)" not in html

    def test_educational_save_frame_is_light_text_safe(self):
        html = (TEMPLATES / "educational-save.html").read_text(encoding="utf-8")
        assert "background: linear-gradient(180deg, rgba(15,23,42,0.55), rgba(15,23,42,0.40))" in html
        assert "color: #ffffff" in html
        assert "text-shadow: 0 2px 8px rgba(0,0,0,0.95)" in html

    def test_portrait_scrim_is_lightened_for_bottom_text(self):
        html = (TEMPLATES / "portrait-editorial.html").read_text(encoding="utf-8")
        assert "rgba(15,23,42,0.25) 42%" in html
        assert "rgba(15,23,42,0.68) 100%" in html
        assert "rgba(15,23,42,0.62) 0%" in html
        assert ".scrim-top" in html
        assert "color: var(--cream);\n      text-shadow: 0 2px 10px rgba(0,0,0,0.95)" in html
        assert ".slide-bottom .slide-headline" in html
        assert "color: rgba(255,247,232,0.62);\n      z-index: 11;" in html

    def test_bold_bright_card_is_white_and_above_veil(self):
        html = (TEMPLATES / "bold-bright.html").read_text(encoding="utf-8")
        assert "rgba(254,243,199,0.88)" in html
        assert "background: #ffffff" in html
        assert "z-index: 2" in html
        assert "box-shadow: 0 18px 50px rgba(15,23,42,0.25)" in html
        assert "opacity: 0.85" in html

    def test_end_cards_are_dimmed_blurred_not_opaque(self):
        def block(html, start, end):
            start_idx = html.index(start)
            end_idx = html.index(end, start_idx)
            return html[start_idx:end_idx]

        hook = (TEMPLATES / "hook-machine.html").read_text(encoding="utf-8")
        hook_block = block(hook, ".end-screen {", ".end-cta {")
        assert "rgba(15,23,42,0.62)" in hook_block
        assert "backdrop-filter: blur(12px)" in hook_block
        assert "0.96" not in hook_block

        edu = (TEMPLATES / "educational-save.html").read_text(encoding="utf-8")
        edu_block = block(edu, ".end-save {", ".save-emoji {")
        assert "rgba(15,23,42,0.60)" in edu_block
        assert "backdrop-filter: blur(14px)" in edu_block
        assert "0.88" not in edu_block
        assert ".save-emoji" in edu and "color: var(--accent-2)" in edu

        portrait = (TEMPLATES / "portrait-editorial.html").read_text(encoding="utf-8")
        portrait_block = block(portrait, ".end-card {", ".end-card .eyebrow {")
        assert "rgba(15,23,42,0.70)" in portrait_block
        assert "backdrop-filter: blur(14px)" in portrait_block
        assert "0.97" not in portrait_block

        bold = (TEMPLATES / "bold-bright.html").read_text(encoding="utf-8")
        bold_block = block(bold, ".end-card {", ".end-card .headline {")
        assert "rgba(15,23,42,0.66)" in bold_block
        assert "backdrop-filter: blur(12px)" in bold_block
        assert "var(--ink)" not in bold_block

    def test_hook_machine_has_no_opaque_frame_panel(self):
        html = (TEMPLATES / "hook-machine.html").read_text(encoding="utf-8")
        assert ".frame-panel" not in html
        assert "text-shadow: 0 2px 6px rgba(0,0,0,0.95)" in html
        assert "z-index: 6" in html
        assert "left: 9%" in html
        assert 'tl.fromTo("#hook"' in html

    def test_hook_machine_fades_each_beat_before_end(self):
        import re

        data = GEN._prepare_hook_machine(
            "9002",
            "",
            "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty twentyone twentytwo twentythree twentyfour twentyfive twentysix twentyseven twentyeight twentynine thirty",
            "Topic",
            9,
            GEN.DEFAULT_BRAND_NAME,
            GEN.DEFAULT_BRAND_HANDLE,
            None,
        )
        assert len(data["beats"]) == 6
        assert data["end_start"] == 7.0
        fade_times = [
            float(match)
            for part in data["timeline_parts"]
            if "opacity: 0, duration: 0.2" in part
            for match in re.findall(r"opacity: 0, duration: 0\.2[^\n]*?\}, ([0-9.]+)\)", part)
        ]
        assert fade_times
        assert max(fade_times) < data["end_start"]


class TestWigmanReelStyle(unittest.TestCase):
    def test_template_headline_and_body_are_light_on_dark(self):
        html = (TEMPLATES / "educational-save.html").read_text(encoding="utf-8")
        assert "color: #ffffff" in html
        assert "color: #E2E8F0" in html
        assert "color: #CBD5E1" in html
        assert "color: var(--accent-2)" in html
        assert "color: #F8FAFC" in html
        assert "opacity: 0.75" in html

    def test_template_badges_have_dark_text_on_light_amber(self):
        html = (TEMPLATES / "educational-save.html").read_text(encoding="utf-8")
        assert ".badge.b2 { background: var(--accent-2); color: var(--ink); }" in html
        assert ".badge.b3 { background: var(--accent-3); color: var(--ink); }" in html

    def test_wigman_composition_frame_is_dark_and_script_closes_normally(self):
        html = (COMPOSITIONS / "bundle-296.html").read_text(encoding="utf-8")
        assert "background: linear-gradient(180deg, rgba(15,23,42,0.88), rgba(15,23,42,0.70))" in html
        assert "color: #ffffff" in html
        assert "text-shadow: 0 4px 14px rgba(0,0,0,0.6)" in html
        assert "</script>" in html

    def test_wigman_composition_is_narratively_coherent_and_branded(self):
        html = (COMPOSITIONS / "bundle-296.html").read_text(encoding="utf-8")
        assert "The Feedback Loop We Live In #18" in html
        assert "The Feedback Loop We Live In #18 We" not in html
        assert "are built to pull us back. The" in html
        assert "It's not about willpower." in html
        assert "question isn't whether the loop works—it's working on" in html
        assert "us. Better defaults protect attention and mood." in html
        assert "deep work session" not in html
        assert "DIGITAL GUARDIAN" not in html
        assert "Digital Guardian" not in html
        assert "WILMA" not in html
        assert "Wilma" not in html
        assert "@theninestitches" in html
        assert "THE NINE STITCHES" in html

    def test_no_hyperframes_composition_contains_wilma_or_digital_guardian(self):
        for path in COMPOSITIONS.glob("*.html"):
            text = path.read_text(encoding="utf-8")
            assert "DIGITAL GUARDIAN" not in text, path.name
            assert "Digital Guardian" not in text, path.name
            assert "WILMA" not in text, path.name
            assert "Wilma" not in text, path.name

    def test_regenerated_educational_reels_are_clean_and_coherent(self):
        expected = {
            "bundle-372.html": ["We wear 'busy' like a", "badge of honor—a colorful calendar"],
            "bundle-373.html": ["🌊 Rivers do not rush", "their bends. They carve canyons"],
            "bundle-376.html": ["Perfectionism isn't a superpower—it's a", "You spend 3 hours perfecting"],
        }
        for name, headlines in expected.items():
            html = (COMPOSITIONS / name).read_text(encoding="utf-8")
            assert "```json" not in html, name
            assert '"instagrampost"' not in html, name
            assert "deep work session" not in html, name
            assert "hours per day on screens" not in html, name
            for headline in headlines:
                assert headline in html, name


class TestGeneratorFlow:
    def test_clean_reel_caption_extracts_human_caption_from_fenced_json(self):
        raw = '```json\n{"instagrampost": {"caption": "We wear busy like a badge of honor"}}\n```'
        assert GEN.clean_reel_caption(raw) == "We wear busy like a badge of honor"

    def test_educational_generator_does_not_inject_offtopic_stat_or_cta(self):
        data = GEN._prepare_educational_save(
            "372", "", "We wear 'busy' like a badge of honor",
            "Why We Mistake Motion for Progress", "systems_psychology", 9,
            GEN.DEFAULT_BRAND_NAME, GEN.DEFAULT_BRAND_HANDLE, None,
        )
        text = " ".join(frame["headline"] for frame in data["frames"])
        assert "deep work session" not in text
        assert "4+" not in text
        assert "hours per day on screens" not in text

    def test_educational_generator_badges_only_for_digital_wellness(self):
        normal = GEN._prepare_educational_save(
            "372", "", "We wear 'busy' like a badge of honor",
            "Why We Mistake Motion for Progress", "systems_psychology", 9,
            GEN.DEFAULT_BRAND_NAME, GEN.DEFAULT_BRAND_HANDLE, None,
        )
        digital = GEN._prepare_educational_save(
            "296", "", "The Feedback Loop We Live In",
            "The Feedback Loop We Live In", "systems_psychology", 9,
            GEN.DEFAULT_BRAND_NAME, GEN.DEFAULT_BRAND_HANDLE, None,
        )
        assert "badges" not in normal["frames"][0]
        assert digital["frames"][0]["badges"] == ["DIGITAL WELLNESS", "SCREEN TIME", "MENTAL HEALTH"]

    def test_generator_defaults_are_wigman_only(self):
        assert GEN.DEFAULT_BRAND_NAME == "THE NINE STITCHES"
        assert GEN.DEFAULT_BRAND_HANDLE == "@theninestitches"

    def test_bold_bright_generator_returns_end_start(self):
        data = GEN._prepare_bold_bright(
            "9001", "bundle-372.jpg", "A small insight about doing the next right thing",
            "Small improvements compound", 9, GEN.DEFAULT_BRAND_NAME,
            GEN.DEFAULT_BRAND_HANDLE, None,
        )
        assert data["end_start"] == 7.0

    def test_no_composition_has_an_escaped_script_tag(self):
        for path in COMPOSITIONS.glob("*.html"):
            assert "<\\/script>" not in path.read_text(encoding="utf-8"), path.name

    def test_compositions_use_wigman_brand_and_bar_policy(self):
        twentynine_six = (COMPOSITIONS / "bundle-296.html").read_text(encoding="utf-8")
        assert "DIGITAL GUARDIAN" not in twentynine_six
        assert "WILMA" not in twentynine_six
        assert "@theninestitches" in twentynine_six
        assert "DIGITAL WELLNESS" in twentynine_six
        for other in ("372", "373", "376"):
            text = (COMPOSITIONS / f"bundle-{other}.html").read_text(encoding="utf-8")
            lowered = text.lower()
            assert "DIGITAL GUARDIAN" not in text
            assert "WILMA" not in text
            assert "@theninestitches" in text
            assert "DIGITAL WELLNESS" not in text
            assert "deep work session" not in lowered
            assert "4+ hours per day on screens" not in lowered
