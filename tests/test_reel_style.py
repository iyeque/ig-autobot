import pathlib

TEMPLATES = pathlib.Path(__file__).resolve().parent.parent / "hyperframes" / "compositions" / "templates"


class TestReelStyle:
    def test_educational_save_veil_is_dark_not_light(self):
        html = (TEMPLATES / "educational-save.html").read_text(encoding="utf-8")
        assert "brightness(0.85)" in html
        assert "rgba(15,23,42,0.52)" in html
        assert "rgba(254,242,242,.70)" not in html

    def test_educational_save_frame_is_text_safe(self):
        html = (TEMPLATES / "educational-save.html").read_text(encoding="utf-8")
        assert "background: linear-gradient(180deg, rgba(15,23,42,0.78)" in html
        assert "color: #ffffff" in html
        assert "text-shadow: 0 4px 14px rgba(0,0,0,0.6)" in html

    def test_bold_bright_veil_is_dark(self):
        html = (TEMPLATES / "bold-bright.html").read_text(encoding="utf-8")
        assert "brightness(0.82)" in html
        assert "rgba(15,23,42,0.52)" in html
