import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location(
        "publish_facebook_skip_test", ROOT / "scripts/publish_facebook.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_should_skip_when_prepared_bundle_is_in_history(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "facebook_bundle_id.txt").write_text("381", encoding="utf-8")
    (tmp_path / "state.json").write_text(
        json.dumps({"platform_posted_bundles": {"facebook": ["381"]}}),
        encoding="utf-8",
    )

    mod = _load()
    assert mod._should_skip_facebook_post() is True


def test_should_not_skip_for_a_different_bundle(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "facebook_bundle_id.txt").write_text("382", encoding="utf-8")
    (tmp_path / "state.json").write_text(
        json.dumps({"platform_posted_bundles": {"facebook": ["381"]}}),
        encoding="utf-8",
    )

    mod = _load()
    assert mod._should_skip_facebook_post() is False


def test_should_not_skip_without_marker(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "state.json").write_text(
        json.dumps({"platform_posted_bundles": {"facebook": ["381"]}}),
        encoding="utf-8",
    )

    mod = _load()
    assert mod._should_skip_facebook_post() is False


def test_should_skip_with_explicit_history():
    mod = _load()
    assert mod._should_skip_facebook_post("381", ["381"]) is True
    assert mod._should_skip_facebook_post("381", ["382"]) is False


def test_mark_records_bundle_without_active_bundle(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "state.json").write_text(
        json.dumps({"platform_posted_bundles": {}}),
        encoding="utf-8",
    )
    (tmp_path / "facebook_bundle_id.txt").write_text("382", encoding="utf-8")

    mod = _load()
    mod._mark_facebook_posted("382")

    state = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    assert state["platform_posted_bundles"]["facebook"] == ["382"]
    assert mod._should_skip_facebook_post() is True


def test_main_skips_before_posting_when_bundle_already_posted(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "facebook_bundle_id.txt").write_text("381", encoding="utf-8")
    (tmp_path / "state.json").write_text(
        json.dumps(
            {
                "active_bundle": None,
                "content_queue": [],
                "platform_posted_bundles": {"facebook": ["381"]},
            }
        ),
        encoding="utf-8",
    )

    mod = _load()
    calls = []
    monkeypatch.setattr(mod, "publish_to_facebook", lambda *args, **kwargs: calls.append(args) or True)
    monkeypatch.setattr(sys, "argv", ["publish_facebook.py"])

    mod.main()

    assert calls == []


def test_main_records_post_when_no_active_bundle(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "facebook_bundle_id.txt").write_text("382", encoding="utf-8")
    (tmp_path / "output.jpg").write_bytes(b"image")
    (tmp_path / "caption.txt").write_text("caption", encoding="utf-8")
    (tmp_path / "state.json").write_text(
        json.dumps({"active_bundle": None, "content_queue": [], "platform_posted_bundles": {}}),
        encoding="utf-8",
    )

    mod = _load()
    calls = []
    monkeypatch.setattr(mod, "publish_to_facebook", lambda *args, **kwargs: calls.append(args) or True)
    monkeypatch.setattr(sys, "argv", ["publish_facebook.py"])
    monkeypatch.setenv("FB_PAGE_ID", "page")
    monkeypatch.setenv("FB_PAGE_ACCESS_TOKEN", "token")

    mod.main()

    assert len(calls) == 1
    state = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    assert state["platform_posted_bundles"]["facebook"] == ["382"]