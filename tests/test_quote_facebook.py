import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_generate_only_records_pending_quote_payload(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    fake_cloudflare = types.ModuleType("generate_quote_image_cloudflare")
    fake_cloudflare.generate_quote_image_cloudflare = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, "generate_quote_image_cloudflare", fake_cloudflare)

    mod = _load("quote_gen_test", ROOT / "scripts/publish_instagram_quotes.py")
    monkeypatch.setattr(
        mod,
        "get_next_quote",
        lambda: ({"id": 42, "title": "Test quote"}, {"posted_ids": []}),
    )
    monkeypatch.setattr(
        mod,
        "generate_quote_image",
        lambda *args, **kwargs: str(tmp_path / "images" / "quote_post.jpg"),
    )
    monkeypatch.setattr(mod, "generate_quote_caption", lambda *args, **kwargs: "quote caption")
    monkeypatch.setattr(sys, "argv", ["publish_instagram_quotes.py", "--generate-only"])

    with pytest.raises(SystemExit) as exc:
        mod.main()

    assert exc.value.code == 0
    state = json.loads((tmp_path / "quotes_state.json").read_text(encoding="utf-8"))
    assert state["pending_fb"]["quote_id"] == 42
    assert state["pending_fb"]["caption"] == "quote caption"
    assert state["pending_fb"]["image"] == "images/quote_post.jpg"


def test_quote_facebook_feed_post_records_and_is_idempotent(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    (image_dir / "quote_post.jpg").write_bytes(b"image")
    (tmp_path / "quotes_state.json").write_text(
        json.dumps(
            {
                "posted_ids": [],
                "pending_fb": {
                    "quote_id": 42,
                    "image": "images/quote_post.jpg",
                    "caption": "quote caption",
                },
            }
        ),
        encoding="utf-8",
    )

    mod = _load("publish_facebook_test", ROOT / "scripts/publish_facebook.py")
    calls = []

    def fake_publish(page_id, token, image_path, caption):
        calls.append((page_id, token, image_path, caption))
        return True

    monkeypatch.setattr(mod, "publish_to_facebook", fake_publish)

    assert mod.publish_quote_facebook("page", "token", 42, "images/quote_post.jpg", "quote caption")
    state = json.loads((tmp_path / "quotes_state.json").read_text(encoding="utf-8"))
    assert state["facebook_posted_ids"] == [42]
    assert "pending_fb" not in state
    assert calls == [("page", "token", "images/quote_post.jpg", "quote caption")]

    assert mod.publish_quote_facebook("page", "token", 42, "images/quote_post.jpg", "quote caption")
    assert len(calls) == 1


def test_quote_workflow_posts_feed_not_story():
    text = (ROOT / ".github/workflows/master_quote.yml").read_text(encoding="utf-8")
    assert "publish_facebook.py --quote" in text
    assert "run: python scripts/publish_facebook.py\n" not in text