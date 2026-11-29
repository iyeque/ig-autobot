#!/usr/bin/env python3
"""Shared Cloudflare Workers AI background fetch with retry.

Cloudflare's flux endpoint intermittently returns HTTP 400 on an otherwise
valid prompt. Previously one bad slide discarded an entire carousel and the
pipeline fell back to PIL for all five slides. Callers now retry a failed
prompt before giving up on that individual slide.
"""
import base64
import io
import time

import requests
from PIL import Image

CLOUDFLARE_MODEL = "@cf/black-forest-labs/flux-1-schnell"


def cf_background(prompt: str, account_id: str, token: str,
                  attempts: int = 3, model: str = CLOUDFLARE_MODEL) -> Image.Image:
    """Fetch one AI background, retrying transient failures."""
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}"
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            r = requests.post(
                url,
                headers={"Authorization": f"Bearer {token}"},
                json={"prompt": prompt},
                timeout=120,
            )
            if r.status_code != 200:
                # Keep the response body — it is the only clue for a 400.
                raise RuntimeError(
                    f"Cloudflare HTTP {r.status_code}: {r.text[:200]}"
                )
            if "image" in r.headers.get("content-type", ""):
                raw = r.content
            else:
                raw = base64.b64decode(r.json().get("result", {}).get("image", ""))
            if not raw:
                raise RuntimeError("Cloudflare returned no image payload")
            return Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception as exc:
            last_error = exc
            if attempt < attempts:
                time.sleep(2 * attempt)
    raise RuntimeError(f"Cloudflare image failed after {attempts} attempts: {last_error}")
