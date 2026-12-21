"""Bake TRELLIS.2's checkpoints exactly as its loader will ask for them.

`pipeline.json` names each sub-model either relative to the pipeline repo or as
`<org>/<repo>/<path>` in another one, and the loader fetches `<path>.json` and
`<path>.safetensors` one file at a time. Walking the same list here means a
checkpoint the loader wants is in the image, and nothing it does not want is.

DINOv3 is deliberately NOT fetched: it is gated under Meta's own licence, and a
public image must not hand it to people who have not accepted that licence. The
worker downloads it at first load with the endpoint's HF_TOKEN.
"""
from __future__ import annotations

import json
import os
import sys
import time

from huggingface_hub import hf_hub_download, snapshot_download

REPO = sys.argv[1] if len(sys.argv) > 1 else "microsoft/TRELLIS.2-4B"
TOKEN = os.environ.get("HF_TOKEN") or None


def _get(repo: str, name: str) -> None:
    for attempt in range(1, 7):
        try:
            hf_hub_download(repo, name, token=TOKEN)
            print(f"ok: {repo}/{name}", flush=True)
            return
        except Exception as exc:  # noqa: BLE001 - CI runners share rate-limited IPs
            if attempt == 6:
                raise
            delay = 15 * 2 ** (attempt - 1)
            print(f"  {repo}/{name}: {type(exc).__name__}; retry in {delay}s", flush=True)
            time.sleep(delay)


cfg = json.load(open(hf_hub_download(REPO, "pipeline.json", token=TOKEN)))["args"]
for key, value in cfg["models"].items():
    for repo, path in ((REPO, value), ("/".join(value.split("/")[:2]), "/".join(value.split("/")[2:]))):
        try:
            _get(repo, path + ".json")
            _get(repo, path + ".safetensors")
            break
        except Exception as exc:  # noqa: BLE001 - try the cross-repo spelling next
            print(f"  {key}: not at {repo}/{path} ({type(exc).__name__})", flush=True)
    else:
        raise SystemExit(f"could not fetch model {key!r} = {value!r}")

# The MIT background remover substituted for the gated RMBG-2.0.
snapshot_download(os.environ.get("TRELLIS2_REMBG_REPO_ID", "ZhengPeng7/BiRefNet"), token=TOKEN)
print("ok: TRELLIS.2 checkpoints and BiRefNet cached")
