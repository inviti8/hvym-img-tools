"""Fetch the ToonCrafter checkpoint and bake it as half-precision safetensors.

    python fetch_tooncrafter.py /opt/models/tooncrafter/model.fp16.safetensors

Why convert instead of shipping `model.ckpt` as published:

- **Size.** 10.5 GB of 32-bit weights become 5.2 GB. The worker runs them in half
  precision anyway (13.9 GB peak GPU memory instead of 21.7 GB, same speed).
- **No pickle at run time.** `model.ckpt` is a pickled Lightning checkpoint, and
  unpickling runs code. That happens once, here, on a build runner; the worker
  only ever reads safetensors.

The download retries, and uses HF_TOKEN when there is one: CI runners share IPs
and anonymous HuggingFace traffic is rate-limited (see fetch_weights.py).
"""
from __future__ import annotations

import os
import shutil
import sys
import time
from pathlib import Path

REPO = "Doubiiu/ToonCrafter"
#: Pinned so a changed upstream file cannot slip into a rebuild unnoticed.
REVISION = "7c56c5a23d9f8a9d99398e2a2491fff4bd6cffaf"
FILENAME = "model.ckpt"
EXPECTED_BYTES = 10_502_492_136
ATTEMPTS = int(os.environ.get("HF_FETCH_ATTEMPTS", "6"))
BASE_DELAY = float(os.environ.get("HF_FETCH_BASE_DELAY", "15"))


def download() -> Path:
    from huggingface_hub import hf_hub_download

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
    last: Exception | None = None
    for attempt in range(1, ATTEMPTS + 1):
        try:
            return Path(hf_hub_download(REPO, FILENAME, revision=REVISION, token=token))
        except Exception as exc:  # noqa: BLE001 - throttling and transient faults
            last = exc
            delay = BASE_DELAY * (2 ** (attempt - 1))
            print(f"  attempt {attempt}/{ATTEMPTS} failed ({type(exc).__name__}); retrying in {delay:.0f}s", flush=True)
            if attempt < ATTEMPTS:
                time.sleep(delay)
    raise SystemExit(f"could not fetch {REPO}/{FILENAME} after {ATTEMPTS} attempts: {last}")


def convert(ckpt: Path, out: Path) -> None:
    import torch
    from safetensors.torch import save_file

    size = ckpt.stat().st_size
    if size != EXPECTED_BYTES:
        raise SystemExit(f"{ckpt} is {size} bytes, expected {EXPECTED_BYTES}: truncated or changed upstream")
    try:
        # Memory-mapped so the runner never holds all 10.5 GB at once.
        blob = torch.load(str(ckpt), map_location="cpu", mmap=True, weights_only=False)
    except Exception as exc:  # noqa: BLE001 - not a zip-format checkpoint
        print(f"  mmap load failed ({type(exc).__name__}); loading into memory", flush=True)
        blob = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    state = blob["state_dict"] if "state_dict" in blob else blob
    half = {}
    for key, value in state.items():
        if not hasattr(value, "is_floating_point"):
            raise SystemExit(f"state_dict entry {key!r} is not a tensor ({type(value).__name__})")
        half[key] = value.half().contiguous() if value.is_floating_point() else value.contiguous()
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(half, str(out))
    floats = sum(v.numel() for v in half.values() if v.is_floating_point())
    print(f"ok: {len(half)} tensors, {floats / 1e6:.1f}M float parameters -> {out} ({out.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: fetch_tooncrafter.py <output.safetensors>")
    target = Path(sys.argv[1])
    convert(download(), target)
    # The 10.5 GB original must not stay in the image layer.
    cache = os.environ.get("HF_HOME")
    if cache and Path(cache).is_dir():
        shutil.rmtree(cache, ignore_errors=True)
