"""ToonCrafter, loaded once and driven without its scripts (docs/tools/inbetween.md).

The upstream repo is a research checkout, not a package: `scripts/evaluation/
inference.py` reads a folder of frames and writes videos. This module does the
same sampling directly on two images and returns the sixteen frames, so the worker
needs no video writer and none of the upstream script's workarounds.

Three deliberate differences from the upstream script, each measured on a 4090
(docs/benchmark/inbetween/README.md):

- **Half precision.** Peak GPU memory 13.9 GB instead of 21.7 GB, same speed,
  visibly equivalent drafts. 21.7 GB leaves a 24 GB card no margin.
- **Two frames encoded, not sixteen.** Upstream encodes eight copies of each key
  frame and keeps the first and last. Encoding just the two is the same
  computation; in half precision the batch size moves the rounding (encoder
  outputs differ by 2 parts in 10,000), so a strip is a hair off what upstream's
  script would give for the same seed (mean 0.5 of 255) and is itself exactly
  repeatable.
- **No CLIP download.** The checkpoint already holds the text and image encoder
  weights, so the encoders are built bare and filled from it. Identical output.

Nothing here is imported at module load: torch and the upstream code come in
inside the loader, so the tool package stays CPU-importable (AGENTS.md §6).
"""
from __future__ import annotations

import inspect
import os
import random
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

#: What the model was trained to produce: sixteen frames, the two keys included.
FRAMES = 16
WIDTH, HEIGHT = 512, 320

#: The upstream commit the image checks out. A newer one is a new thing to test.
UPSTREAM_COMMIT = "b0c47ff339c5e5ec45b84d0c6587850f242d41ef"


def code_dir() -> Path:
    return Path(os.environ.get("HVYM_TOONCRAFTER_DIR", "/opt/tooncrafter"))


def weights_path() -> Path:
    explicit = os.environ.get("HVYM_TOONCRAFTER_WEIGHTS")
    if explicit:
        return Path(explicit)
    models = Path(os.environ.get("HVYM_MODELS_DIR", "/opt/models"))
    return models / "tooncrafter" / "model.fp16.safetensors"


class SamplerNotPatched(RuntimeError):
    """The upstream sampler still has its square-root defect."""


def _require_patched_sampler(sampler_cls: Any) -> None:
    """Refuse to serve with the unpatched sampler.

    Upstream computes `(1 - a_prev - sigma_t**2).sqrt()`. On the first step that
    value is zero in exact arithmetic and rounding makes it slightly negative for
    some step counts (15, 20, 25 and 35 of those tried), so every frame comes out
    black. The image patches it to `.clamp(min=0).sqrt()`; a checkout that lost
    the patch would hand artists black strips, so fail at load instead.
    """
    source = inspect.getsource(sampler_cls.p_sample_ddim)
    if "clamp(min=0).sqrt()" not in source:
        raise SamplerNotPatched(
            "lvdm/models/samplers/ddim.py is unpatched: expected "
            "'(1. - a_prev - sigma_t**2).clamp(min=0).sqrt()' (docs/tools/inbetween.md)"
        )


class ToonCrafter:
    """The loaded model and the one thing the tool asks of it."""

    def __init__(self, model: Any, device: str) -> None:
        self.model = model
        self.device = device
        # One generation at a time: the sampler seeds the global torch generator,
        # and two jobs would not fit in memory together anyway.
        self._lock = threading.Lock()

    def generate(
        self,
        image_a: Image.Image,
        image_b: Image.Image,
        *,
        prompt: str,
        seed: int,
        steps: int,
        stride: int,
        guidance: float,
        eta: float,
        rescale: float,
    ) -> np.ndarray:
        """Sixteen RGB frames, `uint8 [16, 320, 512, 3]`; first and last are the keys
        as the model re-renders them."""
        import torch
        from lvdm.models.samplers.ddim import DDIMSampler

        model = self.model
        param = next(model.parameters())
        on_gpu = param.device.type == "cuda"

        def tensor(img: Image.Image) -> Any:
            arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
            return torch.from_numpy(arr).permute(2, 0, 1)

        with self._lock:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if on_gpu:
                torch.cuda.manual_seed_all(seed)

            # [1, 3, 2, H, W]: the two key frames along the time axis.
            keys = torch.stack([tensor(image_a), tensor(image_b)], dim=1)[None]
            keys = keys.to(device=param.device, dtype=param.dtype)
            h, w = keys.shape[-2] // 8, keys.shape[-1] // 8

            with torch.no_grad(), torch.autocast("cuda", enabled=on_gpu):
                first = keys[:, :, 0]
                img_emb = model.image_proj_model(model.embedder(first))
                text_emb = model.get_learned_conditioning([prompt])
                cond = {"c_crossattn": [torch.cat([text_emb, img_emb], dim=1)]}

                flat = keys.permute(0, 2, 1, 3, 4).reshape(2, *keys.shape[1:2], *keys.shape[-2:])
                posterior, hidden = model.first_stage_model.encode(flat, return_hidden_states=True)
                # [(b t), c, h, w] -> [b, c, t, h, w] with b=1, t=2
                refs = [x.permute(1, 0, 2, 3)[None] for x in hidden]
                # The encoder's output is sampled, not taken at its mean. Upstream
                # draws that noise for all sixteen frames it encodes and keeps
                # the first and last; drawing the same sixteen and using those
                # two rows is what makes this port match it exactly.
                noise = torch.randn(FRAMES, *posterior.mean.shape[1:])[[0, FRAMES - 1]]
                z = model.get_first_stage_encoding(posterior, noise=noise).detach()
                z = z.permute(1, 0, 2, 3)[None]

                concat = torch.zeros(1, z.shape[1], FRAMES, h, w, device=z.device, dtype=z.dtype)
                concat[:, :, 0] = z[:, :, 0]
                concat[:, :, -1] = z[:, :, 1]
                cond["c_concat"] = [concat]

                uncond = None
                if guidance != 1.0:
                    if getattr(model, "uncond_type", "empty_seq") == "zero_embed":
                        uc_text = torch.zeros_like(text_emb)
                    else:
                        uc_text = model.get_learned_conditioning([""])
                    uc_img = model.image_proj_model(model.embedder(torch.zeros_like(first)))
                    uncond = {
                        "c_crossattn": [torch.cat([uc_text, uc_img], dim=1)],
                        "c_concat": [concat],
                    }

                channels = model.model.diffusion_model.out_channels
                samples, _ = DDIMSampler(model).sample(
                    S=steps,
                    conditioning=cond,
                    batch_size=1,
                    shape=(channels, FRAMES, h, w),
                    verbose=False,
                    unconditional_guidance_scale=guidance,
                    unconditional_conditioning=uncond,
                    eta=eta,
                    cfg_img=None,
                    mask=None,
                    x0=None,
                    fs=torch.tensor([stride], dtype=torch.long, device=z.device),
                    timestep_spacing="uniform_trailing",
                    guidance_rescale=rescale,
                    unconditional_conditioning_img_nonetext=None,
                )

                # As upstream: decode all sixteen, then decode again without the
                # second and second-to-last latents and take the two middle
                # frames from that pass.
                video = model.decode_first_stage(samples, ref_context=refs)
                index = list(range(FRAMES))
                del index[1]
                del index[-2]
                middle = model.decode_first_stage(samples[:, :, index], ref_context=refs)
                mid = FRAMES // 2
                video[:, :, mid - 1 : mid + 1] = middle[:, :, mid - 2 : mid]

            frames = (video[0].float().clamp(-1, 1) + 1) / 2 * 255
            return frames.permute(1, 2, 3, 0).round().to(torch.uint8).cpu().numpy()


def build_model() -> Any:
    """The network on the CPU, in half precision, with the baked weights loaded.

    Split from `load_tooncrafter` so the image build can prove the weights fit
    the architecture (`strict=True`) without a GPU and without widening 2.6
    billion parameters back to 32 bits on a 16 GB runner.
    """
    code = code_dir()
    weights = weights_path()
    if not (code / "lvdm").is_dir():
        raise FileNotFoundError(f"ToonCrafter code not found at {code} (HVYM_TOONCRAFTER_DIR)")
    if not weights.is_file():
        raise FileNotFoundError(f"ToonCrafter weights not found at {weights}")
    if str(code) not in sys.path:
        sys.path.insert(0, str(code))

    # lvdm/common.py reads `torch.utils.checkpoint` as an attribute without
    # importing it. Upstream's script gets away with it because something it
    # imports earlier happens to load the submodule; here nothing has.
    import torch.utils.checkpoint  # noqa: F401
    from lvdm.models.samplers.ddim import DDIMSampler
    from omegaconf import OmegaConf
    from safetensors.torch import load_file
    from utils.utils import instantiate_from_config

    _require_patched_sampler(DDIMSampler)

    config = OmegaConf.load(str(code / "configs" / "inference_512_v1.0.yaml")).model
    params = config["params"]
    # Gradient checkpointing is a training feature and breaks inference setups.
    params["unet_config"]["params"]["use_checkpoint"] = False
    # Build the encoders bare; their weights are in the checkpoint.
    params["cond_stage_config"]["params"]["version"] = None
    params["img_cond_stage_config"]["params"]["version"] = None

    model = instantiate_from_config(config)
    model.half()
    model.load_state_dict(load_file(str(weights), device="cpu"), strict=True)
    return model


def load_tooncrafter(device: str) -> ToonCrafter:
    """`ModelCache` loader: the model on `device`, ready to generate."""
    model = build_model()
    if not device.startswith("cuda"):
        # Half precision has no CPU kernels for much of this model. A CPU load is
        # only ever a build-time check that the weights fit the architecture.
        model.float()
    model.to(device)
    model.perframe_ae = True
    model.eval()
    return ToonCrafter(model, device)
