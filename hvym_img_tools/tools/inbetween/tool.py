"""`InbetweenTool` — draft frames between two key poses (docs/tools/inbetween.md).

Tool #4. Inkternity sends two drawings from a flip-book layer group and gets back
draft in-betweens to draw over. The model is ToonCrafter (CUHK and Tencent AI Lab).

What the drafts are, so nobody reads more into them: the figure usually stays
whole, the motion is the model's own invention, and large limb swings sometimes
grow extra limbs or scribbles. A different seed gives a different draft, and that
is the artist's main control. **Read the licence section of the doc before
shipping this anywhere new.**
"""
from __future__ import annotations

import io
from typing import Any

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field, field_validator

from ...core.tool import Context, FileBytes, MediaResponse, Tool
from .tooncrafter import FRAMES, HEIGHT, WIDTH, load_tooncrafter

#: ModelCache key.
TOONCRAFTER = "tooncrafter"

#: Frames the model generates between the two keys.
BETWEEN = FRAMES - 2

#: Sampling settings, fixed by the sweep in docs/benchmark/inbetween/README.md.
#: They are part of what a cached strip means, so changing one bumps `version`.
STEPS = 25          # 20 to 30 look like the model's default 50; 10.9 s on a 4090
GUIDANCE = 7.5      # 1 breaks the lines, 10 adds scribbles
ETA = 1.0
RESCALE = 0.7
DEFAULT_MOTION = 10  # ToonCrafter's frame stride; no setting was consistently better


def _key_frame(data: bytes) -> bytes:
    """Reject anything that is not a decodable 512x320 picture, as a 422."""
    try:
        with Image.open(io.BytesIO(data)) as img:
            size = img.size
            img.load()
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"not a readable image ({type(exc).__name__})") from exc
    if size != (WIDTH, HEIGHT):
        raise ValueError(
            f"key frames must be {WIDTH}x{HEIGHT}, got {size[0]}x{size[1]}; "
            "the client fits the drawing so it can map the drafts back"
        )
    return data


class InbetweenInput(BaseModel):
    """Multipart: two key frames and how many drafts to return."""

    image_a: FileBytes = Field(description=f"First key frame, {WIDTH}x{HEIGHT}, on white.")
    image_b: FileBytes = Field(description="Second key frame, same size.")
    frames: int = Field(
        default=3, ge=1, le=BETWEEN,
        description=(
            f"In-betweens wanted. The model always generates {BETWEEN} between the "
            "keys; this picks that many, evenly spaced."
        ),
    )
    seed: int = Field(
        default=0, ge=0, le=2**31 - 1,
        description=(
            "Fixed seed: reproducible and cacheable. A different seed is a different "
            "draft, which is how a client asks for another try."
        ),
    )
    motion: int = Field(
        default=DEFAULT_MOTION, ge=1, le=30,
        description="ToonCrafter's frame stride. Leave it out; the sweep found no better value.",
    )
    prompt: str = Field(
        default="", max_length=200,
        description=(
            "Optional description of the subject and action ('a line drawing of a "
            "horse trotting'). Empty keeps the motion smallest. It is a caption, not "
            "an instruction."
        ),
    )

    @field_validator("image_a", "image_b")
    @classmethod
    def _sized(cls, v: bytes) -> bytes:
        return _key_frame(v)

    @field_validator("prompt")
    @classmethod
    def _trimmed(cls, v: str) -> str:
        return v.strip()


def pick_frames(count: int) -> list[int]:
    """Indices, into the sixteen generated frames, of `count` evenly spaced
    in-betweens. Never a key frame (0 or 15), never a repeat, always ascending."""
    if not 1 <= count <= BETWEEN:
        raise ValueError(f"count must be 1..{BETWEEN}, got {count}")
    step = (FRAMES - 1) / (count + 1)
    return [int(step * (i + 1) + 0.5) for i in range(count)]


def on_white(data: bytes) -> Image.Image:
    """Decode to RGB. Transparency is laid over white: the model was trained on
    opaque frames, and a transparent drawing decoded straight to RGB is black."""
    img = Image.open(io.BytesIO(data))
    if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
        img = img.convert("RGBA")
        base = Image.new("RGBA", img.size, (255, 255, 255, 255))
        return Image.alpha_composite(base, img).convert("RGB")
    return img.convert("RGB")


def strip(frames: np.ndarray) -> bytes:
    """The chosen frames side by side, left to right in time order, as one PNG."""
    sheet = Image.new("RGB", (WIDTH * len(frames), HEIGHT), "white")
    for i, frame in enumerate(frames):
        sheet.paste(Image.fromarray(frame), (i * WIDTH, 0))
    buf = io.BytesIO()
    sheet.save(buf, format="PNG")
    return buf.getvalue()


class InbetweenTool(Tool):
    name = "inbetween"
    summary = "Draft in-between frames from two key poses (ToonCrafter)"
    version = "0.1.0"
    InputModel = InbetweenInput
    OutputModel = MediaResponse

    def model_loaders(self) -> dict[str, Any]:
        return {TOONCRAFTER: load_tooncrafter}

    def _generate(self, ctx: Context, a: Image.Image, b: Image.Image, **kw: Any) -> np.ndarray:
        settings = {"steps": STEPS, "guidance": GUIDANCE, "eta": ETA, "rescale": RESCALE} | kw
        return ctx.models.get(TOONCRAFTER).generate(a, b, **settings)

    def warmup(self, ctx: Context) -> None:
        # Two steps is enough to initialise every kernel the real job uses,
        # including both decoder passes.
        blank = Image.new("RGB", (WIDTH, HEIGHT), "white")
        self._generate(ctx, blank, blank, prompt="", seed=0, stride=DEFAULT_MOTION, steps=2)

    def run(self, req: InbetweenInput, ctx: Context) -> MediaResponse:
        frames = self._generate(
            ctx, on_white(req.image_a), on_white(req.image_b),
            prompt=req.prompt, seed=req.seed, stride=req.motion,
        )
        if frames.shape != (FRAMES, HEIGHT, WIDTH, 3):
            raise RuntimeError(f"model returned frames of shape {frames.shape}")
        chosen = frames[pick_frames(req.frames)]
        return MediaResponse(data=strip(chosen), media_type="image/png", filename="inbetween.png")
