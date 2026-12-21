"""`MeshTool` — sketch to an untextured 3D reference (docs/tools/mesh.md).

The counterpart to `reangle`, not a variant of it. Reangle moves the artist's
own pixels onto a proxy; this returns bare geometry for them to orbit and draw
over, and to keep in a library and reuse across frames.

Untextured on purpose: the surface gets drawn over, so generating one is work
the artist throws away — and dropping it keeps the tool MIT end to end, where
generative texturing would have brought Stable Diffusion's OpenRAIL-M licence
with it (docs/tools/hallucinate.md records that decision).
"""
from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, Field

from ...backbones import backbone_names, get_backbone, model_key_for, warm_kernels
from ...backbones.trellis import TRELLIS_MODEL_KEY, load_trellis
from ...backbones.trellis2 import TRELLIS2_MODEL_KEY, load_trellis2
from ...core.tool import Context, FileBytes, MediaResponse, Tool
from .pipeline import TARGET_FACES_DEFAULT, run_pipeline


#: Operator override, read per request. An image sets this to the backbone whose
#: weights it carries, which is what moves `mesh` and
#: `reangle` to a new backbone together rather than one at a time.
BACKBONE_ENV = "HVYM_MESH_BACKBONE"

#: What ships when nothing says otherwise.
SHIPPING_BACKBONE = "trellis"


def default_backbone() -> str:
    """The backbone this worker uses when the request does not name one."""
    return os.environ.get(BACKBONE_ENV) or SHIPPING_BACKBONE


class MeshInput(BaseModel):
    """Multipart: the sketch, plus how much geometry to keep."""

    image: FileBytes = Field(description="Rough sketch (PNG/JPEG), any size or background")
    detail: Literal["standard", "high", "ultra"] = Field(
        default="standard",
        description=(
            "How much detail the model generates. **TRELLIS.2 only** -- TRELLIS "
            "v1 has one resolution and rejects anything but 'standard'. "
            "'standard' generates at 512 and delivers 20k faces (~8 s, 0.3 MB): "
            "a face is a smooth mask. 'high' generates at 1024 and delivers "
            "100k (~15 s, 1.7 MB): eyes, hair strands, straps. 'ultra' "
            "generates at 1536 and delivers 200k (~25-55 s, 3.4 MB): finer hair "
            "and folds. Measured on rendered drawings; a line-art chair came "
            "back rougher at 'high' than at 'standard' "
            "(docs/benchmark/model_survey/README.md)."
        ),
    )
    target_faces: int | None = Field(
        default=None,
        ge=2_000,
        le=500_000,
        description=(
            "Faces delivered, an absolute count so the response size is "
            "predictable. Left unset it follows `detail`: 20k, 100k or 200k. "
            "The file grows linearly, about 1.7 MB per 100k. Faces only "
            "preserve what was generated: 20k is visibly faceted, 100k is not, "
            "and past 100k nothing more shows at 'standard'."
        ),
    )
    seed: int = Field(
        default=0,
        ge=0,
        le=2**31 - 1,
        description=(
            "Fixed by default so a sketch is reproducible and cacheable. Change "
            "it to reroll."
        ),
    )
    backbone: str = Field(
        default_factory=default_backbone,
        description=(
            "Reconstruction backbone: 'trellis' or 'trellis2'. Both MIT. A field "
            "rather than a server-side switch so it is part of the cache key: "
            "the same sketch through a different model is a different mesh. A "
            "backbone this worker has no weights for is rejected."
        ),
    )
    texture: Literal["none", "color", "gaussian", "cloud"] = Field(
        default="none",
        description=(
            "'none' returns bare geometry, which is the tool's contract and its "
            "default. 'color' bakes the appearance the backbone decoded from "
            "the drawing onto a UV atlas; it is meant for a coloured, rendered "
            "drawing, and line art comes back black or mottled "
            "(docs/benchmark/model_survey/README.md). 'gaussian' is the same "
            "request under its original name: it bakes the appearance TRELLIS already decoded "
            "from the sketch onto a UV atlas -- no second model, no extra "
            "weights, and still MIT (docs/tools/mesh.md §6). Evaluation-grade: "
            "it exists to be looked at before anything depends on it. "
            "'cloud' returns the raw gaussian plus the mesh as an .npz rather "
            "than a .glb, so the bake can be re-run offline at any resolution "
            "without paying another cold start."
        ),
    )
    texture_size: int = Field(
        default=1024,
        ge=256,
        le=4096,
        description="Atlas resolution. Ignored unless `texture` is set.",
    )
    field_resolution: int | None = Field(
        default=None,
        ge=32,
        le=4096,
        description=(
            "Colour-field voxel resolution across the mesh's longest axis. "
            "Left unset it is derived from the atlas's own texel density, which "
            "is the right answer -- a fixed 256 under-resolved a head by 7.7x "
            "and made the first bake unreadable "
            "(docs/benchmark/gaussian_bake/README.md). Set it only to reproduce "
            "a specific measurement."
        ),
    )


class MeshTool(Tool):
    name = "mesh"
    summary = "Sketch → untextured 3D reference mesh to draw over"
    # 0.4.0: a transparent drawing keeps its alpha instead of being flattened
    #        onto whatever its hidden pixels held, and `backbone` joins the
    #        request. The first changes the mesh for any transparent input.
    # 0.5.0: `detail` joins the request and `target_faces` follows it when
    #        unset. Textures take samples in proportion to the atlas.
    version = "0.5.0"

    InputModel = MeshInput
    OutputModel = MediaResponse  # binary .glb

    def model_loaders(self) -> dict[str, object]:
        """Every backbone this tool can serve; `models_needed` warms only one."""
        return {TRELLIS_MODEL_KEY: load_trellis, TRELLIS2_MODEL_KEY: load_trellis2}

    def models_needed(self) -> list[str]:
        """Warm the default backbone only. No image carries both sets of
        weights, and warming the absent one would fail the worker at startup."""
        return [model_key_for(default_backbone())]

    def warmup(self, ctx: Context) -> None:
        """Run one tiny reconstruction so CUDA/spconv kernels initialise here.

        Measured on the live endpoint: a worker with warm *models* still took
        ~57s on its first real job and 4.1s on the next. That 14x cliff is
        kernel initialisation, and an artist should never be the one to pay it.

        Deduplicated by model identity in `warm_kernels`, because `reangle` may
        be sharing this worker and the same TRELLIS pipeline.
        """
        name = default_backbone()
        key = model_key_for(name)
        warm_kernels(get_backbone(name, ctx.models.get(key)), key)

    def run(self, req: MeshInput, ctx: Context) -> MediaResponse:
        # Declared in model_loaders, so this is a dict lookup rather than the
        # ~14s pipeline load.
        model_key = model_key_for(req.backbone)
        try:
            model = ctx.models.get(model_key)
        except KeyError as exc:
            raise RuntimeError(
                f"backbone {req.backbone!r} needs model {model_key!r}, which this "
                f"worker does not carry. Ask for one of {backbone_names()}."
            ) from exc
        backbone = get_backbone(req.backbone, model)
        result = run_pipeline(
            req.image,
            backbone=backbone,
            target_faces=req.target_faces,
            seed=req.seed,
            detail=req.detail,
            texture=req.texture,
            texture_size=req.texture_size,
            field_resolution=req.field_resolution,
        )
        if req.texture == "cloud":
            return MediaResponse(
                data=result.glb,
                media_type="application/octet-stream",
                filename="appearance.npz",
            )
        return MediaResponse(
            data=result.glb,
            media_type="model/gltf-binary",
            filename="reference.glb",
        )
