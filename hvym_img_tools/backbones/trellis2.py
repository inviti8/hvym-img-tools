"""TRELLIS.2 backbone — microsoft/TRELLIS.2, MIT code and MIT weights.

Chosen on measurement (docs/benchmark/model_survey/README.md), one RTX 4090:

    alice1 (rendered drawing)   TRELLIS v1 lost the stick and bundle; this kept them
    chair / rock / character    99.99-100% one connected piece
    reangle silhouette IoU      0.791 / 0.700 against v1's 0.758 / 0.633, both
                                with the yaw search this backbone made necessary

Costs, measured with models resident: 7-10 s per drawing at 512, **16-19 GB of
VRAM**, 16 GB of weights. The 1024 cascade ran out of memory on a 24 GB card for
two of four subjects, so 512 is the default and the only mode sized for 24 GB.

Three things about it that are not like TRELLIS v1:

1. **It turns the subject to face forward.** The mesh does not sit at the angle
   the drawing was made from. `reangle` recovers that with a yaw search
   (`tools/reangle/uvbake.detect_front_view`); without it this backbone scores
   *worse* than v1.
2. **Its raw mesh cannot be decimated directly.** It is 1-6 M faces with heavy
   overlap: simplifying it as-is left 6,535 real vertices and a figure in
   shards. `_clean` rebuilds the surface first (narrow-band dual contouring,
   the same step upstream's exporter takes) and only then simplifies.
3. **Its appearance is a voxel grid of plain RGB**, not Gaussians. It is handed
   on as a `GaussianCloud` flagged `is_rgb`, so `core.gsbake` textures it with
   no rasteriser.

## What is deliberately not used

- **nvdiffrast** (NVIDIA research-only licence). Upstream's `o_voxel/__init__`
  imports `postprocess`, which imports it at module scope. Generation never
  calls it; the serving image must drop that one import (the recipe is
  docs/benchmark/model_survey/scripts/setup_pod_trellis2_no_nvdiffrast.sh) and
  this module never touches `o_voxel.postprocess`.
- **briaai/RMBG-2.0** (gated, CC BY-NC), which `pipeline.json` names for
  background removal. Replaced with the MIT BiRefNet upstream's own wrapper
  defaults to. It only runs for an opaque image; a matte with alpha skips it.

DINOv3 (Meta's own licence, gated) *is* required: it is the image encoder.

Every heavy import is inside a function so this module stays CPU-importable.
"""
from __future__ import annotations

import logging
import os
from typing import Any

from PIL import Image

from ..core.meshops import TARGET_FACES_DEFAULT
from . import register_backbone

log = logging.getLogger(__name__)

#: ModelCache key for the TRELLIS.2 pipeline.
TRELLIS2_MODEL_KEY = "trellis2"

TRELLIS2_REPO_ID = os.environ.get("TRELLIS2_REPO_ID", "microsoft/TRELLIS.2-4B")

#: MIT. Substituted for the gated, non-commercial RMBG-2.0.
REMBG_REPO_ID = os.environ.get("TRELLIS2_REMBG_REPO_ID", "ZhengPeng7/BiRefNet")

#: "512" is the only mode measured to fit 24 GB with models resident.
PIPELINE_TYPE = os.environ.get("TRELLIS2_PIPELINE_TYPE", "512")

#: Faces left after the rebuild. Above any caller's target, so the pipeline's
#: own `decimate` still decides the delivered count -- on a clean surface, where
#: it works.
CLEAN_FACES = int(os.environ.get("TRELLIS2_CLEAN_FACES", "40000"))


def load_trellis2(device: str) -> Any:
    """ModelCache loader for TRELLIS.2. Imports torch lazily, on purpose.

    Requires the TRELLIS.2 repo on `sys.path` (env `TRELLIS2_PATH`, default
    `/opt/TRELLIS.2`) and `HF_TOKEN` or baked weights for the gated DINOv3.
    """
    import sys

    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    repo = os.environ.get("TRELLIS2_PATH", "/opt/TRELLIS.2")
    if repo not in sys.path:
        sys.path.insert(0, repo)

    try:
        from trellis2.pipelines import Trellis2ImageTo3DPipeline
        from trellis2.pipelines import rembg as _rembg
    except ImportError as exc:  # pragma: no cover - environment-dependent
        missing = getattr(exc, "name", None)
        detail = (
            f"missing dependency {missing!r} (required by TRELLIS.2, not by us)"
            if missing and missing.split(".")[0] != "trellis2"
            else f"repo not found or not importable at {repo!r}"
        )
        raise RuntimeError(
            f"cannot import TRELLIS.2: {detail}. Underlying error: {exc}. "
            f"TRELLIS2_PATH={repo!r}. If the missing module is nvdiffrast, the "
            "image did not drop `postprocess` from o_voxel/__init__.py."
        ) from exc

    # pipeline.json hard-codes the gated model's name; the wrapper class is the
    # only seam. Patched once, idempotently.
    if not getattr(_rembg.BiRefNet, "_hvym_patched", False):
        _orig_init = _rembg.BiRefNet.__init__

        def _init(self, model_name: str = REMBG_REPO_ID) -> None:
            _orig_init(self, REMBG_REPO_ID)
            # BiRefNet ships half-precision weights and the wrapper feeds it
            # float32: "Input type (float) and bias type (Half)".
            self.model.float()

        _rembg.BiRefNet.__init__ = _init
        _rembg.BiRefNet._hvym_patched = True

    pipe = Trellis2ImageTo3DPipeline.from_pretrained(TRELLIS2_REPO_ID)
    # Upstream defaults to shuttling models between CPU and GPU. Measured, that
    # is 13-19 s warm and 25-128 s at 1024, against 7-10 s resident.
    pipe.low_vram = os.environ.get("TRELLIS2_LOW_VRAM", "0") == "1"

    # transformers 5.x moved DINOv3's blocks under an encoder (`.model.layer`);
    # TRELLIS.2's extractor still iterates `.layer`.
    dino = pipe.image_cond_model.model
    if not hasattr(dino, "layer") and hasattr(getattr(dino, "model", None), "layer"):
        dino.layer = dino.model.layer

    if device.startswith("cuda"):
        pipe.cuda()
    log.info("TRELLIS.2 loaded on %s from %s (pipeline_type=%s, low_vram=%s)",
             device, TRELLIS2_REPO_ID, PIPELINE_TYPE, pipe.low_vram)
    return pipe


def _as_trellis2_input(image: Image.Image) -> Image.Image:
    """RGBA carrying real transparency passes through; anything else -> RGB.

    Same branch as TRELLIS v1: an alpha that is not uniformly opaque is used as
    the matte, otherwise the pipeline runs its own background removal.
    """
    if image.mode == "RGBA":
        low, _high = image.getchannel("A").getextrema()
        if low < 255:
            return image
    return image.convert("RGB")


def _clean(raw: Any, target_faces: int) -> tuple[Any, Any]:
    """Rebuild the raw surface, then simplify. Returns `(vertices, faces)` tensors.

    The geometry half of upstream's `o_voxel.postprocess.to_glb`, which is all
    `cumesh` (MIT) and stops before that function reaches for nvdiffrast.
    """
    import cumesh
    import torch

    vertices = raw.vertices.cuda()
    faces = raw.faces.cuda()

    mesh = cumesh.CuMesh()
    mesh.init(vertices, faces)
    mesh.fill_holes(max_hole_perimeter=3e-2)
    vertices, faces = mesh.read()
    bvh = cumesh.cuBVH(vertices, faces)

    # The volume is the unit cube centred on the origin (`origin` is -0.5).
    resolution = int(round(1.0 / float(raw.voxel_size)))
    band = 1
    mesh.init(*cumesh.remeshing.remesh_narrow_band_dc(
        vertices, faces,
        center=torch.zeros(3, device=vertices.device),
        scale=(resolution + 3 * band) / resolution,
        resolution=resolution,
        band=band,
        project_back=0,
        verbose=False,
        bvh=bvh,
    ))
    mesh.simplify(target_faces, verbose=False)
    return mesh.read()


class Trellis2Backbone:
    """Wraps a warm TRELLIS.2 pipeline as a `Backbone`."""

    def __init__(self, model: Any) -> None:
        self._pipe = model

    def reconstruct(self, image: Image.Image, *, seed: int = 0, **_: Any) -> Any:
        """Drawing -> `trimesh.Trimesh`, untextured, already rebuilt and under
        `CLEAN_FACES`. Z-up, like TRELLIS v1.

        Surplus keywords (`mc_resolution`) are ignored, as in every backbone.
        """
        mesh, _ = self._run(image, seed=seed, appearance=False)
        return mesh

    def reconstruct_appearance(self, image: Image.Image, *, seed: int = 0, **_: Any):
        """Drawing -> `(trimesh.Trimesh, GaussianCloud)`.

        The cloud is the model's decoded base colour, one sample per occupied
        voxel. Metallic, roughness and alpha are decoded too and dropped: the
        texture is 2D artwork and gets the same unlit material as everything
        else here (`core.meshops.textured_glb`).
        """
        return self._run(image, seed=seed, appearance=True)

    def _run(self, image: Image.Image, *, seed: int, appearance: bool):
        import numpy as np
        import torch
        import trimesh

        from ..core.gsbake import GaussianCloud

        out = self._pipe.run(_as_trellis2_input(image), seed=seed, pipeline_type=PIPELINE_TYPE)
        if not out:
            raise RuntimeError("TRELLIS.2 returned no mesh")
        raw = out[0]
        faces_raw = int(raw.faces.shape[0])

        cloud = None
        if appearance:
            voxel = float(raw.voxel_size)
            origin = raw.origin.detach().float().cpu().numpy().astype(np.float64)
            coords = raw.coords.detach().cpu().numpy().astype(np.float64)
            rgb = raw.attrs[:, raw.layout["base_color"]].detach().float().clamp(0, 1).cpu().numpy()
            cloud = GaussianCloud(
                # Voxel centres. The half-voxel offset is an assumption about
                # upstream's sampling convention; it is 0.001 of the figure's
                # height at 512 and was not isolated.
                xyz=origin + (coords + 0.5) * voxel,
                features_dc=rgb,
                opacity=np.ones(len(rgb), np.float32),
                is_rgb=True,
                spacing=voxel,
            )

        vertices, faces = _clean(raw, CLEAN_FACES)
        mesh = trimesh.Trimesh(
            vertices=vertices.detach().float().cpu().numpy(),
            faces=faces.detach().cpu().numpy(),
            process=False,
        )
        del raw, out
        torch.cuda.empty_cache()
        log.info("TRELLIS.2: %d raw faces -> %d after rebuild%s", faces_raw, len(mesh.faces),
                 f", {len(cloud)} colour voxels" if cloud is not None else "")
        return mesh, cloud


register_backbone(
    "trellis2",
    Trellis2Backbone,
    model_key=TRELLIS2_MODEL_KEY,
    # Rebuilt to CLEAN_FACES above; 20k is the same delivered budget as v1.
    default_target_faces=TARGET_FACES_DEFAULT,
)
