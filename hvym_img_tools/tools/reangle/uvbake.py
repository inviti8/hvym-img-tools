"""Front-projected UV bake → embedded-texture `.glb`.

The mesh must carry a UV atlas of the artist's **original** drawing, never the
backbone's own predicted texture — that is the soft, style-lost version and must
never appear on the style path (REANGLE_PIPELINE.md §7.4).

The front axis is detected empirically, not assumed. TripoSR's happens to be +X
(image plane = Y,Z), and assuming the conventional (X,Y) silently projects the
art onto the mesh **from the side** — a bug this module exists to prevent
(BENCHMARK.md §5.5).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from PIL import Image

from ...core.imageio import DEFAULT_MARGIN, DEFAULT_SIZE, fit_to_frame
# Re-exported: both live in core so `core.gsbake` can share the sampler
# without core importing a tool. Callers still import them from here.
from ...core.meshops import MIN_SPLAT_POINTS, densify, textured_glb  # noqa: F401

log = logging.getLogger(__name__)


@dataclass(slots=True)
class FrontView:
    """Which mesh axes face the camera, and how well the projection lines up."""

    h_axis: int          # mesh axis mapped to image x
    v_axis: int          # mesh axis mapped to image y
    d_axis: int          # mesh axis used as depth
    sign: int            # +1/-1 flip on the horizontal axis
    silhouette_iou: float
    #: Rotation about `v_axis`, in degrees, that turns the mesh to the angle the
    #: drawing was made from. Apply it with `rotate_about_axis` **before**
    #: `front_planar_uv`; the axes above describe the mesh after that rotation.
    yaw_deg: float = 0.0

    @property
    def plane(self) -> tuple[int, int]:
        return self.h_axis, self.v_axis


def _splat_mask(points: np.ndarray, size: int, margin: float, radius: int = 2) -> np.ndarray:
    """Cheap dilated point-splat silhouette — for axis scoring only.

    Deliberately not a full raster: this runs 6× and only needs to rank
    candidates, so a dense z-buffer here would be wasted work.
    """
    px = fit_to_frame(points, size=size, margin=margin).astype(np.int32)
    mask = np.zeros((size, size), bool)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            mask[np.clip(px[:, 1] + dy, 0, size - 1), np.clip(px[:, 0] + dx, 0, size - 1)] = True
    return mask


#: A yaw is only adopted when it beats the axis-aligned view by this much IoU.
#: The bar is high on purpose. The splat is dilated, so every mask is a couple
#: of pixels fatter than the shape it stands for, and a view that is slightly
#: *narrower* than the truth scores better than the truth. A box seen square-on
#: "improves" by turning 40-50 degrees: +0.015 when densely sampled, +0.052 at
#: 98 vertices. Real misalignment is not subtle -- the TRELLIS.2 drawings this
#: was built on gained 0.17-0.20 -- so the bar sits above the artefact and well
#: below the signal. It does leave small true turns alone (TripoSR's character
#: was 5 degrees and +0.029 off).
YAW_MIN_GAIN = 0.06

#: Coarse sweep, then a fine pass around its winner.
_YAW_COARSE = tuple(range(-90, 91, 5))
_YAW_FINE = (-4, -3, -2, -1, 1, 2, 3, 4)


def rotate_about_axis(vertices: np.ndarray, axis: int, degrees: float) -> np.ndarray:
    """Rotate about one mesh axis, through the bounding-box centre.

    The centre is a convenience, not a requirement: every consumer here
    re-normalises with `fit_to_frame`, so a translation changes nothing.
    """
    if not degrees:
        return vertices
    a, b = (i for i in range(3) if i != axis)
    out = np.array(vertices, dtype=float, copy=True)
    t = np.radians(degrees)
    ca = (out[:, a].min() + out[:, a].max()) / 2.0
    cb = (out[:, b].min() + out[:, b].max()) / 2.0
    x, y = out[:, a] - ca, out[:, b] - cb
    out[:, a] = x * np.cos(t) - y * np.sin(t) + ca
    out[:, b] = x * np.sin(t) + y * np.cos(t) + cb
    return out


def _splat_mask_fast(points: np.ndarray, size: int, margin: float, radius: int = 2) -> np.ndarray:
    """`_splat_mask` for the yaw sweep: one write, then a shifted-OR dilation.

    Identical to `_splat_mask` whenever no point sits within `radius` of the
    frame edge, which `margin` guarantees. Kept separate so the axis-aligned
    scores BENCHMARK.md recorded still come from the original, untouched.
    """
    px = fit_to_frame(points, size=size, margin=margin).astype(np.int32)
    seed = np.zeros((size, size), bool)
    seed[np.clip(px[:, 1], 0, size - 1), np.clip(px[:, 0], 0, size - 1)] = True
    mask = np.zeros_like(seed)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            ys = slice(max(dy, 0), size + min(dy, 0)); yd = slice(max(-dy, 0), size + min(-dy, 0))
            xs = slice(max(dx, 0), size + min(dx, 0)); xd = slice(max(-dx, 0), size + min(-dx, 0))
            mask[ys, xs] |= seed[yd, xd]
    return mask


def _best_upright_view(vertices, silhouette, v_axis, size, margin, splat):
    """Best of the four views that keep `v_axis` vertical: (d_axis, sign, iou)."""
    best = None
    for d_axis in range(3):
        if d_axis == v_axis:
            continue
        others = [i for i in range(3) if i != d_axis]
        if others[1] != v_axis:
            continue
        for sign in (1, -1):
            plane = vertices[:, others].copy()
            if sign < 0:
                plane[:, 0] = -plane[:, 0]
            mask = splat(plane, size, margin)
            union = (mask | silhouette).sum()
            iou = float((mask & silhouette).sum() / union) if union else 0.0
            if best is None or iou > best[2]:
                best = (d_axis, sign, iou)
    return best


def detect_front_view(
    vertices: np.ndarray,
    alpha: np.ndarray,
    faces: np.ndarray | None = None,
    *,
    size: int = DEFAULT_SIZE,
    margin: float = DEFAULT_MARGIN,
    yaw_search: bool = True,
) -> FrontView:
    """Pick the view whose silhouette best matches the artist's matte.

    Backbone-agnostic: swap TripoSR for InstantMesh and this still finds the
    front instead of inheriting a hard-coded convention. Pass `faces` so coarse
    meshes are densified before scoring.

    Two stages. The six axis-aligned views first, exactly as before. Then, with
    `yaw_search`, a sweep of rotations about the vertical axis, because a
    backbone is free to turn its subject: TRELLIS.2 returns a figure drawn in
    three-quarter view facing straight ahead, and projecting the art onto that
    lands it on a body in a different pose. Measured on two drawings, the sweep
    took TRELLIS.2 from 0.623 to 0.791 and from 0.517 to 0.700, and lifted every
    other backbone too (docs/benchmark/model_survey/README.md).
    """
    # The matte may be baked at any texture resolution (2048 by default), but
    # front detection is a coarse silhouette-overlap score that gains nothing
    # from it -- and splatting at 2048 would be 16x the work. Match the mask's
    # own size so the two are comparable, and so this keeps producing exactly
    # the scores BENCHMARK.md measured at 512.
    if alpha.shape[:2] != (size, size):
        alpha = np.asarray(
            Image.fromarray(alpha).resize((size, size), Image.BILINEAR)
        )
    silhouette = alpha > 12
    vertices = densify(vertices, faces, MIN_SPLAT_POINTS)
    best: FrontView | None = None
    for d_axis in range(3):
        others = [i for i in range(3) if i != d_axis]
        for sign in (1, -1):
            plane = vertices[:, others].copy()
            if sign < 0:
                plane[:, 0] = -plane[:, 0]
            mask = _splat_mask(plane, size, margin)
            union = (mask | silhouette).sum()
            iou = float((mask & silhouette).sum() / union) if union else 0.0
            if best is None or iou > best.silhouette_iou:
                best = FrontView(
                    h_axis=others[0], v_axis=others[1], d_axis=d_axis,
                    sign=sign, silhouette_iou=iou,
                )
    assert best is not None

    if yaw_search:
        up = best.v_axis
        top = (best.silhouette_iou, 0.0, best.d_axis, best.sign)

        def _try(deg: float) -> None:
            nonlocal top
            turned = rotate_about_axis(vertices, up, deg)
            found = _best_upright_view(turned, silhouette, up, size, margin, _splat_mask_fast)
            if found is not None and found[2] > top[0]:
                top = (found[2], float(deg), found[0], found[1])

        for deg in _YAW_COARSE:
            if deg:
                _try(deg)
        centre = top[1]
        if centre:
            for delta in _YAW_FINE:
                _try(centre + delta)

        if top[1] and top[0] >= best.silhouette_iou + YAW_MIN_GAIN:
            _iou, deg, d_axis, sign = top
            h_axis = next(i for i in range(3) if i not in (d_axis, up))
            # Re-score with the original splat so the reported IoU is the same
            # metric as an axis-aligned result, not the sweep's approximation.
            plane = rotate_about_axis(vertices, up, deg)[:, [h_axis, up]].copy()
            if sign < 0:
                plane[:, 0] = -plane[:, 0]
            mask = _splat_mask(plane, size, margin)
            union = (mask | silhouette).sum()
            iou = float((mask & silhouette).sum() / union) if union else 0.0
            if iou >= best.silhouette_iou + YAW_MIN_GAIN:
                log.info("yaw search: %+.0f deg lifts IoU %.3f -> %.3f",
                         deg, best.silhouette_iou, iou)
                best = FrontView(h_axis=h_axis, v_axis=up, d_axis=d_axis, sign=sign,
                                 silhouette_iou=iou, yaw_deg=deg)

    log.info(
        "front view: image=(axis%d, axis%d) depth=axis%d sign=%+d yaw=%+.0f IoU=%.3f",
        best.h_axis, best.v_axis, best.d_axis, best.sign, best.yaw_deg, best.silhouette_iou,
    )
    return best


def front_planar_uv(
    vertices: np.ndarray,
    view: FrontView,
    *,
    size: int = DEFAULT_SIZE,
    margin: float = DEFAULT_MARGIN,
) -> np.ndarray:
    """UVs that sample the original art as seen from the front.

    REANGLE_PIPELINE.md §7.5 "simplest": front-facing geometry gets crisp art;
    back faces mirror-smear, which the angle window hides.
    """
    plane = vertices[:, [view.h_axis, view.v_axis]].copy()
    if view.sign < 0:
        plane[:, 0] = -plane[:, 0]
    px = fit_to_frame(plane, size=size, margin=margin)
    uv = px / (size - 1)
    uv[:, 1] = 1.0 - uv[:, 1]  # glTF UV origin is bottom-left
    return np.clip(uv, 0.0, 1.0)


def bake_glb(vertices: np.ndarray, faces: np.ndarray, uv: np.ndarray, art: Image.Image) -> bytes:
    """Export an embedded-texture `.glb` so `load_from_memory` gets everything.

    Thin wrapper: the export itself moved to `core.meshops` once `mesh` needed
    the same one, including the unlit-ish material (§3 — never add fake 3D
    shading over artwork that already carries the artist's own).
    """
    return textured_glb(vertices, faces, uv, art)
