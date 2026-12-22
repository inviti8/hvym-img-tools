"""Front detection searches yaw as well as the six axis-aligned views.

TRELLIS.2 turns its subject to face forward, so the mesh does not sit at the
angle the drawing was made from. Projecting the art onto it as-is put the
drawing on a body in a different pose; a yaw sweep recovers the angle.

CPU-only: no torch, no weights.
"""
from __future__ import annotations

import numpy as np
import pytest
import trimesh

from hvym_img_tools.core.imageio import DEFAULT_MARGIN, DEFAULT_SIZE, fit_to_frame
from hvym_img_tools.tools.reangle.uvbake import (
    YAW_MIN_GAIN,
    _splat_mask,
    _splat_mask_fast,
    detect_front_view,
    front_planar_uv,
    rotate_about_axis,
)


def _figure() -> tuple[np.ndarray, np.ndarray]:
    """A standing body with one arm held out: tall in Z, asymmetric in X and Y,
    so its silhouette changes unmistakably as it turns."""
    body = trimesh.creation.box(extents=(0.30, 0.16, 1.0))
    arm = trimesh.creation.box(extents=(0.50, 0.08, 0.08))
    arm.apply_translation((0.35, 0.0, 0.25))
    pack = trimesh.creation.box(extents=(0.14, 0.22, 0.30))
    pack.apply_translation((-0.05, 0.18, 0.15))
    m = trimesh.util.concatenate([body, arm, pack]).subdivide().subdivide()
    return np.asarray(m.vertices, float), np.asarray(m.faces)


def _alpha_of(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """The drawing: this mesh seen along -Y, with X across and Z up."""
    from hvym_img_tools.core.meshops import densify

    pts = densify(vertices, faces, 200_000)
    mask = _splat_mask(pts[:, [0, 2]], DEFAULT_SIZE, DEFAULT_MARGIN)
    return (mask * 255).astype(np.uint8)


def test_a_turned_mesh_is_turned_back():
    vertices, faces = _figure()
    alpha = _alpha_of(vertices, faces)
    turned = rotate_about_axis(vertices, 2, 40.0)

    square = detect_front_view(turned, alpha, faces, yaw_search=False)
    found = detect_front_view(turned, alpha, faces)

    assert found.yaw_deg != 0.0, "a 40 degree turn must not be left alone"
    assert found.v_axis == 2
    assert found.silhouette_iou > square.silhouette_iou + YAW_MIN_GAIN
    assert found.silhouette_iou > 0.9, "turned back, it is the same silhouette"


def test_a_square_mesh_is_left_alone():
    vertices, faces = _figure()
    alpha = _alpha_of(vertices, faces)
    view = detect_front_view(vertices, alpha, faces)
    assert view.yaw_deg == 0.0
    assert view.silhouette_iou > 0.9


def test_a_box_is_not_turned_to_flatter_its_score():
    """The false positive that set YAW_MIN_GAIN: the splat is dilated, so a view
    slightly narrower than the truth outscores the truth by a few hundredths.
    The coarsest case measured (98 vertices, +0.052) is the one pinned here."""
    box = trimesh.creation.box(extents=(0.2, 0.6, 1.0)).subdivide().subdivide()
    vertices, faces = np.asarray(box.vertices, float), np.asarray(box.faces)
    px = fit_to_frame(vertices[:, [1, 2]], size=DEFAULT_SIZE, margin=DEFAULT_MARGIN)
    alpha = np.zeros((DEFAULT_SIZE, DEFAULT_SIZE), np.uint8)
    x0, y0 = px.min(0).astype(int); x1, y1 = px.max(0).astype(int)
    alpha[y0:y1 + 1, x0:x1 + 1] = 255
    assert detect_front_view(vertices, alpha, faces).yaw_deg == 0.0


def test_yaw_can_be_switched_off():
    vertices, faces = _figure()
    alpha = _alpha_of(vertices, faces)
    turned = rotate_about_axis(vertices, 2, 40.0)
    assert detect_front_view(turned, alpha, faces, yaw_search=False).yaw_deg == 0.0


def test_uvs_follow_the_turn():
    """The view's axes describe the mesh *after* the rotation, so the caller
    must turn the vertices before asking for UVs -- which is what the pipeline
    does. Done that way, the UVs land back on the drawing."""
    vertices, faces = _figure()
    alpha = _alpha_of(vertices, faces)
    turned = rotate_about_axis(vertices, 2, 40.0)
    view = detect_front_view(turned, alpha, faces)

    fixed = rotate_about_axis(turned, view.v_axis, view.yaw_deg)
    uv = front_planar_uv(fixed, view)
    px = np.column_stack([uv[:, 0] * (DEFAULT_SIZE - 1), (1 - uv[:, 1]) * (DEFAULT_SIZE - 1)]).astype(int)
    on_art = alpha[np.clip(px[:, 1], 0, DEFAULT_SIZE - 1), np.clip(px[:, 0], 0, DEFAULT_SIZE - 1)] > 12
    assert on_art.mean() > 0.97


def test_rotation_keeps_the_vertical_axis_and_the_shape():
    vertices, _ = _figure()
    turned = rotate_about_axis(vertices, 2, 33.0)
    assert np.allclose(turned[:, 2], vertices[:, 2])
    assert rotate_about_axis(vertices, 2, 0.0) is vertices, "zero is a no-op, not a copy"
    # Rigid: every pairwise distance survives. (Turning back is the inverse only
    # up to a shift, because the pivot is the bounding-box centre and the box
    # changes as the mesh turns.)
    i, j = np.arange(0, 100), np.arange(100, 200)
    assert np.allclose(np.linalg.norm(turned[i] - turned[j], axis=1),
                       np.linalg.norm(vertices[i] - vertices[j], axis=1))
    back = rotate_about_axis(turned, 2, -33.0)
    assert np.allclose(back - back.mean(0), vertices - vertices.mean(0), atol=1e-9)


def test_the_fast_splat_matches_the_original():
    """The sweep uses a shifted-OR dilation; it must rank candidates exactly as
    the splat BENCHMARK.md's numbers came from."""
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(60_000, 2)) * np.array([0.3, 1.0])
    a = _splat_mask(pts, DEFAULT_SIZE, DEFAULT_MARGIN)
    b = _splat_mask_fast(pts, DEFAULT_SIZE, DEFAULT_MARGIN)
    assert np.array_equal(a, b)
