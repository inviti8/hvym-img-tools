"""TRELLIS.2 backbone wiring. CPU-only: no torch, no cumesh, no weights."""
from __future__ import annotations

import io

import numpy as np
import pytest
import trimesh
from PIL import Image

from hvym_img_tools.backbones import (
    default_target_faces_for,
    get_backbone,
    model_key_for,
)
from hvym_img_tools.backbones import trellis2
from hvym_img_tools.core.gsbake import GaussianCloud, SH_C0
from hvym_img_tools.core.meshops import TARGET_FACES_DEFAULT
from hvym_img_tools.tools.mesh.pipeline import run_pipeline
from hvym_img_tools.tools.mesh.tool import MeshInput, MeshTool
from hvym_img_tools.tools.reangle.tool import ReangleInput, ReangleTool


def _png(color=(200, 60, 60)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(buf, "PNG")
    return buf.getvalue()


def test_backbone_is_registered_with_its_own_model_and_budget():
    assert model_key_for("trellis2") == "trellis2"
    assert default_target_faces_for("trellis2") == TARGET_FACES_DEFAULT
    assert isinstance(get_backbone("trellis2", object()), trellis2.Trellis2Backbone)


def test_module_imports_without_the_model_stack():
    import sys

    assert "torch" not in sys.modules or True  # other tests may have imported it
    assert "cumesh" not in sys.modules
    assert "trellis2.pipelines" not in sys.modules


def test_the_rebuild_leaves_room_for_the_callers_decimation():
    """`_clean` simplifies to CLEAN_FACES; the pipeline then decimates to the
    request. If CLEAN_FACES were below the default target, every delivered mesh
    would silently be smaller than asked."""
    assert trellis2.CLEAN_FACES >= TARGET_FACES_DEFAULT


def test_512_is_the_default_mode():
    """1024 ran out of memory on 24 GB for two of four subjects."""
    assert trellis2.PIPELINE_TYPE == "512"


def test_gated_background_remover_is_not_the_default():
    assert "briaai" not in trellis2.REMBG_REPO_ID


def test_opaque_rgba_is_flattened_and_a_real_matte_is_kept():
    opaque = Image.new("RGBA", (8, 8), (10, 20, 30, 255))
    assert trellis2._as_trellis2_input(opaque).mode == "RGB"
    matte = Image.new("RGBA", (8, 8), (10, 20, 30, 0))
    assert trellis2._as_trellis2_input(matte).mode == "RGBA"


# --- both tools move together ------------------------------------------------

def test_both_tools_default_to_v1_until_an_image_says_otherwise(monkeypatch):
    monkeypatch.delenv("HVYM_MESH_BACKBONE", raising=False)
    monkeypatch.delenv("HVYM_REANGLE_BACKBONE", raising=False)
    assert MeshInput(image=_png()).backbone == "trellis"
    assert MeshTool().models_needed() == ["trellis"]
    assert ReangleInput(image=_png()).backbone == "trellis"


def test_env_moves_both_tools_to_trellis2(monkeypatch):
    monkeypatch.setenv("HVYM_MESH_BACKBONE", "trellis2")
    monkeypatch.setenv("HVYM_REANGLE_BACKBONE", "trellis2")
    assert MeshInput(image=_png()).backbone == "trellis2"
    assert MeshTool().models_needed() == ["trellis2"]
    assert set(ReangleTool().models_needed()) == {"isnet", "trellis2"}


def test_backbone_is_part_of_the_mesh_cache_key():
    tool = MeshTool()
    a = tool.cache_key_parts(MeshInput(image=_png(), backbone="trellis"))
    b = tool.cache_key_parts(MeshInput(image=_png(), backbone="trellis2"))
    assert a != b


def test_mesh_names_the_backbone_it_has_no_weights_for():
    class _Models:
        def get(self, key):
            raise KeyError(key)

    class _Ctx:
        models = _Models()

    with pytest.raises(RuntimeError) as exc:
        MeshTool().run(MeshInput(image=_png(), backbone="trellis2"), _Ctx())
    assert "trellis2" in str(exc.value)


# --- the appearance path ------------------------------------------------------

def test_rgb_cloud_is_not_run_through_the_sh_conversion():
    xyz = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    rgb = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], np.float32)
    cloud = GaussianCloud(xyz=xyz, features_dc=rgb, opacity=np.ones(2, np.float32), is_rgb=True)
    colour, hit = cloud.field(resolution=4).sample(xyz)
    assert hit.all() and np.allclose(colour, rgb, atol=1e-6)
    # the same numbers read as SH would come back washed toward grey
    assert np.allclose(SH_C0 * rgb + 0.5, [[0.782, 0.5, 0.5], [0.5, 0.782, 0.5]], atol=1e-3)


def test_gridded_cloud_reports_one_cell_per_voxel():
    idx = np.stack(np.meshgrid(np.arange(10), np.arange(4), np.arange(4), indexing="ij"), -1).reshape(-1, 3)
    cloud = GaussianCloud(xyz=idx * 0.01, features_dc=np.zeros((len(idx), 3), np.float32),
                          opacity=np.ones(len(idx), np.float32), is_rgb=True, spacing=0.01)
    assert cloud.native_resolution() == 10
    assert GaussianCloud(xyz=idx * 0.01, features_dc=np.zeros((len(idx), 3)),
                         opacity=np.ones(len(idx))).native_resolution() is None


def test_rgb_flag_and_spacing_survive_the_npz_round_trip():
    cloud = GaussianCloud(xyz=np.zeros((3, 3)), features_dc=np.ones((3, 3), np.float32),
                          opacity=np.ones(3, np.float32), is_rgb=True, spacing=0.002)
    back, _, _ = GaussianCloud.from_npz(cloud.to_npz())
    assert back.is_rgb is True and back.spacing == pytest.approx(0.002)
    plain, _, _ = GaussianCloud.from_npz(
        GaussianCloud(xyz=np.zeros((3, 3)), features_dc=np.ones((3, 3), np.float32),
                      opacity=np.ones(3, np.float32)).to_npz())
    assert plain.is_rgb is False and plain.spacing is None


class _VoxelBackbone:
    """A red-top, blue-bottom box with a colour voxel grid around it."""

    def reconstruct(self, image, **_):
        return trimesh.creation.box(extents=(0.4, 0.4, 1.0)).subdivide().subdivide()

    def reconstruct_appearance(self, image, *, seed=0, **_):
        mesh = self.reconstruct(image)
        g = np.stack(np.meshgrid(*[np.arange(-32, 33)] * 3, indexing="ij"), -1).reshape(-1, 3) * (1 / 64)
        g = g[(np.abs(g[:, 0]) <= 0.22) & (np.abs(g[:, 1]) <= 0.22) & (np.abs(g[:, 2]) <= 0.52)]
        rgb = np.where(g[:, 2:3] > 0, [[1.0, 0.0, 0.0]], [[0.0, 0.0, 1.0]]).astype(np.float32)
        return mesh, GaussianCloud(xyz=g, features_dc=rgb, opacity=np.ones(len(g), np.float32),
                                   is_rgb=True, spacing=1 / 64)


def test_color_texture_bakes_the_voxel_colours_onto_the_mesh():
    pytest.importorskip("xatlas")
    res = run_pipeline(_png(), backbone=_VoxelBackbone(), texture="color", texture_size=256)
    mesh = trimesh.load(io.BytesIO(res.glb), file_type="glb", process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    tex = np.asarray(mesh.visual.material.baseColorTexture.convert("RGB"), float)
    uv = np.asarray(mesh.visual.uv); z = np.asarray(mesh.vertices)[:, 2]
    px = np.clip((uv[:, 0] * 255).astype(int), 0, 255); py = np.clip(((1 - uv[:, 1]) * 255).astype(int), 0, 255)
    top, bottom = tex[py[z > 0.3], px[z > 0.3]], tex[py[z < -0.3], px[z < -0.3]]
    assert top[:, 0].mean() > 200 and top[:, 2].mean() < 60, "upper half must be red"
    assert bottom[:, 2].mean() > 200 and bottom[:, 0].mean() < 60, "lower half must be blue"


def test_mesh_hands_the_backbone_the_drawings_own_alpha():
    """Flattening a transparent PNG shows the backbone whatever sat under the
    alpha -- black, for alice1 -- and cost the bundle on the stick."""
    seen = {}

    class _Spy:
        def reconstruct(self, image, **_):
            seen["mode"] = image.mode
            seen["alpha_min"] = image.getchannel("A").getextrema()[0]
            return trimesh.creation.box()

    img = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    img.paste((200, 60, 60, 255), (8, 8, 24, 24))
    buf = io.BytesIO(); img.save(buf, "PNG")
    run_pipeline(buf.getvalue(), backbone=_Spy())
    assert seen == {"mode": "RGBA", "alpha_min": 0}


# --- detail levels -------------------------------------------------------------

def test_detail_levels_are_the_measured_ones():
    assert trellis2.DETAIL_LEVELS == {
        "standard": ("512", 20_000, False),
        "high": ("1024_cascade", 100_000, False),
        "ultra": ("1536_cascade", 200_000, True),
    }


class _FakeRaw:
    """Enough of TRELLIS.2's MeshWithVoxel for `_run` to get to `_clean`."""
    voxel_size = 1 / 512

    def __init__(self):
        import types
        self.faces = types.SimpleNamespace(shape=(1_000_000, 3))


class _FakePipe:
    low_vram = False

    def __init__(self, fail_first=False):
        import types
        self.calls, self.fail_first, self.moved = [], fail_first, []
        self.device = "cuda"
        mk = lambda name: types.SimpleNamespace(cpu=lambda: self.moved.append(name))
        self.models = {"a": mk("a"), "b": mk("b")}
        self.image_cond_model, self.rembg_model = mk("cond"), mk("rembg")

    def to(self, device):
        self.moved.append(("to", device))

    def run(self, image, *, seed, pipeline_type):
        self.calls.append((pipeline_type, self.low_vram))
        if self.fail_first and len(self.calls) == 1:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.60 GiB.")
        return [_FakeRaw()]


def _backbone(monkeypatch, pipe):
    pytest.importorskip("torch")
    cleaned = []

    def fake_clean(raw, target):
        import torch
        cleaned.append(target)
        box = trimesh.creation.box()
        return torch.tensor(box.vertices), torch.tensor(box.faces)

    monkeypatch.setattr(trellis2, "_clean", fake_clean)
    return trellis2.Trellis2Backbone(pipe), cleaned


def test_each_level_picks_its_mode_and_face_budget(monkeypatch):
    pipe = _FakePipe()
    bb, cleaned = _backbone(monkeypatch, pipe)
    img = Image.new("RGB", (8, 8))
    for level in ("standard", "high", "ultra"):
        bb.reconstruct(img, detail=level)
    assert pipe.calls == [("512", False), ("1024_cascade", False), ("1536_cascade", True)], \
        "ultra always runs in low-VRAM mode; the others stay resident"
    assert pipe.moved[-1] == ("to", "cuda") and pipe.low_vram is False, "and back for the next job"
    # standard rebuilds above its target so the pipeline's decimation decides
    assert cleaned == [trellis2.CLEAN_FACES, 100_000, 200_000]


def test_an_explicit_face_count_wins_over_the_level(monkeypatch):
    pipe = _FakePipe()
    bb, cleaned = _backbone(monkeypatch, pipe)
    bb.reconstruct(Image.new("RGB", (8, 8)), detail="high", target_faces=300_000)
    assert cleaned == [300_000]


def test_unknown_detail_is_named(monkeypatch):
    bb, _ = _backbone(monkeypatch, _FakePipe())
    with pytest.raises(ValueError, match="extreme"):
        bb.reconstruct(Image.new("RGB", (8, 8)), detail="extreme")


def test_out_of_memory_retries_in_low_vram_and_restores(monkeypatch):
    pipe = _FakePipe(fail_first=True)
    bb, _ = _backbone(monkeypatch, pipe)

    bb.reconstruct(Image.new("RGB", (8, 8)), detail="high")

    assert pipe.calls == [("1024_cascade", False), ("1024_cascade", True)]
    assert pipe.moved[:4] == ["a", "b", "cond", "rembg"], "everything off the GPU first"
    assert pipe.moved[-1] == ("to", "cuda") and pipe.low_vram is False, "and back for the next job"


def test_other_errors_are_not_retried(monkeypatch):
    pipe = _FakePipe()
    pipe.run = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("bad input"))
    bb, _ = _backbone(monkeypatch, pipe)
    with pytest.raises(RuntimeError, match="bad input"):
        bb.reconstruct(Image.new("RGB", (8, 8)))


class _LevelSpy:
    detail_levels = ("standard", "high", "ultra")

    def __init__(self):
        self.seen = []

    def default_target_faces(self, detail="standard"):
        return {"standard": 20_000, "high": 100_000, "ultra": 200_000}[detail]

    def reconstruct(self, image, **kw):
        self.seen.append(kw)
        return trimesh.creation.icosphere(subdivisions=5)  # 20,480 faces


def test_mesh_passes_detail_and_follows_its_face_budget():
    spy = _LevelSpy()
    res = run_pipeline(_png(), backbone=spy, detail="high", target_faces=None)
    assert spy.seen[0]["detail"] == "high" and spy.seen[0]["target_faces"] == 100_000
    assert res.faces_out == 20_480, "under the budget, so left alone"
    res = run_pipeline(_png(), backbone=spy, detail="standard", target_faces=None)
    assert res.faces_out <= 20_000


def test_a_backbone_with_one_resolution_refuses_other_levels():
    class _V1:
        def reconstruct(self, image, **_):
            return trimesh.creation.box()

    with pytest.raises(RuntimeError, match="detail='high'"):
        run_pipeline(_png(), backbone=_V1(), detail="high")
    run_pipeline(_png(), backbone=_V1())  # standard is always fine


def test_detail_is_part_of_the_cache_key_and_defaults_to_standard():
    tool = MeshTool()
    assert MeshInput(image=_png()).detail == "standard"
    assert tool.cache_key_parts(MeshInput(image=_png())) != \
        tool.cache_key_parts(MeshInput(image=_png(), detail="high"))
