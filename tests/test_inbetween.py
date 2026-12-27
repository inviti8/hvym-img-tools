"""`inbetween` tool tests — no GPU, no ToonCrafter.

The model is faked, so these cover what we wrote: the contract (two sized key
frames, bounds), which frames are picked, the strip that comes back, what reaches
the model, the cache key, the load-time guard on the sampler patch, and the HTTP
and serverless paths with two uploads.
"""
from __future__ import annotations

import base64
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from hvym_img_tools.core import registry
from hvym_img_tools.core.cache import ResultCache, hash_parts
from hvym_img_tools.core.config import Config
from hvym_img_tools.core.models import ModelCache
from hvym_img_tools.core.server import create_app
from hvym_img_tools.core.tool import Context
from hvym_img_tools.tools.inbetween import tooncrafter
from hvym_img_tools.tools.inbetween.tool import (
    BETWEEN, DEFAULT_MOTION, GUIDANCE, STEPS, TOONCRAFTER,
    InbetweenInput, InbetweenTool, on_white, pick_frames,
)

W, H = tooncrafter.WIDTH, tooncrafter.HEIGHT


class FakeToonCrafter:
    """Returns sixteen flat frames whose grey level is the frame index times ten,
    so a strip shows exactly which frames were picked."""

    def __init__(self):
        self.calls: list[dict] = []

    def generate(self, image_a, image_b, **kw):
        self.calls.append({"a": image_a, "b": image_b, **kw})
        out = np.zeros((tooncrafter.FRAMES, H, W, 3), np.uint8)
        for i in range(tooncrafter.FRAMES):
            out[i] = i * 10
        return out


def png(color=(255, 255, 255), size=(W, H), mode="RGB") -> bytes:
    buf = io.BytesIO()
    Image.new(mode, size, color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def ctx(tmp_path):
    models = ModelCache("cpu")
    fake = FakeToonCrafter()
    models.register(TOONCRAFTER, lambda device: fake)
    c = Context(models=models, cache=ResultCache(tmp_path / "cache"), workspace=tmp_path / "work", config=Config.from_env())
    c.extras["fake"] = fake
    return c


def levels(data: bytes) -> list[int]:
    """The grey level of each 512-wide frame in a strip."""
    img = Image.open(io.BytesIO(data))
    assert img.mode == "RGB" and img.height == H and img.width % W == 0
    return [img.getpixel((i * W + W // 2, H // 2))[0] for i in range(img.width // W)]


# --- contract --------------------------------------------------------------

def test_registered_alongside_the_other_tools():
    registry.discover()
    assert {"inbetween", "mesh", "reangle", "tts"} <= set(registry.names())


def test_both_key_frames_are_required_uploads():
    assert InbetweenTool.file_fields() == ("image_a", "image_b")
    assert InbetweenTool.required_file_fields() == ("image_a", "image_b")
    assert InbetweenTool.returns_media()


def test_defaults_are_the_measured_ones():
    req = InbetweenInput(image_a=png(), image_b=png())
    assert (req.frames, req.seed, req.motion, req.prompt) == (3, 0, DEFAULT_MOTION, "")
    assert (STEPS, GUIDANCE) == (25, 7.5)


def test_bounds():
    for bad in [{"frames": 0}, {"frames": 15}, {"seed": -1}, {"motion": 0}, {"motion": 31}, {"prompt": "x" * 201}]:
        with pytest.raises(ValueError):
            InbetweenInput(image_a=png(), image_b=png(), **bad)


def test_form_strings_are_accepted():
    # The proxy forwards form fields as text.
    req = InbetweenInput(image_a=png(), image_b=png(), frames="5", seed="42", motion="10")
    assert (req.frames, req.seed) == (5, 42)


def test_other_sizes_and_non_images_are_refused():
    with pytest.raises(ValueError, match="512x320"):
        InbetweenInput(image_a=png(size=(320, 512)), image_b=png())
    with pytest.raises(ValueError, match="512x320"):
        InbetweenInput(image_a=png(), image_b=png(size=(1024, 640)))
    with pytest.raises(ValueError, match="not a readable image"):
        InbetweenInput(image_a=b"not an image", image_b=png())


# --- frame choice ----------------------------------------------------------

def test_picks_are_inbetweens_ascending_and_distinct():
    for n in range(1, BETWEEN + 1):
        picks = pick_frames(n)
        assert len(picks) == n == len(set(picks))
        assert picks == sorted(picks)
        assert 1 <= picks[0] and picks[-1] <= tooncrafter.FRAMES - 2, "never a key frame"


def test_one_frame_is_the_middle_and_fourteen_is_all_of_them():
    assert pick_frames(1) == [8]
    assert pick_frames(3) == [4, 8, 11]
    assert pick_frames(BETWEEN) == list(range(1, 15))
    for bad in (0, 15):
        with pytest.raises(ValueError):
            pick_frames(bad)


# --- running ---------------------------------------------------------------

def test_returns_a_strip_of_the_picked_frames(ctx):
    out = InbetweenTool().run(InbetweenInput(image_a=png(), image_b=png(), frames=3), ctx)
    assert out.media_type == "image/png" and out.filename == "inbetween.png"
    assert levels(out.data) == [40, 80, 110]


def test_strip_width_is_how_the_client_counts_frames(ctx):
    for n in (1, 7, 14):
        out = InbetweenTool().run(InbetweenInput(image_a=png(), image_b=png(), frames=n), ctx)
        assert Image.open(io.BytesIO(out.data)).size == (n * W, H)


def test_request_reaches_the_model_with_the_fixed_settings(ctx):
    a, b = png((255, 0, 0)), png((0, 0, 255))
    InbetweenTool().run(InbetweenInput(image_a=a, image_b=b, seed=7, motion=20, prompt="  a horse  "), ctx)
    call = ctx.extras["fake"].calls[0]
    assert call["a"].getpixel((0, 0)) == (255, 0, 0) and call["b"].getpixel((0, 0)) == (0, 0, 255)
    assert (call["seed"], call["stride"], call["prompt"]) == (7, 20, "a horse")
    assert (call["steps"], call["guidance"], call["eta"], call["rescale"]) == (25, 7.5, 1.0, 0.7)


def test_transparency_goes_over_white_not_black(ctx):
    clear = png((0, 0, 0, 0), mode="RGBA")
    assert on_white(clear).getpixel((10, 10)) == (255, 255, 255)
    InbetweenTool().run(InbetweenInput(image_a=clear, image_b=png()), ctx)
    assert ctx.extras["fake"].calls[0]["a"].getpixel((10, 10)) == (255, 255, 255)


def test_a_wrong_shaped_result_is_an_error_not_a_bad_strip(ctx):
    ctx.extras["fake"].generate = lambda *a, **k: np.zeros((8, H, W, 3), np.uint8)
    with pytest.raises(RuntimeError, match="shape"):
        InbetweenTool().run(InbetweenInput(image_a=png(), image_b=png()), ctx)


def test_warmup_runs_a_short_generation(ctx):
    InbetweenTool().warmup(ctx)
    call = ctx.extras["fake"].calls[0]
    assert call["steps"] == 2 and call["a"].size == (W, H)


# --- caching ---------------------------------------------------------------

def test_every_field_changes_the_cache_key():
    tool = InbetweenTool()
    base = dict(image_a=png(), image_b=png((0, 0, 0)))
    key = lambda **kw: hash_parts(tool.cache_key_parts(InbetweenInput(**(base | kw))))
    assert key() == key()
    others = [key(seed=1), key(frames=5), key(motion=20), key(prompt="a cat"), key(image_a=png((9, 9, 9)))]
    assert len({key(), *others}) == 6
    # swapping the two frames is a different request: time runs the other way
    assert key() != hash_parts(tool.cache_key_parts(InbetweenInput(image_a=base["image_b"], image_b=base["image_a"])))


# --- the loader's guards ---------------------------------------------------

def test_an_unpatched_sampler_is_refused():
    class Unpatched:
        def p_sample_ddim(self):
            dir_xt = (1. - a_prev - sigma_t**2).sqrt() * e_t  # noqa: F821

    class Patched:
        def p_sample_ddim(self):
            dir_xt = (1. - a_prev - sigma_t**2).clamp(min=0).sqrt() * e_t  # noqa: F821

    with pytest.raises(tooncrafter.SamplerNotPatched):
        tooncrafter._require_patched_sampler(Unpatched)
    tooncrafter._require_patched_sampler(Patched)


def test_missing_code_or_weights_say_which(tmp_path, monkeypatch):
    monkeypatch.setenv("HVYM_TOONCRAFTER_DIR", str(tmp_path / "nope"))
    with pytest.raises(FileNotFoundError, match="code not found"):
        tooncrafter.load_tooncrafter("cpu")
    (tmp_path / "code" / "lvdm").mkdir(parents=True)
    monkeypatch.setenv("HVYM_TOONCRAFTER_DIR", str(tmp_path / "code"))
    monkeypatch.setenv("HVYM_MODELS_DIR", str(tmp_path / "models"))
    with pytest.raises(FileNotFoundError, match="weights not found"):
        tooncrafter.load_tooncrafter("cpu")


def test_weights_path_follows_the_models_dir(monkeypatch):
    monkeypatch.delenv("HVYM_TOONCRAFTER_WEIGHTS", raising=False)
    monkeypatch.setenv("HVYM_MODELS_DIR", "/opt/models")
    assert tooncrafter.weights_path().as_posix() == "/opt/models/tooncrafter/model.fp16.safetensors"
    monkeypatch.setenv("HVYM_TOONCRAFTER_WEIGHTS", "/elsewhere/w.safetensors")
    assert tooncrafter.weights_path().as_posix() == "/elsewhere/w.safetensors"


# --- over HTTP and through the worker --------------------------------------

@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("HVYM_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("HVYM_WORKSPACE_DIR", str(tmp_path / "work"))
    monkeypatch.setenv("HVYM_WARM_ON_STARTUP", "0")
    monkeypatch.delenv("HVYM_API_KEY", raising=False)
    fake = FakeToonCrafter()
    monkeypatch.setattr(InbetweenTool, "model_loaders", lambda self: {TOONCRAFTER: lambda device: fake})
    registry.discover()
    with TestClient(create_app()) as c:
        c.fake = fake
        yield c


def test_http_two_uploads_in_one_strip_out(client):
    files = {"image_a": ("a.png", png(), "image/png"), "image_b": ("b.png", png((0, 0, 0)), "image/png")}
    r = client.post("/tools/inbetween", files=files, data={"frames": "2", "seed": "5"})
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "image/png"
    assert levels(r.content) == [50, 100]
    assert r.headers["x-cache"] == "MISS"
    again = client.post("/tools/inbetween", files=files, data={"frames": "2", "seed": "5"})
    assert again.headers["x-cache"] == "HIT" and again.content == r.content
    assert len(client.fake.calls) == 1, "the same seed is served from the cache"
    reroll = client.post("/tools/inbetween", files=files, data={"frames": "2", "seed": "6"})
    assert reroll.headers["x-cache"] == "MISS" and len(client.fake.calls) == 2


def test_http_refuses_a_missing_or_wrong_sized_frame(client):
    one = {"image_a": ("a.png", png(), "image/png")}
    assert client.post("/tools/inbetween", files=one).status_code == 422
    wrong = {"image_a": ("a.png", png(), "image/png"), "image_b": ("b.png", png(size=(64, 64)), "image/png")}
    r = client.post("/tools/inbetween", files=wrong)
    assert r.status_code == 422 and "512x320" in r.text


def test_serverless_job(tmp_path, monkeypatch):
    from hvym_img_tools import serverless

    monkeypatch.setenv("HVYM_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("HVYM_WORKSPACE_DIR", str(tmp_path / "work"))
    monkeypatch.setenv("HVYM_WARM_ON_STARTUP", "0")
    fake = FakeToonCrafter()
    monkeypatch.setattr(InbetweenTool, "model_loaders", lambda self: {TOONCRAFTER: lambda device: fake})
    monkeypatch.setattr(serverless, "_CTX", None)
    monkeypatch.setattr(serverless, "_TOOLS", {})
    b64 = lambda data: base64.b64encode(data).decode()
    out = serverless.handler({"input": {"tool": "inbetween", "image_a": b64(png()), "image_b": b64(png()), "frames": "4"}})
    assert "error" not in out, out
    assert out["media_type"] == "image/png" and out["tool_version"] == InbetweenTool.version
    assert levels(base64.b64decode(out["data"])) == [30, 60, 90, 120]
    missing = serverless.handler({"input": {"tool": "inbetween", "image_a": b64(png())}})
    assert "image_b" in missing["error"]
