"""Build-time proof that the TRELLIS.2 stack is installed and nvdiffrast is not.

Runs on a CI runner, which has no GPU -- and FlexGEMM will not import without
one: its kernels are decorated with a Triton autotuner that asks for the active
GPU driver at import ("0 active drivers"). That one failure is expected here and
tolerated, for FlexGEMM and for anything that imports it. Every other failure
(a missing module, a shared library that will not link) fails the build.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import sys

assert importlib.util.find_spec("nvdiffrast") is None, "nvdiffrast must not be installed"
sys.path.insert(0, os.environ["TRELLIS2_PATH"])

NO_GPU = "active drivers"
report = []
for name in ("torch", "flash_attn", "cumesh", "cumesh.remeshing", "flex_gemm",
             "o_voxel", "trellis2.pipelines.rembg", "trellis2.pipelines.trellis2_image_to_3d"):
    assert importlib.util.find_spec(name.split(".")[0]) is not None, f"{name} is not installed"
    try:
        importlib.import_module(name)
        report.append(f"{name}: ok")
    except RuntimeError as exc:
        if NO_GPU not in str(exc):
            raise
        report.append(f"{name}: installed; import needs a GPU")

assert "nvdiffrast" not in sys.modules
print("\n".join(report))
