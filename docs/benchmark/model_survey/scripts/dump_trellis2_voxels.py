import sys, os, json, traceback
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"; os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
sys.path.insert(0, "/workspace/TRELLIS.2"); os.chdir("/workspace/TRELLIS.2")
import numpy as np, torch
from PIL import Image
assert "nvdiffrast" not in sys.modules
from trellis2.pipelines import rembg as _rembg, Trellis2ImageTo3DPipeline
_i = _rembg.BiRefNet.__init__
_rembg.BiRefNet.__init__ = lambda self, model_name="ZhengPeng7/BiRefNet": _i(self, "ZhengPeng7/BiRefNet")
pipeline = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B"); pipeline.low_vram = False; pipeline.cuda()
_dm = pipeline.image_cond_model.model
if not hasattr(_dm, "layer"): _dm.layer = _dm.model.layer
pipeline.rembg_model.model.float()
print("nvdiffrast loaded:", "nvdiffrast" in sys.modules, flush=True)
os.makedirs("/workspace/out", exist_ok=True)
for name, path, ptype in (("alice", "/workspace/in/alice1.png", "512"), ("char", "/workspace/in/character.png", "512"), ("alice1024", "/workspace/in/alice1.png", "1024_cascade")):
    try:
        mesh = pipeline.run(Image.open(path), pipeline_type=ptype)[0]
        raw_faces = int(mesh.faces.shape[0])
        a = mesh.attrs.float(); bc = a[:, :3]
        info = dict(name=name, raw_faces=raw_faces, voxels=int(a.shape[0]), channels=int(a.shape[1]), voxel_size=float(mesh.voxel_size),
                    origin=[float(x) for x in mesh.origin.tolist()], voxel_shape=list(mesh.voxel_shape), coords_min=mesh.coords.min(0).values.tolist(), coords_max=mesh.coords.max(0).values.tolist(),
                    base_color_min=float(bc.min()), base_color_max=float(bc.max()), base_color_mean=[round(float(x), 3) for x in bc.mean(0)],
                    alpha_mean=float(a[:, 5].mean()), vert_min=mesh.vertices.min(0).values.tolist(), vert_max=mesh.vertices.max(0).values.tolist())
        mesh.simplify(60000)   # cumesh, GPU
        info["simplified_faces"] = int(mesh.faces.shape[0])
        print(json.dumps(info), flush=True)
        np.savez_compressed(f"/workspace/out/{name}_voxels.npz",
            coords=mesh.coords.cpu().numpy().astype(np.int16), base_color=(bc.clamp(0, 1) * 255).round().byte().cpu().numpy(),
            voxel_size=np.float32(mesh.voxel_size), origin=mesh.origin.cpu().numpy().astype(np.float32),
            vertices=mesh.vertices.cpu().numpy().astype(np.float32), faces=mesh.faces.cpu().numpy().astype(np.int32))
        del mesh; torch.cuda.empty_cache()
    except Exception as e:
        traceback.print_exc(); print("FAILED", name, repr(e)[:300], flush=True)
print("DUMP_DONE", flush=True)
