import time, os, json, numpy as np, torch, trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

def stats(v, f):
    m = trimesh.Trimesh(np.asarray(v, dtype=np.float64), np.asarray(f, dtype=np.int64), process=False)
    m.merge_vertices()
    n = len(m.vertices); e = m.edges_unique
    g = coo_matrix((np.ones(len(e), bool), (e[:, 0], e[:, 1])), shape=(n, n))
    nc, lab = connected_components(g, directed=False)
    fl = lab[m.faces[:, 0]]
    cnt = np.bincount(fl, minlength=nc)
    ext = m.extents
    return m, dict(verts=int(n), faces=int(len(m.faces)), parts=int((cnt > 0).sum()),
                   largest_pct=round(float(cnt.max()) / max(1, len(m.faces)) * 100, 2),
                   watertight=bool(m.is_watertight), extents=[round(float(x), 4) for x in ext])

def save(m, path_raw, path_dec, target=20000):
    out = {}
    m.export(path_raw); out["raw_mb"] = round(os.path.getsize(path_raw) / 1e6, 2)
    t0 = time.perf_counter()
    d = m.simplify_quadric_decimation(face_count=target) if len(m.faces) > target else m
    out["decimate_s"] = round(time.perf_counter() - t0, 2)
    d.export(path_dec); out["dec_faces"] = int(len(d.faces)); out["dec_mb"] = round(os.path.getsize(path_dec) / 1e6, 2)
    _, s = stats(d.vertices, d.faces); out["dec_parts"] = s["parts"]; out["dec_largest_pct"] = s["largest_pct"]
    return out

class T:
    def __init__(s): pass
    def __enter__(s):
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); s.t0 = time.perf_counter(); return s
    def __exit__(s, *a):
        torch.cuda.synchronize(); s.s = round(time.perf_counter() - s.t0, 2)
        s.peak_alloc_gb = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        s.peak_reserved_gb = round(torch.cuda.max_memory_reserved() / 2**30, 2)

IMAGES = [("chair", "/workspace/in/chair.jpg"), ("rock", "/workspace/in/rock.jpg"), ("char", "/workspace/in/char.png")]
