"""FoundationPose as a small HTTP service: full 6D pose of known-shape objects from RGB-D.

Runs in its own Python environment (FoundationPose needs compiled CUDA parts: nvdiffrast,
pytorch3d, its C++ module), separate from the robohack server, which calls it over
localhost. Start on the GPU machine:

    FOUNDATIONPOSE_DIR=~/FoundationPose ~/fp-venv/bin/python -m uvicorn \
        robohack.cloud.foundationpose_service:app --host 127.0.0.1 --port 8701

(with the robohack checkout on PYTHONPATH). Weights go in $FOUNDATIONPOSE_DIR/weights
(refiner 2023-10-28-18-33-37, scorer 2024-01-11-20-02-45), from the FoundationPose README.

POST /pose, body: an .npz with
  rgb (H, W, 3) uint8, depth (H, W) float32 metres (0 = no reading), K (3, 3),
  masks (N, H, W) uint8 (one per object, in this camera),
  meta: a JSON string {"iterations": int, "objects": [
      {"key": str, "extents": [x, y, z] metres, "color": [r, g, b],
       "init_cam": 4x4 or null,         # object pose in the camera frame to start from
       "mode": "refine" | "register",   # refine from init_cam, or search all rotations
       "mesh": null | index into mesh_<i> arrays}]}
  mesh_<i> (optional): bytes of a mesh file (.ply/.obj/.stl) with mesh_<i>_type giving the type.
Objects without a mesh are modelled as boxes of their measured extents, coloured with
their mean colour. Returns {"results": [{"key", "pose_cam": 4x4, "mode", "ms"}], ...}.
"""
from __future__ import annotations

import io
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request

FP_DIR = Path(os.environ.get("FOUNDATIONPOSE_DIR", Path.home() / "FoundationPose")).expanduser()
app = FastAPI(title="FoundationPose service")
_lock = threading.Lock()
_state: dict = {"loaded": False, "error": None, "load_s": None}


def cluster_poses(angle_diff_deg, dist_diff_m, poses, symmetry_tfs):
    """numpy version of FoundationPose's mycpp.cluster_poses (same greedy rule): keep a pose
    unless one already kept is within dist_diff and, under some symmetry, angle_diff.
    The compiled one segfaults with numpy 2 + this pybind11 build (2026-12-13)."""
    poses = np.asarray(poses, np.float64)
    syms = np.asarray(symmetry_tfs, np.float64)
    thr = np.cos(np.radians(angle_diff_deg))
    kept = [poses[0]]
    for P in poses[1:]:
        K = np.asarray(kept)
        near = np.linalg.norm(K[:, :3, 3] - P[:3, 3], axis=1) < dist_diff_m
        new = True
        if near.any():
            Rs = (P[None] @ syms)[:, :3, :3]                      # (S, 3, 3)
            tr = np.einsum("sij,kij->sk", Rs, K[near][:, :3, :3])  # trace(R_s^T R_k)
            new = not ((tr - 1) / 2 > thr).any()
        if new:
            kept.append(P)
    return np.asarray(kept, np.float32)


def _load():
    """Import FoundationPose and load its two networks once (they are shared by all objects)."""
    if _state["loaded"]:
        return _state
    t = time.perf_counter()
    sys.path.insert(0, str(FP_DIR))
    cwd = os.getcwd()
    os.chdir(FP_DIR)  # its modules find weights relative to the checkout
    try:
        import nvdiffrast.torch as dr  # noqa: F401
        import trimesh
        import types

        import estimater
        from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor
        estimater.mycpp = types.SimpleNamespace(cluster_poses=cluster_poses)
        logging.getLogger().setLevel(logging.WARNING)  # it logs every step at INFO
        _state.update(trimesh=trimesh, FoundationPose=FoundationPose, scorer=ScorePredictor(),
                      refiner=PoseRefinePredictor(), glctx=dr.RasterizeCudaContext(), est=None)
        _state.update(loaded=True, load_s=round(time.perf_counter() - t, 1))
    finally:
        os.chdir(cwd)
    return _state


def box_mesh(extents, color):
    """A box with flat faces (unshared vertices), subdivided so the model has enough points."""
    trimesh = _state["trimesh"]
    m = trimesh.creation.box(extents=np.maximum(np.asarray(extents, float), 0.005))
    m.unmerge_vertices()
    m = m.subdivide_to_size(max(float(np.min(extents)) / 4, 0.004))
    c = np.clip(np.asarray(color, float), 0, 255).astype(np.uint8)
    m.visual = trimesh.visual.ColorVisuals(m, vertex_colors=np.tile([*c, 255], (len(m.vertices), 1)))
    return m


def _estimator(mesh):
    s = _state
    if s["est"] is None:
        s["est"] = s["FoundationPose"](model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh,
                                       scorer=s["scorer"], refiner=s["refiner"], glctx=s["glctx"],
                                       debug=0, debug_dir="/tmp/foundationpose_debug")
    else:
        s["est"].reset_object(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh)
    return s["est"]


def estimate(rgb, depth, K, masks, meta, meshes) -> list[dict]:
    import torch
    out = []
    iters = int(meta.get("iterations", 3))
    for i, ob in enumerate(meta["objects"]):
        t = time.perf_counter()
        mesh = meshes.get(ob.get("mesh")) if ob.get("mesh") is not None else None
        if mesh is None:
            mesh = box_mesh(ob["extents"], ob.get("color", (128, 128, 128)))
        est = _estimator(mesh)
        # reset_object recentres the mesh; poses are of the centred mesh, which for a
        # box is its centre, so init_cam can be used as is.
        center_tf = est.get_tf_to_centered_mesh().cpu().numpy()
        mode = ob.get("mode", "refine")
        if mode == "refine" and ob.get("init_cam") is not None:
            init = np.asarray(ob["init_cam"], np.float32) @ np.linalg.inv(center_tf)
            est.pose_last = torch.as_tensor(init, device="cuda", dtype=torch.float32)
            pose = est.track_one(rgb=rgb, depth=depth, K=K, iteration=iters)
        else:
            mode = "register"
            pose = est.register(K=K, rgb=rgb, depth=depth, ob_mask=masks[i].astype(bool), iteration=max(iters, 4))
        out.append({"key": ob["key"], "mode": mode, "pose_cam": np.asarray(pose).round(6).tolist(),
                    "ms": round((time.perf_counter() - t) * 1e3, 1)})
    return out


@app.get("/health")
def health():
    weights = sorted(p.name for p in (FP_DIR / "weights").glob("*") if p.is_dir())
    return {"loaded": _state["loaded"], "error": _state["error"], "load_s": _state["load_s"],
            "dir": str(FP_DIR), "weights": weights}


@app.post("/pose")
async def pose(request: Request):
    body = await request.body()
    try:
        z = np.load(io.BytesIO(body), allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        rgb, K = z["rgb"], z["K"].astype(np.float64)
        depth = np.nan_to_num(z["depth"].astype(np.float32), nan=0.0, posinf=0.0)
        masks = z["masks"] if "masks" in z else np.zeros((0, *depth.shape), np.uint8)
    except Exception as e:  # noqa: BLE001 - any malformed upload is the client's error
        raise HTTPException(400, f"bad request: {type(e).__name__}: {e}")
    t = time.perf_counter()
    with _lock:  # one GPU, one estimator
        try:
            _load()
        except Exception as e:  # noqa: BLE001
            _state["error"] = f"{type(e).__name__}: {e}"
            raise HTTPException(503, f"FoundationPose unavailable: {_state['error']}")
        meshes = {}
        for k in z.files:
            if k.startswith("mesh_") and not k.endswith("_type"):
                meshes[int(k[5:])] = _state["trimesh"].load(io.BytesIO(z[k].tobytes()),
                                                             file_type=str(z[f"{k}_type"]), force="mesh")
        results = estimate(rgb, depth, K, masks, meta, meshes)
    return {"results": results, "total_ms": round((time.perf_counter() - t) * 1e3, 1),
            "load_s": _state["load_s"]}
