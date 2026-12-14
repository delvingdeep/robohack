"""Cloud perception server: camera frames in, object masks, 6D poses and free space out.

    GET  /                 demo page: input and output for each camera, model switcher
    GET  /health           GPU and model status
    GET  /models           the switchable models (robohack.cloud.models)
    POST /settings         {"model": ..., "prompts": [...]}: what the demo page selected
    POST /perceive_views   body = zip of camera frames + request.json; frames are either the
                           relay's <cam>.npz or the compact <cam>.jpg/.depth.png/.meta.json
                           (robohack.pose.wire). request.json: {arm, joints, mask_arms,
                           footprint_m, model?, prompts?}; model/prompts left out = the
                           demo page's current choice
    POST /perceive         one rgbd-raw .npz; query camera=, arm=, model=, prompts=a,b, joints=
    POST /rerun            run the last frame set again with the current settings (?source=)
    GET  /latest           the last result (JSON); ?source=live|replay (each sender's own channel)
    GET  /latest/<cam>/{input,depth,output}.jpg   images of the last result
    GET  /latest/scene3d, /latest/cloud.bin       3D view: cameras, objects, fused points

Poses are in the requested arm's base frame (robohack.pose.calib), fused across all
cameras with depth. Cameras without depth (relay in RGB-only mode) still get 2D masks.
The server never talks to the robot: frames are pushed to it.

    uv run --extra cloud-gpu uvicorn robohack.cloud.server:app --host 127.0.0.1 --port 8700
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import io
import json
import os
import threading
import time
import zipfile
from collections import deque
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, Response
from PIL import Image, ImageDraw

from robohack.cloud import collector, models, pose6d, vlm
from robohack.pose.calib import StationCalib
from robohack.pose.camera import RGBD
from robohack.pose.fuse import perceive_request
from robohack.pose.wire import decode

app = FastAPI(title="robohack perception")
CALIB = StationCalib()
COLLECTOR = collector.DatasetCollector()
MAX_BODY = 64 * 1024 * 1024
PAGE = Path(__file__).with_name("demo.html")

_settings = {
    "model": models.DEFAULT_MODEL,
    "prompts": ["cube", "block", "box", "apple", "screwdriver", "hex key", "button"],
    "pose6d": os.environ.get("ROBOHACK_POSE6D", "off"),
    "vlm_mode": os.environ.get("ROBOHACK_VLM_MODE", "off"),
    "vlm_model": vlm.DEFAULT_VLM,
    "vlm_goal": "",
    "collect_mode": COLLECTOR.mode,
    "collect_session": COLLECTOR.session,
    "collect_source": "live",
}
_active_source = "live"
_SOURCES: dict[str, dict] = {}  # "live", "replay", ...: each keeps its own latest result
_seq = 0


def _slot(source: str) -> dict:
    return _SOURCES.setdefault(source, {
        "seq": 0, "result": None, "images": {}, "frames": None, "request": None,
        "cloud": None, "scene3d": None, "history": deque(maxlen=4), "last_hist_t": 0.0,
        "stream": None, "stream_error": None, "last_stream_t": 0.0,
    })
_last_lock = threading.Lock()
_COLORS = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180),
           (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212)]


def _preload_all():
    models.preload()
    if _settings["vlm_mode"] != "off":
        vlm.request_load(_settings["vlm_model"])


@app.on_event("startup")
def _preload():
    threading.Thread(target=_preload_all, daemon=True).start()


def _jpeg(img: Image.Image | np.ndarray, quality: int = 85) -> bytes:
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def _depth_image(depth: np.ndarray | None, shape) -> np.ndarray:
    if depth is None:
        img = Image.new("RGB", (shape[1], shape[0]), (40, 40, 40))
        ImageDraw.Draw(img).text((10, 10), "no depth (relay in RGB-only mode)", fill=(220, 220, 220))
        return np.asarray(img)
    d = np.nan_to_num(depth, nan=0.0)
    valid = d > 0
    lo, hi = (np.percentile(d[valid], [2, 98]) if valid.any() else (0.0, 1.0))
    t = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
    rgb = np.stack([255 * t, 255 * (1 - np.abs(2 * t - 1)), 255 * (1 - t)], -1).astype(np.uint8)
    rgb[~valid] = 0
    return rgb


def _draw_pose6d(img: Image.Image, f: RGBD, T_base_cam: np.ndarray, objects: list[dict]) -> Image.Image:
    """Draw FoundationPose's 6D boxes (cyan; grey when unsure) onto a camera image."""
    corners = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])
    edges = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]
    T_cb = np.linalg.inv(T_base_cam)
    d = ImageDraw.Draw(img)
    for o in objects:
        p6 = o.get("pose6d")
        if not p6:
            continue
        P = (np.asarray(p6["R"]) @ (corners * np.asarray(o["size_m"])).T).T + np.asarray(p6["pos_m"])
        Pc = P @ T_cb[:3, :3].T + T_cb[:3, 3]
        if (Pc[:, 2] <= 0.05).any():
            continue
        uv = np.stack([f.K.fx * Pc[:, 0] / Pc[:, 2] + f.K.cx, f.K.fy * Pc[:, 1] / Pc[:, 2] + f.K.cy], 1)
        ok = p6.get("check", "ok") == "ok"
        col = (34, 211, 238) if ok else (150, 150, 150)
        for a, b in edges:
            d.line([tuple(uv[a]), tuple(uv[b])], fill=col, width=2 if ok else 1)
        d.text((uv[:, 0].min(), uv[:, 1].max() + 2), f"6D tilt {p6['tilt_deg']:.0f}°" + ("" if ok else " ?"), fill=col)
    return img


def _draw_dets(rgb: np.ndarray, dets: list[models.Detection]) -> Image.Image:
    img = rgb.astype(np.float32)
    for i, det in enumerate(dets):
        if det.mask is not None and det.mask.shape == rgb.shape[:2]:
            img[det.mask] = 0.45 * img[det.mask] + 0.55 * np.array(_COLORS[i % len(_COLORS)])
    out = Image.fromarray(img.astype(np.uint8))
    d = ImageDraw.Draw(out)
    for i, det in enumerate(dets):
        x0, y0, x1, y1 = det.box_xyxy
        d.rectangle([x0, y0, x1, y1], outline=_COLORS[i % len(_COLORS)], width=2)
        d.text((x0 + 3, y0 + 2), f"{det.label} {det.score:.2f}", fill=(255, 255, 255))
    return out


def _scene3d(frames: dict[str, RGBD], request: dict, out: dict, per_camera: int = 12000):
    """Points for the 3D view: each depth camera's points in the arm base frame, thinned,
    coloured; packed as float32 xyz + uint8 rgb. Plus cameras, objects, table, truth."""
    arm, joints = request.get("arm", "left"), request.get("joints")
    rng = np.random.default_rng(0)
    xyz, rgb, cams = [], [], []
    for cam, f in frames.items():
        if f.depth_m is None or f.K is None or (cam != "top" and joints is None):
            continue
        try:
            T = CALIB.base_T_camera(cam, arm, joints)
        except (ValueError, KeyError):
            continue
        p = f.points_camera().reshape(-1, 3)
        c = f.rgb.reshape(-1, 3)
        ok = np.isfinite(p).all(1) & (p[:, 2] < 2.0)
        idx = np.flatnonzero(ok)
        if idx.size > per_camera:
            idx = rng.choice(idx, per_camera, replace=False)
        pb = p[idx] @ T[:3, :3].T + T[:3, 3]
        xyz.append(pb.astype(np.float32))
        rgb.append(c[idx].astype(np.uint8))
        cams.append({"name": cam, "T": np.round(T, 5).tolist()})
    if not xyz:
        return None, {"cameras": [], "objects": out.get("objects", []), "points": 0}
    xyz, rgb = np.concatenate(xyz), np.concatenate(rgb)
    table_z = out.get("table", {}).get("height_m")
    if table_z is not None:  # keep the table and what stands on it, drop floor and walls
        keep = (xyz[:, 2] > table_z - 0.03) & (xyz[:, 2] < table_z + 0.6)
        xyz, rgb = xyz[keep], rgb[keep]
    cloud = np.ascontiguousarray(xyz).tobytes() + np.ascontiguousarray(rgb).tobytes()
    return cloud, {"cameras": cams, "points": int(len(xyz)), "objects": out.get("objects", []),
                   "table_z": table_z, "free_spot": out.get("free_spot"), "truth": request.get("truth"),
                   "arm": arm}


def _compute(files: dict[str, bytes | RGBD], request: dict):
    """Run the models and geometry on one frame set; stores nothing.
    Returns (result, images, cloud, scene3d, frames)."""
    t0 = time.perf_counter()
    model_name = request.get("model") or _settings["model"]
    prompts = request.get("prompts")
    prompts = _settings["prompts"] if prompts is None else prompts
    try:
        model = models.get(model_name)
        frames = {k: v for k, v in files.items() if isinstance(v, RGBD)}
        frames.update(decode({k: v for k, v in files.items() if not isinstance(v, RGBD)}))
    except KeyError as e:
        raise HTTPException(400, str(e))
    except (ValueError, OSError, zipfile.BadZipFile) as e:
        raise HTTPException(400, f"{type(e).__name__}: {e}")
    if not frames:
        raise HTTPException(400, "no camera frames in the request")

    timings: dict = {"decode_ms": round((time.perf_counter() - t0) * 1e3, 1)}
    dets_by_cam: dict[str, list[models.Detection]] = {}
    use_model = model.name != "depth" and bool(prompts)
    model_error = None
    if use_model and not model.ensure_loaded():  # report it and fall back to depth-only
        model_error, use_model = f"{model.name} unavailable ({model.error}); used depth only", False
    if use_model:
        t = time.perf_counter()
        cams = list(frames)
        for cam, dets in zip(cams, model.run_batch([frames[c].rgb for c in cams], prompts)):
            dets_by_cam[cam] = dets
        timings[f"model_{len(cams)}cams_ms"] = round((time.perf_counter() - t) * 1e3, 1)

    masks_for = None
    if use_model:
        def masks_for(frame):
            return [(d.mask, d.label, d.score) for d in dets_by_cam.get(frame.camera, []) if d.mask is not None]

    out: dict = {"cameras": sorted(frames), "objects": [], "skipped": {}}
    scene, fused = None, []
    t = time.perf_counter()
    if any(f.depth_m is not None for f in frames.values()):
        try:
            out, fused, scene = perceive_request(frames, {**request, "prompts": prompts}, CALIB, masks_for)
        except (RuntimeError, ValueError, KeyError) as e:
            # bad input -> 400, no table in view -> 422; but if a model found objects in 2D,
            # still return those (the demo shows them) with the 3D error alongside
            msg = str(e) if isinstance(e, RuntimeError) else f"{type(e).__name__}: {e}"
            if not any(dets_by_cam.values()):
                raise HTTPException(422 if isinstance(e, RuntimeError) else 400, msg)
            out["error_3d"] = msg
    else:
        out["skipped"] = {c: "no depth (relay in RGB-only mode)" for c in frames}
    timings["geometry_ms"] = round((time.perf_counter() - t) * 1e3, 1)
    mode6d = request.get("pose6d") or _settings["pose6d"]
    if scene is not None and mode6d != "off":
        arm, joints = request.get("arm", "left"), request.get("joints")
        pose6d.add_6d(out, fused, scene, lambda cam: CALIB.base_T_camera(cam, arm, joints), mode6d)
    out["pose6d_mode"] = mode6d

    out["views"] = sorted(frames)  # every camera received, with or without depth
    out["model"] = model.name if use_model or model.name == "depth" else "depth"
    if model_error:
        out["model_error"] = model_error
    out["prompts"] = prompts if use_model else []
    out["mode"] = "3d" if scene is not None else "2d"
    out["detections_2d"] = {cam: [{"label": d.label, "score": round(d.score, 3),
                                   "box_xyxy": [round(v, 1) for v in d.box_xyxy]} for d in ds]
                            for cam, ds in dets_by_cam.items()}
    out.setdefault("timing_ms", {}).update(timings, total_ms=round((time.perf_counter() - t0) * 1e3, 1))

    t = time.perf_counter()
    cloud, scene3d = _scene3d(frames, request, out)
    out["timing_ms"]["view3d_ms"] = round((time.perf_counter() - t) * 1e3, 1)
    out["timing_ms"]["total_ms"] = round((time.perf_counter() - t0) * 1e3, 1)
    if "truth" in request:
        out["truth"] = request["truth"]

    images: dict[str, bytes] = {}
    view_of = {f.camera: i for i, f in enumerate(fused)}
    for cam, f in frames.items():
        images[f"{cam}/input.jpg"] = _jpeg(f.rgb)
        images[f"{cam}/depth.jpg"] = _jpeg(_depth_image(f.depth_m, f.rgb.shape))
        if scene is not None and cam in view_of:
            from robohack.pose.overlay import render
            img = render(f, scene, out.get("free_spot"), view=view_of[cam])
            if any(o.get("pose6d") for o in out.get("objects", [])):
                arm = request.get("arm", "left")
                img = _draw_pose6d(img, f, CALIB.base_T_camera(cam, arm, request.get("joints")), out["objects"])
            images[f"{cam}/output.jpg"] = _jpeg(img)
        else:
            images[f"{cam}/output.jpg"] = _jpeg(_draw_dets(f.rgb, dets_by_cam.get(cam, [])))
    return out, images, cloud, scene3d, frames


def _run(files: dict[str, bytes | RGBD], request: dict) -> dict:
    out, images, cloud, scene3d, frames = _compute(files, request)
    global _seq
    source = str(request.get("source") or "live")
    out["source"] = source
    now_t = time.time()
    with _last_lock:
        _seq += 1
        slot = _slot(source)
        if slot["result"] is not None and now_t - slot["last_hist_t"] >= 1.2:
            prev_frames = slot["frames"] or {}
            thumb = vlm.resize_rgb(prev_frames["top"].rgb, 336) if "top" in prev_frames else None
            slot["history"].append({
                "ts": slot["last_hist_t"] or now_t,
                "result": slot["result"],
                "joints": (slot["request"] or {}).get("joints"),
                "top_thumb": thumb,
            })
            slot["last_hist_t"] = now_t
        elif slot["last_hist_t"] == 0.0:
            slot["last_hist_t"] = now_t
        stored_req = {k: v for k, v in request.items() if k not in ("model", "prompts", "pose6d")}
        slot.update(seq=_seq, result=out, images=images, frames=frames, cloud=cloud, scene3d=scene3d,
                    request=stored_req)
        out["seq"] = _seq
        stream_info = slot["stream"]
        should_stream = (
            _settings["vlm_mode"] == "auto"
            and source == _active_source
            and time.monotonic() - slot["last_stream_t"] >= 3.5
            and not vlm.is_busy(_settings["vlm_model"])
        )
        if should_stream:
            slot["last_stream_t"] = time.monotonic()
    if should_stream:
        threading.Thread(target=_bg_describe_and_collect, args=(source,), daemon=True).start()
    elif COLLECTOR.mode != "off" and source == _settings["collect_source"]:
        threading.Thread(
            target=COLLECTOR.maybe_collect,
            args=(frames, out, stored_req, cloud, scene3d, stream_info),
            daemon=True,
        ).start()
    return out


def _describe_slot(source: str, goal: str | None = None, model_name: str | None = None) -> dict:
    with _last_lock:
        slot = _slot(source)
        frames, res, req = slot["frames"], slot["result"], slot["request"] or {}
        hist = list(slot["history"])
    if not frames:
        raise LookupError(f"no frames received yet on channel {source!r}")
    sm = vlm.get(model_name or _settings["vlm_model"])
    info = sm.check_stream(
        frames, res, history=hist, curr_joints=req.get("joints"),
        goal=_settings["vlm_goal"] if goal is None else goal,
    )
    with _last_lock:
        slot = _slot(source)
        slot["stream"] = info
        slot["stream_error"] = None
        slot["last_stream_t"] = time.monotonic()
    return info


def _bg_describe_and_collect(source: str) -> None:
    stream_info = None
    try:
        stream_info = _describe_slot(source)
    except Exception as e:  # noqa: BLE001
        with _last_lock:
            _slot(source)["stream_error"] = f"{type(e).__name__}: {e}"
    if COLLECTOR.mode != "off" and source == _settings["collect_source"]:
        with _last_lock:
            slot = _slot(source)
            frames, res, req, cloud, s3d = slot["frames"], slot["result"], slot["request"] or {}, slot["cloud"], slot["scene3d"]
        if frames and res:
            COLLECTOR.maybe_collect(frames, res, req, cloud, s3d, stream_info)


@app.get("/", response_class=HTMLResponse)
def page():
    return PAGE.read_text()


@app.get("/health")
def health():
    m = models.get(None)
    return {"ok": True, "default_model": m.name, "image_models": m.loaded and m.name != "depth",
            "gpus": models.gpu_info(), "models": [x.status() for x in models.MODELS.values()],
            "foundationpose": pose6d.service_status(),
            "stream_models": vlm.all_statuses(),
            "dataset": COLLECTOR.status()}


@app.get("/models")
def list_models():
    return {"current": _settings, "models": [x.status() for x in models.MODELS.values()],
            "stream_models": vlm.all_statuses()}


@app.post("/settings")
async def set_settings(request: Request):
    body = await request.json()
    if "model" in body:
        try:
            m = models.get(body["model"])
        except KeyError as e:
            raise HTTPException(400, str(e))
        _settings["model"] = m.name
        if not m.loaded:
            m.error = None  # choosing it again retries a failed load (e.g. after gaining access)
        threading.Thread(target=m.ensure_loaded, daemon=True).start()
    if "prompts" in body:
        p = body["prompts"]
        _settings["prompts"] = [s.strip() for s in (p.split(",") if isinstance(p, str) else p) if s.strip()]
    if "pose6d" in body:
        if body["pose6d"] not in pose6d.MODES:
            raise HTTPException(400, f"pose6d must be one of {pose6d.MODES}")
        _settings["pose6d"] = body["pose6d"]
    if "vlm_model" in body:
        try:
            sm = vlm.get(body["vlm_model"])
        except KeyError as e:
            raise HTTPException(400, str(e))
        _settings["vlm_model"] = sm.name
    if "vlm_mode" in body:
        if body["vlm_mode"] not in vlm.MODES:
            raise HTTPException(400, f"vlm_mode must be one of {vlm.MODES}")
        _settings["vlm_mode"] = body["vlm_mode"]
    if ("vlm_model" in body or "vlm_mode" in body) and _settings["vlm_mode"] != "off":
        vlm.request_load(_settings["vlm_model"])
    if "vlm_goal" in body:
        _settings["vlm_goal"] = str(body["vlm_goal"] or "").strip()
    if "collect_mode" in body or "collect_session" in body:
        try:
            st = COLLECTOR.configure(mode=body.get("collect_mode"), session=body.get("collect_session"))
        except ValueError as e:
            raise HTTPException(400, str(e))
        _settings["collect_mode"], _settings["collect_session"] = st["mode"], st["session"]
    if "collect_source" in body:
        _settings["collect_source"] = str(body["collect_source"] or "live")
    return _settings


@app.post("/perceive_views")
async def perceive_views_route(request: Request):
    body = await request.body()
    if len(body) > MAX_BODY:
        raise HTTPException(413, "request too large")
    try:
        with zipfile.ZipFile(io.BytesIO(body)) as z:
            files = {n: z.read(n) for n in z.namelist()}
        req = json.loads(files.pop("request.json", b"{}"))
    except (zipfile.BadZipFile, ValueError) as e:
        raise HTTPException(400, f"bad request archive: {e}")
    return await run_in_threadpool(_run, files, req)


@app.post("/perceive")
async def perceive_route(request: Request, camera: str = "top", arm: str = "left", prompts: str | None = None,
                         model: str | None = None, pose6d: str | None = None, joints: str | None = None,
                         footprint_m: float = 0.06, mask_arms: bool = True):
    body = await request.body()
    try:
        j = [float(x) for x in joints.split(",")] if joints else None
    except ValueError:
        raise HTTPException(400, "joints must be 12 comma-separated numbers")
    if j is not None and len(j) != 12:
        raise HTTPException(400, f"joints needs 12 values, got {len(j)}")
    req = {"arm": arm, "joints": j, "mask_arms": mask_arms, "footprint_m": footprint_m, "model": model,
           "pose6d": pose6d, "prompts": None if prompts is None else [p for p in prompts.split(",") if p.strip()]}
    return await run_in_threadpool(_run, {f"{camera}.npz": body}, req)


@app.post("/rerun")
async def rerun(source: str = "live"):
    with _last_lock:
        frames, req = _slot(source)["frames"], _slot(source)["request"]
    if not frames:
        raise HTTPException(404, "nothing received yet")
    return await run_in_threadpool(_run, dict(frames), dict(req))


@app.get("/latest")
def latest(source: str = "live"):
    global _active_source
    _active_source = source
    with _last_lock:
        slot = _slot(source)
        return {"seq": slot["seq"], "result": slot["result"], "settings": _settings, "source": source,
                "stream": slot["stream"], "stream_error": slot["stream_error"],
                "dataset": COLLECTOR.status(),
                "sources": {k: v["seq"] for k, v in _SOURCES.items() if v["result"] is not None}}


@app.post("/describe")
async def describe_route(request: Request, source: str = "live"):
    raw = await request.body()
    body = json.loads(raw) if raw.strip() else {}
    if "vlm_goal" in body:
        _settings["vlm_goal"] = str(body["vlm_goal"] or "").strip()
    try:
        return await run_in_threadpool(
            _describe_slot, source, body.get("goal", body.get("vlm_goal")), body.get("vlm_model")
        )
    except KeyError as e:
        raise HTTPException(400, str(e))
    except LookupError as e:
        raise HTTPException(404, str(e))
    except RuntimeError as e:
        raise HTTPException(503, str(e))


@app.get("/dataset")
def dataset_status():
    return COLLECTOR.status()


@app.post("/dataset/snap")
async def dataset_snap(source: str = "live", describe_first: bool = False):
    if describe_first:
        try:
            await run_in_threadpool(_describe_slot, source)
        except (LookupError, RuntimeError):
            pass
    with _last_lock:
        slot = _slot(source)
        frames, res, req, cloud, s3d, sinfo = (
            slot["frames"], slot["result"], slot["request"] or {}, slot["cloud"], slot["scene3d"], slot["stream"]
        )
    if not frames or not res:
        raise HTTPException(404, f"nothing received yet on channel {source!r}")
    sample = await run_in_threadpool(COLLECTOR.save_sample, frames, res, req, cloud, s3d, sinfo, "manual")
    return {"sample": sample, "dataset": COLLECTOR.status()}


@app.post("/dataset/reset")
async def dataset_reset(request: Request):
    raw = await request.body()
    body = json.loads(raw) if raw.strip() else {}
    st = await run_in_threadpool(COLLECTOR.reset_session, body.get("session"), bool(body.get("wipe", False)))
    _settings["collect_session"] = st["session"]
    return st


@app.get("/dataset/export.zip")
async def dataset_export():
    data = await run_in_threadpool(COLLECTOR.export_zip)
    headers = {
        "Content-Disposition": f'attachment; filename="{COLLECTOR.session}.zip"',
        "Cache-Control": "no-store",
    }
    return Response(data, media_type="application/zip", headers=headers)


_PLANNER = None


@app.post("/plan")
async def plan_route(request: Request, source: str = "live"):
    """Plan a pick-and-place for one object of the channel's latest scene: body
    {"object_id": int, "target_xy": [x, y] (default: the free spot), "arm": "auto"|"left"|"right"}.
    Plans only: nothing is sent to the robot."""
    global _PLANNER
    raw = await request.body()
    body = json.loads(raw) if raw.strip() else {}
    with _last_lock:
        slot = _slot(source)
        res, req = slot["result"], slot["request"] or {}
    if not res or not res.get("objects"):
        raise HTTPException(404, f"no 3D objects on channel {source!r} yet")
    if req.get("joints") is None:
        raise HTTPException(422, "this channel's frames came without joint angles; planning needs them")
    if "object_id" not in body:
        raise HTTPException(400, "object_id is required")
    if _PLANNER is None:
        from robohack.plan.planner import Planner
        _PLANNER = Planner(CALIB)

    def run():
        p = _PLANNER.plan_pick_place(res, req["joints"], int(body["object_id"]), body.get("target_xy"),
                                     body.get("arm", "auto"), frame_arm=req.get("arm", "left"))
        return {**p.as_dict(), "object_id": int(body["object_id"]), "source": source, "seq": res.get("seq")}
    return await run_in_threadpool(run)


@app.get("/latest/scene3d")
def latest_scene3d(source: str = "live"):
    with _last_lock:
        slot = _slot(source)
        return {"seq": slot["seq"], **(slot["scene3d"] or {"cameras": [], "objects": [], "points": 0})}


@app.get("/latest/cloud.bin")
def latest_cloud(source: str = "live"):
    """float32 xyz (n x 3) followed by uint8 rgb (n x 3); n is in /latest/scene3d."""
    with _last_lock:
        cloud = _slot(source)["cloud"]
    if cloud is None:
        raise HTTPException(404, "no depth in the last frame set")
    return Response(cloud, media_type="application/octet-stream", headers={"Cache-Control": "no-store"})


_STREAM_PUBLIC = ("phase", "summary", "arms_and_human", "changes", "risks_or_limits", "next_step",
                  "data_tags", "delta_3d", "model", "updated_at")


def _public_stream(stream: dict | None) -> dict | None:
    return {k: v for k, v in (stream or {}).items() if k in _STREAM_PUBLIC} or None


@app.get("/public/latest")
def public_latest(source: str = "live"):
    """Read-only view for the public page (the live.* proxy passes only /public/* and the
    /latest/ 3D and image routes): no settings, dataset or file paths, and it does not change
    which channel the collector follows, as /latest does."""
    if source not in ("live", "replay"):
        raise HTTPException(404, "unknown source")
    with _last_lock:
        slot = _slot(source)
        res, stream, seq = slot["result"], slot["stream"], slot["seq"]
    return {"seq": seq, "source": source, "result": res, "stream": _public_stream(stream),
            "models": {"image": _settings.get("model"), "pose6d": _settings.get("pose6d"),
                       "stream": _settings.get("vlm_model") if _settings.get("vlm_mode") != "off" else None},
            "sources": {k: v["seq"] for k, v in _SOURCES.items() if k in ("live", "replay") and v["result"] is not None}}


# --- view-only model swaps for the public page: rerun the channel's latest frames with
# another model, cached per frame set and choice. Never stored as the channel's result,
# so the shared settings, the collector and the stream monitor are untouched.
_VIEWS: dict[tuple, dict] = {}
_view_lock = threading.Lock()   # one side run at a time
# Public view requests run on their own small pool, so visitors waiting for a side run
# never hold the threads that receive the cameras' frames.
_VIEW_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=3, thread_name_prefix="public-view")


async def _in_view_pool(fn, *args):
    return await asyncio.get_running_loop().run_in_executor(_VIEW_POOL, fn, *args)
VIEW_POSE6D = ("off", "refine")  # "register" is too slow to run for visitors
VIEW_MIN_S = 2.0                 # rerun a choice at most this often


def _view_choices() -> dict:
    image = ["depth"] + [m.name for m in models.MODELS.values()
                         if m.name != "depth" and m.loaded and not m.error]
    fp = pose6d.service_status()
    return {"model": image, "pose6d": list(VIEW_POSE6D) if fp.get("loaded") else ["off"],
            "default": {"model": _settings["model"], "pose6d": _settings["pose6d"]}}


def _view(source: str, model: str | None, mode6d: str | None) -> dict:
    """The channel's latest result with `model` / `mode6d` (None = the shared setting)."""
    if source not in ("live", "replay"):
        raise HTTPException(404, "unknown source")
    ch = _view_choices()
    model = model or _settings["model"]
    mode6d = mode6d or _settings["pose6d"]
    # the station's own setting is always allowed, even while its model is still loading
    if model not in ch["model"] + [_settings["model"]] or mode6d not in ch["pose6d"] + [_settings["pose6d"]]:
        raise HTTPException(404, "not offered")
    with _last_lock:
        slot = _slot(source)
        base = {"seq": slot["seq"], "out": slot["result"], "images": slot["images"],
                "cloud": slot["cloud"], "scene3d": slot["scene3d"]}
        frames, req = slot["frames"], slot["request"]
    if model == _settings["model"] and mode6d == _settings["pose6d"] or not frames:
        return {**base, "shared": True}
    key = (source, model, mode6d)

    def fresh(h):
        return h and (h["seq"] == base["seq"] or time.monotonic() - h["t"] < VIEW_MIN_S)

    hit = _VIEWS.get(key)
    if fresh(hit):
        return hit
    if not _view_lock.acquire(blocking=hit is None):
        return hit  # another run is busy: the last result for this choice will do
    try:
        hit = _VIEWS.get(key)
        if fresh(hit):  # computed by the run we waited for
            return hit
        try:
            out, images, cloud, scene3d, _ = _compute(dict(frames), {**req, "model": model, "pose6d": mode6d})
        except HTTPException as e:  # e.g. no table found this way: show the station's result
            return {**base, "shared": True, "view_error": f"{model}: {e.detail}"}
        out.update(seq=base["seq"], source=source)
        _VIEWS[key] = hit = {"seq": base["seq"], "t": time.monotonic(), "out": out, "images": images,
                             "cloud": cloud, "scene3d": scene3d, "shared": False}
        return hit
    finally:
        _view_lock.release()


@app.get("/public/view")
async def public_view(source: str = "live", model: str | None = None, pose6d_mode: str | None = None):
    """The latest result as the chosen model would see it, for the public page."""
    v = await _in_view_pool(_view, source, model, pose6d_mode)
    with _last_lock:
        stream = _slot(source)["stream"]
    return {"seq": v["seq"], "source": source, "result": v["out"], "shared": v["shared"],
            "view_error": v.get("view_error"), "choices": _view_choices(), "stream": _public_stream(stream)}


@app.get("/public/view/scene3d")
async def public_view_scene3d(source: str = "live", model: str | None = None, pose6d_mode: str | None = None):
    v = await _in_view_pool(_view, source, model, pose6d_mode)
    return {"seq": v["seq"], **(v["scene3d"] or {"cameras": [], "objects": [], "points": 0})}


@app.get("/public/view/cloud.bin")
async def public_view_cloud(source: str = "live", model: str | None = None, pose6d_mode: str | None = None):
    v = await _in_view_pool(_view, source, model, pose6d_mode)
    if v["cloud"] is None:
        raise HTTPException(404, "no 3D points")
    return Response(v["cloud"], media_type="application/octet-stream", headers={"Cache-Control": "no-store"})


@app.get("/public/view/{cam}/{kind}.jpg")
async def public_view_image(cam: str, kind: str, source: str = "live", model: str | None = None,
                            pose6d_mode: str | None = None):
    v = await _in_view_pool(_view, source, model, pose6d_mode)
    img = (v["images"] or {}).get(f"{cam}/{kind}.jpg")
    if img is None:
        raise HTTPException(404, "no such image")
    return Response(img, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/latest/{cam}/{kind}.jpg")
def latest_image(cam: str, kind: str, source: str = "live"):
    with _last_lock:
        img = _slot(source)["images"].get(f"{cam}/{kind}.jpg")
    if img is None:
        raise HTTPException(404, "no such image")
    return Response(img, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
