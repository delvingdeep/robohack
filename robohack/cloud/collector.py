"""Side-channel 3D perception & Cosmos 3 stream dataset collector.

Saves synchronized multi-camera RGB + lossless 16-bit depth PNGs + calibrated 4x4 camera
extrinsics (`T_base_cam`) + 12D arm joints + fused 3D point clouds (`xyz` + `rgb` in arm base
metres) + 3D/6D object poses + NVIDIA Cosmos 3 stream annotations into an episode folder:

    <root>/<session>/
        manifest.jsonl               one JSON record per captured 3D sample
        samples/<id>_<cam>.jpg       colour image
        samples/<id>_<cam>.depth.png lossless 16-bit depth in millimetres (0 = no reading)
        samples/<id>_<cam>.meta.json camera intrinsics & relay metadata (robohack.pose.wire)
        samples/<id>_cloud.npz       fused 3D point cloud: xyz float32 (N,3), rgb uint8 (N,3)

Collection modes:
    off         only manual `snap()` captures save to disk
    smart       auto-captures when 3D poses/joints change or Cosmos 3 flags a new worthy event
    continuous  auto-captures at up to `min_interval_s` for continuous 3D trajectories
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import threading
import time
import zipfile
from collections import deque
from pathlib import Path

import numpy as np

from robohack.cloud.vlm import scene_delta
from robohack.pose.wire import encode

MODES = ("off", "smart", "continuous")
DEFAULT_DIR = Path(os.environ.get("ROBOHACK_DATA_DIR", Path.home() / "robohack_datasets")).expanduser()


def _clean_session(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9._-]+", "_", name.strip()).strip("_")
    return s[:64] or time.strftime("3d_session_%Y%m%d_%H%M%S")


class DatasetCollector:
    def __init__(self, root: Path = DEFAULT_DIR):
        self.root = Path(root)
        self.mode = os.environ.get("ROBOHACK_COLLECT_MODE", "off")
        if self.mode not in MODES:
            self.mode = "off"
        self.session = _clean_session(os.environ.get("ROBOHACK_COLLECT_SESSION", "3d_perception_s1"))
        self.min_interval_s = 2.0
        self._lock = threading.Lock()
        self._count = 0
        self._bytes = 0
        self._last_save_t = 0.0
        self._last_saved_result: dict | None = None
        self._last_saved_joints: list[float] | None = None
        self._last_saved_phase: str | None = None
        self._recent: deque[dict] = deque(maxlen=10)
        self._load_existing()

    @property
    def session_dir(self) -> Path:
        return self.root / self.session

    def _load_existing(self) -> None:
        self._count, self._bytes = 0, 0
        self._recent.clear()
        self._last_saved_result = None
        self._last_saved_joints = None
        self._last_saved_phase = None
        mf = self.session_dir / "manifest.jsonl"
        if not mf.exists():
            return
        for p in self.session_dir.rglob("*"):
            if p.is_file():
                self._bytes += p.stat().st_size
        for line in mf.read_text().splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            self._count += 1
            self._recent.append(self._summary_row(rec))

    def configure(self, mode: str | None = None, session: str | None = None) -> dict:
        with self._lock:
            if mode is not None:
                if mode not in MODES:
                    raise ValueError(f"collect mode must be one of {MODES}")
                self.mode = mode
            if session is not None and _clean_session(session) != self.session:
                self.session = _clean_session(session)
                self._load_existing()
            return self.status()

    def reset_session(self, session: str | None = None, wipe: bool = False) -> dict:
        with self._lock:
            if session:
                self.session = _clean_session(session)
            elif not wipe:
                self.session = time.strftime("3d_session_%Y%m%d_%H%M%S")
            if wipe and self.session_dir.exists():
                shutil.rmtree(self.session_dir)
            self._load_existing()
            return self.status()

    @staticmethod
    def _summary_row(rec: dict) -> dict:
        cs = rec.get("cosmos_stream") or {}
        named = [o["label"] for o in rec.get("objects_3d", []) if o.get("label") != "object"]
        return {
            "sample_id": rec["sample_id"],
            "captured_at": rec["captured_at"],
            "source": rec.get("source", "live"),
            "trigger": rec.get("trigger", "manual"),
            "n_objects": len(rec.get("objects_3d", [])),
            "named": named[:5],
            "points_3d": rec.get("points_3d", 0),
            "depth_cameras": rec.get("depth_cameras", []),
            "phase": cs.get("phase") or "",
            "tags": cs.get("data_tags") or [],
            "summary": (cs.get("summary") or "")[:140],
        }

    def status(self) -> dict:
        return {
            "mode": self.mode,
            "modes": list(MODES),
            "session": self.session,
            "dir": str(self.session_dir),
            "count": self._count,
            "size_mb": round(self._bytes / (1024 * 1024), 2),
            "recent": list(reversed(self._recent)),
        }

    def maybe_collect(self, frames: dict, result: dict, request: dict, cloud: bytes | None,
                      scene3d: dict | None, stream_info: dict | None) -> dict | None:
        if self.mode == "off":
            return None
        now = time.monotonic()
        if now - self._last_save_t < self.min_interval_s:
            return None
        joints = request.get("joints")
        trigger = "continuous"
        if self.mode == "smart":
            delta, changed = scene_delta(result, self._last_saved_result, joints, self._last_saved_joints)
            phase = (stream_info or {}).get("phase")
            worthy = bool((stream_info or {}).get("collect_worthy", True))
            if changed:
                trigger = f"smart_3d ({delta[:60]})"
            elif phase and phase != self._last_saved_phase and worthy:
                trigger = f"smart_cosmos ({phase})"
            else:
                return None
        return self.save_sample(frames, result, request, cloud, scene3d, stream_info, trigger=trigger)

    def save_sample(self, frames: dict, result: dict, request: dict, cloud: bytes | None,
                    scene3d: dict | None, stream_info: dict | None, trigger: str = "manual") -> dict:
        with self._lock:
            sdir = self.session_dir / "samples"
            sdir.mkdir(parents=True, exist_ok=True)
            self._count += 1
            sid = f"{self._count:04d}"
            written = 0

            cam_poses = {c["name"]: c["T"] for c in (scene3d or {}).get("cameras", [])}
            cam_records = {}
            depth_cams = []
            for cam in sorted(frames):
                f = frames[cam]
                files = encode(f)
                for fn, data in files.items():
                    out_p = sdir / f"{sid}_{fn}"
                    out_p.write_bytes(data)
                    written += len(data)
                if f.depth_m is not None:
                    depth_cams.append(cam)
                cam_records[cam] = {
                    "rgb_file": f"samples/{sid}_{cam}.jpg",
                    "depth_mm_png": f"samples/{sid}_{cam}.depth.png" if f.depth_m is not None else None,
                    "meta_file": f"samples/{sid}_{cam}.meta.json",
                    "intrinsics": f.K.as_dict() if f.K is not None else None,
                    "T_base_cam": cam_poses.get(cam),
                }

            n_pts = int((scene3d or {}).get("points") or 0)
            cloud_rel = None
            if cloud is not None and n_pts > 0:
                n = len(cloud) // 15
                xyz = np.frombuffer(cloud, dtype=np.float32, count=n * 3).reshape(n, 3)
                rgb = np.frombuffer(cloud, dtype=np.uint8, offset=n * 12, count=n * 3).reshape(n, 3)
                buf = io.BytesIO()
                np.savez_compressed(buf, xyz=xyz, rgb=rgb)
                cb = buf.getvalue()
                (sdir / f"{sid}_cloud.npz").write_bytes(cb)
                written += len(cb)
                cloud_rel = f"samples/{sid}_cloud.npz"
                n_pts = n

            rec = {
                "sample_id": sid,
                "captured_at": round(time.time(), 3),
                "source": result.get("source", "live"),
                "seq": result.get("seq"),
                "trigger": trigger,
                "frame_id": result.get("frame_id", "left_base"),
                "arm": request.get("arm", "left"),
                "joints_rad": request.get("joints"),
                "joints_source": request.get("joints_source"),
                "depth_cameras": depth_cams,
                "cameras": cam_records,
                "points_3d": n_pts,
                "cloud_npz": cloud_rel,
                "table": result.get("table"),
                "free_spot": result.get("free_spot"),
                "model": result.get("model"),
                "pose6d_mode": result.get("pose6d_mode"),
                "objects_3d": result.get("objects", []),
                "detections_2d": result.get("detections_2d", {}),
                "cosmos_stream": stream_info,
            }
            line = (json.dumps(rec) + "\n").encode()
            with open(self.session_dir / "manifest.jsonl", "ab") as mf:
                mf.write(line)
            written += len(line)

            self._bytes += written
            self._last_save_t = time.monotonic()
            self._last_saved_result = result
            self._last_saved_joints = request.get("joints")
            if stream_info and stream_info.get("phase"):
                self._last_saved_phase = stream_info["phase"]
            row = self._summary_row(rec)
            self._recent.append(row)
            return row

    def export_zip(self) -> bytes:
        with self._lock:
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
                if self.session_dir.exists():
                    for p in sorted(self.session_dir.rglob("*")):
                        if p.is_file():
                            z.write(p, f"{self.session}/{p.relative_to(self.session_dir)}")
            return buf.getvalue()
