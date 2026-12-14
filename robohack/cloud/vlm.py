"""NVIDIA Cosmos 3 stream watcher & self-aware loop reasoner for perception and 3D data curation.

Feeds a rolling temporal window of overhead frames (t_prev -> now) plus current wrist-camera
views and grounded 3D telemetry (metric object poses, reachability, FoundationPose 6D check,
arm joint motion, and 3D object displacement) into NVIDIA Cosmos 3 (`nvidia/Cosmos3-Edge`) or
other vision-language models (`Qwen/Qwen3-VL-4B-Instruct`).

Outputs structured JSON for:
  1. A self-aware robot perception/planning loop (`phase`, `summary`, `arms_and_human`,
     `changes`, `risks_or_limits`, `ready_to_act`, `next_step`).
  2. Side-channel 3D dataset curation (`collect_worthy`, `data_tags`).
"""

from __future__ import annotations

import io
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections import Counter

import numpy as np
from PIL import Image

COSMOS_URL = os.environ.get("ROBOHACK_COSMOS_URL", "http://127.0.0.1:8702")
COSMOS3_ID = os.environ.get("ROBOHACK_COSMOS3", "nvidia/Cosmos3-Edge")
QWEN3_VL_ID = os.environ.get("ROBOHACK_QWEN_VL", "Qwen/Qwen3-VL-4B-Instruct")
DEFAULT_VLM = os.environ.get("ROBOHACK_DEFAULT_VLM", "cosmos3-edge")
MODES = ("off", "auto", "on_demand")
DEFAULT_GOAL = (
    "Watch the live bimanual robot camera stream, describe what is happening and what changed, "
    "flag human hands or perception limits, tag the scene for 3D dataset collection, and advise the next loop step."
)


def resize_rgb(rgb: np.ndarray, max_w: int = 336) -> Image.Image:
    im = Image.fromarray(rgb)
    if im.width > max_w:
        im = im.resize((max_w, max(1, round(im.height * max_w / im.width))), Image.BILINEAR)
    return im


def scene_delta(curr: dict | None, prev: dict | None, curr_joints: list[float] | None = None,
                prev_joints: list[float] | None = None, move_mm: float = 18.0,
                joint_deg: float = 2.0) -> tuple[str, bool]:
    """Deterministic 3D & joint change summary between two stream snapshots -> (summary, changed)."""
    if not curr:
        return "No 3D scene yet.", False
    if not prev:
        return "Initial observation on this channel.", True
    c_objs = [o for o in curr.get("objects", []) if o.get("label") != "object"]
    p_objs = [o for o in prev.get("objects", []) if o.get("label") != "object"]
    c_counts = Counter(o["label"] for o in c_objs)
    p_counts = Counter(o["label"] for o in p_objs)
    notes: list[str] = []
    for lbl, n in sorted(c_counts.items()):
        if n > p_counts[lbl]:
            notes.append(f"+{n - p_counts[lbl]} {lbl} appeared")
    for lbl, n in sorted(p_counts.items()):
        if n > c_counts[lbl]:
            notes.append(f"-{n - c_counts[lbl]} {lbl} disappeared")
    used: set[int] = set()
    for o in c_objs:
        same = [(i, po) for i, po in enumerate(p_objs) if i not in used and po["label"] == o["label"]]
        if not same:
            continue
        i, po = min(same, key=lambda kv: float(np.linalg.norm(np.subtract(kv[1]["pos_m"], o["pos_m"]))))
        used.add(i)
        d_mm = float(np.linalg.norm(np.subtract(o["pos_m"], po["pos_m"]))) * 1000.0
        if d_mm >= move_mm:
            p = ", ".join(f"{v:.2f}" for v in o["pos_m"])
            notes.append(f"{o['label']} moved {d_mm:.0f} mm to ({p}) m")
    if curr_joints and prev_joints and len(curr_joints) == len(prev_joints):
        dj = float(np.degrees(np.max(np.abs(np.subtract(curr_joints, prev_joints)))))
        if dj >= joint_deg:
            notes.append(f"arm joints moved up to {dj:.1f} deg")
    dc = len(curr.get("objects", [])) - len(prev.get("objects", []))
    if not notes and abs(dc) >= 5:
        notes.append(f"depth blob count shifted by {dc:+d}")
    if notes:
        return "; ".join(notes), True
    return "3D poses and arm joints steady since previous check.", False


def _default_tags(result: dict | None, changed: bool) -> list[str]:
    if not result:
        return ["2d_only"]
    tags = []
    labels = sorted({o["label"].replace(" ", "_") for o in result.get("objects", []) if o.get("label") != "object"})
    tags.extend(labels[:4])
    if any(o.get("pose6d") for o in result.get("objects", [])):
        tags.append("6d_pose")
    tags.append("scene_change" if changed else "static_scene")
    return tags[:6]


def _build_prompt(result: dict | None, delta: str, view_labels: list[str], goal: str) -> str:
    lines = [f"Images in order: {', '.join(view_labels)}."]
    if result:
        named = [o for o in result.get("objects", []) if o.get("label") != "object"]
        unnamed = len(result.get("objects", [])) - len(named)
        if named:
            items = []
            for o in named[:10]:
                pos = ", ".join(f"{v:.2f}" for v in o["pos_m"])
                reach = "reachable" if o.get("reachable") else "out-of-reach"
                p6 = o.get("pose6d")
                s6 = f", 6D:{'ok' if p6['check'] == 'ok' else 'unsure'}(tilt {p6['tilt_deg']}deg)" if p6 else ""
                items.append(f"{o['label']} at ({pos})m [{reach}{s6}]")
            lines.append("3D objects (arm base frame): " + "; ".join(items) + ".")
        if unnamed > 0:
            lines.append(f"Unlabelled 3D tabletop blobs: {unnamed}.")
        dets2d = {c: [d["label"] for d in ds] for c, ds in (result.get("detections_2d") or {}).items() if ds}
        if dets2d:
            lines.append("2D camera detections: " + ", ".join(f"{c}={v}" for c, v in dets2d.items()) + ".")
        fs = result.get("free_spot")
        if fs:
            p = ", ".join(f"{v:.2f}" for v in fs["pos_m"])
            lines.append(f"Clear table spot: ({p})m, radius {fs['free_radius_m']*100:.0f}cm.")
        sk = result.get("skipped") or {}
        if sk:
            lines.append("Cameras without 3D depth: " + ", ".join(f"{c} ({why})" for c, why in sk.items()) + ".")
        lines.append(f"Measured 3D/joint delta: {delta}")
    lines.append(f"Goal: {goal or DEFAULT_GOAL}")
    lines.append(
        "Valid phase values: idle, human_activity, robot_motion, grasping, placing, rearranged.\n"
        "Keep every text field concise (under 22 words each). Output ONLY one valid JSON object (no markdown fences):\n"
        '{"phase": "idle", '
        '"summary": "1-2 short sentences on what is on the table and happening now", '
        '"arms_and_human": "state of both robot arms and whether any human hand is visible", '
        '"changes": "notable visual or 3D changes", '
        '"risks_or_limits": "reachability, occlusion, human safety, or depth limits", '
        '"ready_to_act": true, '
        '"collect_worthy": true, '
        '"data_tags": ["short_tag1", "short_tag2"], '
        '"next_step": "concise next step for perception/data collection or robot loop"}'
    )
    return "\n".join(lines)


def parse_response(raw: str, delta: str, fallback_tags: list[str], default_worthy: bool) -> dict:
    """Extract optional <think>...</think> trace plus the structured JSON payload."""
    reasoning = ""
    body = raw.strip()
    tm = re.search(r"<think>(.*?)</think>", body, flags=re.S)
    if tm:
        reasoning = tm.group(1).strip()
        body = (body[:tm.start()] + body[tm.end():]).strip()
    elif "<think>" in body:
        parts = body.split("</think>", 1)
        if len(parts) == 2:
            reasoning = parts[0].replace("<think>", "").strip()
            body = parts[1].strip()
    jm = re.search(r"\{.*\}", body, flags=re.S)
    if jm:
        try:
            obj = json.loads(jm.group(0))
            if isinstance(obj, dict) and ("summary" in obj or "phase" in obj):
                tags = obj.get("data_tags")
                clean_tags = [str(t).strip().lower().replace(" ", "_") for t in tags if str(t).strip()][:8] \
                    if isinstance(tags, list) and tags else fallback_tags
                raw_phase = str(obj.get("phase") or "idle").strip().split("|")[0].strip()
                return {
                    "phase": raw_phase or "idle",
                    "summary": str(obj.get("summary") or "").strip(),
                    "arms_and_human": str(obj.get("arms_and_human") or "").strip(),
                    "changes": str(obj.get("changes") or delta).strip(),
                    "risks_or_limits": str(obj.get("risks_or_limits") or "").strip(),
                    "ready_to_act": bool(obj.get("ready_to_act", True)),
                    "collect_worthy": bool(obj.get("collect_worthy", default_worthy)),
                    "data_tags": clean_tags,
                    "next_step": str(obj.get("next_step") or obj.get("loop_action") or "").strip(),
                    "reasoning": reasoning,
                }
        except ValueError:
            pass
    return {
        "phase": "active" if default_worthy else "idle",
        "summary": (body or reasoning)[:480] or "No stream description generated.",
        "arms_and_human": "",
        "changes": delta,
        "risks_or_limits": "",
        "ready_to_act": True,
        "collect_worthy": default_worthy,
        "data_tags": fallback_tags,
        "next_step": "",
        "reasoning": reasoning if body else "",
    }


class _HFWeights:
    """Shared Hugging Face processor + ImageTextToText weights so fast/thinking presets share VRAM."""

    def __init__(self, model_id: str):
        self.model_id = model_id
        self.device: str | None = None
        self.loaded = False
        self.loading = False
        self.error: str | None = None
        self.load_s: float | None = None
        self.lock = threading.Lock()
        self.run_lock = threading.Lock()

    def ensure_loaded(self) -> bool:
        with self.lock:
            if not self.loaded and self.error is None:
                self.loading = True
                t = time.perf_counter()
                try:
                    import torch
                    from transformers import AutoModelForImageTextToText, AutoProcessor

                    self.torch = torch
                    self.device = os.environ.get("ROBOHACK_VLM_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
                    dtype = torch.bfloat16 if str(self.device).startswith("cuda") else torch.float32
                    self.proc = AutoProcessor.from_pretrained(self.model_id)
                    self.model = AutoModelForImageTextToText.from_pretrained(self.model_id, dtype=dtype).to(self.device).eval()
                    self.loaded = True
                except Exception as e:  # noqa: BLE001
                    self.error = f"{type(e).__name__}: {e}"
                finally:
                    self.load_s = round(time.perf_counter() - t, 1)
                    self.loading = False
        return self.loaded


class StreamReasoner:
    def __init__(self, name: str, description: str, backend: _HFWeights, thinking: bool = False):
        self.name = name
        self.description = description
        self.backend = backend
        self.thinking = thinking

    @property
    def loaded(self) -> bool:
        return self.backend.loaded

    @property
    def error(self) -> str | None:
        return self.backend.error

    @error.setter
    def error(self, val: str | None) -> None:
        self.backend.error = val

    @property
    def busy(self) -> bool:
        return self.backend.loading or self.backend.run_lock.locked()

    def ensure_loaded(self) -> bool:
        return self.backend.ensure_loaded()

    def status(self) -> dict:
        b = self.backend
        return {
            "name": self.name, "model_id": b.model_id, "description": self.description,
            "thinking": self.thinking, "loaded": b.loaded, "loading": b.loading,
            "busy": self.busy, "device": b.device, "error": b.error, "load_s": b.load_s,
        }

    def generate(self, images: list[Image.Image], prompt: str) -> str:
        b = self.backend
        content = [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": prompt}]
        msgs = [{"role": "user", "content": content}]
        kw = {"enable_thinking": self.thinking}
        try:
            inputs = b.proc.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt", **kw
            )
        except TypeError:
            inputs = b.proc.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
            )
        inputs = inputs.to(b.device)
        max_tok = 900 if self.thinking else 380
        with b.torch.inference_mode():
            out = b.model.generate(**inputs, max_new_tokens=max_tok, do_sample=False)
        trimmed = out[0][inputs["input_ids"].shape[1]:]
        return b.proc.decode(trimmed, skip_special_tokens=not self.thinking).replace("<|im_end|>", "").replace("<|endoftext|>", "")

    def check_stream(self, frames: dict, result: dict | None, history: list[dict] | None = None,
                     curr_joints: list[float] | None = None, goal: str = "",
                     use_remote: bool = True) -> dict:
        if not frames:
            raise ValueError("no camera frames available on this channel")
        prev_entry = history[-1] if history else None
        prev_result = prev_entry.get("result") if prev_entry else None
        prev_joints = prev_entry.get("joints") if prev_entry else None
        images: list[Image.Image] = []
        view_labels: list[str] = []
        window_s = 0.0
        if history:
            oldest = history[0]
            if oldest.get("top_thumb") is not None:
                dt = max(0.1, time.time() - oldest.get("ts", time.time()))
                window_s = round(dt, 1)
                images.append(oldest["top_thumb"])
                view_labels.append(f"top_earlier(-{window_s}s)")
        order = [c for c in ("top", "left", "right") if c in frames] + [c for c in sorted(frames) if c not in ("top", "left", "right")]
        for c in order:
            images.append(resize_rgb(frames[c].rgb))
            view_labels.append(f"{c}_now")
        delta, changed = scene_delta(result, prev_result, curr_joints, prev_joints)
        tags = _default_tags(result, changed)
        prompt = _build_prompt(result, delta, view_labels, goal)
        t = time.perf_counter()
        if use_remote and not self.loaded and COSMOS_URL:
            raw = _remote_generate(self.name, images, prompt)
        else:
            if not self.ensure_loaded():
                raise RuntimeError(f"{self.name} unavailable ({self.error})")
            with self.backend.run_lock:
                raw = self.generate(images, prompt)
        ms = round((time.perf_counter() - t) * 1e3, 1)
        parsed = parse_response(raw, delta, tags, default_worthy=changed)
        return {
            **parsed,
            "delta_3d": delta,
            "changed_3d": changed,
            "cameras": order,
            "views_fed": view_labels,
            "window_s": window_s,
            "model": self.name,
            "goal": goal or DEFAULT_GOAL,
            "ms": ms,
            "seq": (result or {}).get("seq"),
            "source": (result or {}).get("source", "live"),
            "updated_at": round(time.time(), 2),
        }


_COSMOS3_WEIGHTS = _HFWeights(COSMOS3_ID)
_QWEN3_WEIGHTS = _HFWeights(QWEN3_VL_ID)

STREAM_MODELS: dict[str, StreamReasoner] = {
    m.name: m for m in (
        StreamReasoner("cosmos3-edge", f"NVIDIA Cosmos 3 Reasoner, fast JSON ({COSMOS3_ID}, 4B)", _COSMOS3_WEIGHTS, thinking=False),
        StreamReasoner("cosmos3-edge-think", f"NVIDIA Cosmos 3 Reasoner, deep CoT <think> ({COSMOS3_ID}, 4B)", _COSMOS3_WEIGHTS, thinking=True),
        StreamReasoner("qwen3-vl-4b", f"Qwen3-VL 4B Instruct ({QWEN3_VL_ID})", _QWEN3_WEIGHTS, thinking=False),
    )
}


def get(name: str | None) -> StreamReasoner:
    name = name or DEFAULT_VLM
    if name not in STREAM_MODELS:
        raise KeyError(f"unknown stream model {name!r}; have {sorted(STREAM_MODELS)}")
    return STREAM_MODELS[name]


_remote_inflight = threading.Lock()


def is_busy(name: str | None = None) -> bool:
    sm = get(name)
    return _remote_inflight.locked() or sm.busy


def all_statuses(timeout_s: float = 0.5) -> list[dict]:
    """Status from the isolated Cosmos 3 service (port 8702) when running, else local status."""
    if COSMOS_URL:
        try:
            with urllib.request.urlopen(f"{COSMOS_URL}/health", timeout=timeout_s) as r:
                remote = {m["name"]: m for m in json.loads(r.read()).get("stream_models", [])}
            if remote:
                out = []
                for k, m in STREAM_MODELS.items():
                    out.append(remote[k] if (k in remote and not m.loaded) else m.status())
                return out
        except (OSError, ValueError):
            pass
    return [m.status() for m in STREAM_MODELS.values()]


def request_load(name: str, timeout_s: float = 2.0) -> None:
    sm = get(name)
    if sm.loaded:
        return
    if COSMOS_URL:
        try:
            req = urllib.request.Request(
                f"{COSMOS_URL}/load", data=json.dumps({"model": sm.name}).encode(),
                method="POST", headers={"Content-Type": "application/json"},
            )
            urllib.request.urlopen(req, timeout=timeout_s).read()
            return
        except OSError:
            pass
    if not sm.loaded:
        sm.error = None
    threading.Thread(target=sm.ensure_loaded, daemon=True).start()


def _remote_generate(model_name: str, images: list[Image.Image], prompt: str, timeout_s: float = 45.0) -> str:
    arrays: dict[str, np.ndarray] = {
        "meta": np.array(json.dumps({"model": model_name, "prompt": prompt, "n_images": len(images)}))
    }
    for i, im in enumerate(images):
        arrays[f"img_{i}"] = np.asarray(im.convert("RGB"), dtype=np.uint8)
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    req = urllib.request.Request(
        f"{COSMOS_URL}/generate", data=buf.getvalue(), method="POST",
        headers={"Content-Type": "application/octet-stream"},
    )
    with _remote_inflight:
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as r:
                return json.loads(r.read())["text"]
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:300]
            raise RuntimeError(f"Cosmos service ({e.code}): {detail}") from e
        except OSError as e:
            raise RuntimeError(f"Cosmos service unreachable at {COSMOS_URL}: {e}") from e
