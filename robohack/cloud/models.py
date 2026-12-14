"""Switchable image models for the perception server.

Every model turns one colour image + text prompts into labelled masks; the 3D part
(table, poses, free space) is the same for all of them. Pick one per request with
`model=<name>`; models load on first use and then stay on the GPU, so switching is
instant after the first call.

    depth        no image model: objects are whatever stands up off the table
    gdino-sam2   Grounding DINO boxes from the prompts, SAM 2.1 masks in those boxes
    sam3         SAM 3: prompts straight to masks (weights are gated on Hugging Face:
                 request access to facebook/sam3 and set HF_TOKEN on the server)

Settings (environment):
    ROBOHACK_DEFAULT_MODEL   model used when a request names none (default: gdino-sam2)
    ROBOHACK_PRELOAD         comma list loaded at start-up, e.g. "sam3,gdino-sam2"
    ROBOHACK_DEVICES         JSON {model: device}, e.g. '{"sam3": "cuda:1"}' on a 2-GPU VM
    ROBOHACK_DETECTOR / ROBOHACK_SEGMENTER / ROBOHACK_SAM3   Hugging Face model ids

To add a model: subclass ImageModel, implement load() and predict(), add it to MODELS.
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass

import numpy as np

DETECTOR_ID = os.environ.get("ROBOHACK_DETECTOR", "IDEA-Research/grounding-dino-base")
SEGMENTER_ID = os.environ.get("ROBOHACK_SEGMENTER", "facebook/sam2.1-hiera-large")
SAM3_ID = os.environ.get("ROBOHACK_SAM3", "facebook/sam3")
DEFAULT_MODEL = os.environ.get("ROBOHACK_DEFAULT_MODEL", "gdino-sam2")


@dataclass
class Detection:
    label: str
    score: float
    box_xyxy: list[float]
    mask: np.ndarray | None = None


def match_prompt(label: str, prompts: list[str]) -> str:
    """Map a detector's free-text label back to one of the prompts. Grounding DINO can return
    merged phrases ("orange block yellow block"); the same object must get the same name in
    every camera so its views are fused into one object."""
    label = label.strip().lower()
    clean = [p.strip().lower() for p in prompts if p.strip()]
    if label in clean:
        return label
    starts = [p for p in clean if label.startswith(p)]
    if starts:
        return max(starts, key=len)
    words = set(label.split())
    best = max(clean, key=lambda p: (len(words & set(p.split())), -abs(len(p) - len(label))), default=label)
    return best if words & set(best.split()) else label


def _device_for(name: str) -> str:
    devices = json.loads(os.environ.get("ROBOHACK_DEVICES", "{}") or "{}")
    if name in devices:
        return devices[name]
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


class ImageModel:
    name = ""
    description = ""
    uses_gpu = True

    def __init__(self):
        self.device: str | None = None
        self.loaded = False
        self.error: str | None = None
        self.load_s: float | None = None
        self.lock = threading.Lock()

    def ensure_loaded(self) -> bool:
        with self.lock:
            if not self.loaded and self.error is None:
                t = time.perf_counter()
                try:
                    self.device = _device_for(self.name) if self.uses_gpu else "cpu"
                    self.load()
                    self.loaded = True
                except Exception as e:  # missing deps, weights or access: report, keep serving
                    self.error = f"{type(e).__name__}: {e}"
                self.load_s = round(time.perf_counter() - t, 1)
        return self.loaded

    def run(self, rgb: np.ndarray, prompts: list[str]) -> list[Detection]:
        return self.run_batch([rgb], prompts)[0]

    def run_batch(self, rgbs: list[np.ndarray], prompts: list[str]) -> list[list[Detection]]:
        """All cameras in one call (one GPU batch where the model supports it)."""
        with self.lock:  # one inference at a time per model (shared GPU memory)
            return self.predict_batch(rgbs, prompts)

    def predict_batch(self, rgbs: list[np.ndarray], prompts: list[str]) -> list[list[Detection]]:
        return [self.predict(rgb, prompts) for rgb in rgbs]

    def autocast(self):
        """bfloat16 on the GPU (about 2x faster, same results for these models)."""
        import contextlib
        if not str(self.device).startswith("cuda") or os.environ.get("ROBOHACK_FP32"):
            return contextlib.nullcontext()
        return self.torch.autocast("cuda", dtype=self.torch.bfloat16)

    def status(self) -> dict:
        return {"name": self.name, "description": self.description, "loaded": self.loaded,
                "device": self.device, "error": self.error, "load_s": self.load_s}

    def load(self) -> None:
        raise NotImplementedError

    def predict(self, rgb: np.ndarray, prompts: list[str]) -> list[Detection]:
        raise NotImplementedError


class DepthOnly(ImageModel):
    name = "depth"
    description = "No image model: anything standing up off the table (CPU)"
    uses_gpu = False

    def ensure_loaded(self) -> bool:
        self.loaded, self.device = True, "cpu"
        return True


class GroundingDinoSam2(ImageModel):
    name = "gdino-sam2"
    description = f"Grounding DINO boxes + SAM 2.1 masks ({DETECTOR_ID.split('/')[-1]}, {SEGMENTER_ID.split('/')[-1]})"

    def load(self) -> None:
        import torch
        from transformers import (AutoModelForZeroShotObjectDetection, AutoProcessor,
                                  Sam2Model, Sam2Processor)
        self.torch = torch
        self.det_proc = AutoProcessor.from_pretrained(DETECTOR_ID)
        self.det = AutoModelForZeroShotObjectDetection.from_pretrained(DETECTOR_ID).to(self.device).eval()
        self.seg_proc = Sam2Processor.from_pretrained(SEGMENTER_ID)
        self.seg = Sam2Model.from_pretrained(SEGMENTER_ID).to(self.device).eval()

    def predict(self, rgb, prompts):
        return self.predict_batch([rgb], prompts)[0]

    def predict_batch(self, rgbs, prompts, box_threshold: float = 0.30, text_threshold: float = 0.25):
        from PIL import Image
        if not prompts:
            return [[] for _ in rgbs]
        images = [Image.fromarray(r) for r in rgbs]
        text = ". ".join(p.strip().lower().rstrip(".") for p in prompts) + "."
        inputs = self.det_proc(images=images, text=[text] * len(images), return_tensors="pt",
                               padding=True).to(self.device)
        with self.torch.inference_mode(), self.autocast():
            out = self.det(**inputs)
        res = self.det_proc.post_process_grounded_object_detection(
            out, inputs.input_ids, threshold=box_threshold, text_threshold=text_threshold,
            target_sizes=[im.size[::-1] for im in images])
        all_dets = []
        for image, r in zip(images, res):
            labels = r.get("text_labels", r.get("labels"))
            dets = [Detection(match_prompt(str(l), prompts), float(s), [float(v) for v in b])
                    for l, s, b in zip(labels, r["scores"].float().tolist(), r["boxes"].float().tolist())]
            if dets:  # SAM 2 per image: each has its own number of boxes
                seg_in = self.seg_proc(images=image, input_boxes=[[d.box_xyxy for d in dets]],
                                       return_tensors="pt").to(self.device)
                with self.torch.inference_mode(), self.autocast():
                    seg_out = self.seg(**seg_in, multimask_output=False)
                masks = self.seg_proc.post_process_masks(seg_out.pred_masks.float().cpu(),
                                                         seg_in["original_sizes"])[0]
                for d, m in zip(dets, masks):
                    d.mask = m.squeeze().numpy().astype(bool)
            all_dets.append(dets)
        return all_dets


class Sam3(ImageModel):
    name = "sam3"
    description = f"SAM 3: text prompts straight to masks ({SAM3_ID})"

    def load(self) -> None:
        import torch
        from transformers import Sam3Model, Sam3Processor
        self.torch = torch
        self.proc = Sam3Processor.from_pretrained(SAM3_ID)
        self.model = Sam3Model.from_pretrained(SAM3_ID).to(self.device).eval()

    def predict(self, rgb, prompts):
        return self.predict_batch([rgb], prompts)[0]

    def predict_batch(self, rgbs, prompts, threshold: float = 0.4, mask_threshold: float = 0.5):
        from PIL import Image
        images = [Image.fromarray(r) for r in rgbs]
        all_dets: list[list[Detection]] = [[] for _ in images]
        for p in (p.strip() for p in prompts):
            if not p:
                continue
            inputs = self.proc(images=images, text=[p] * len(images), return_tensors="pt").to(self.device)
            with self.torch.inference_mode(), self.autocast():
                out = self.model(**inputs)
            res = self.proc.post_process_instance_segmentation(
                out, threshold=threshold, mask_threshold=mask_threshold,
                target_sizes=inputs.get("original_sizes").tolist())
            for dets, r in zip(all_dets, res):
                for m, b, sc in zip(r["masks"], r["boxes"], r["scores"]):
                    dets.append(Detection(p, float(sc), [float(v) for v in b.float().tolist()],
                                          np.asarray(m.cpu()).astype(bool)))
        return all_dets


MODELS: dict[str, ImageModel] = {m.name: m for m in (DepthOnly(), GroundingDinoSam2(), Sam3())}


def get(name: str | None) -> ImageModel:
    name = name or DEFAULT_MODEL
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; have {sorted(MODELS)}")
    return MODELS[name]


def preload() -> None:
    for n in filter(None, (s.strip() for s in os.environ.get("ROBOHACK_PRELOAD", "").split(","))):
        get(n).ensure_loaded()


def gpu_info() -> list[dict]:
    try:
        import torch
    except ImportError:
        return []
    if not torch.cuda.is_available():
        return []
    out = []
    for i in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(i)
        out.append({"device": f"cuda:{i}", "name": torch.cuda.get_device_name(i),
                    "used_gb": round((total - free) / 2**30, 1), "total_gb": round(total / 2**30, 1)})
    return out
