"""Isolated GPU process for NVIDIA Cosmos 3 / VLM stream reasoning (port 8702).

Running Cosmos 3 in its own Python process gives it an independent CUDA context and PyTorch
allocator so concurrent multi-camera `gdino-sam2` inference on port 8700 and FoundationPose
on port 8701 never collide on PyTorch's default CUDA stream.

    PYTHONPATH=~/robohack ~/.local/bin/uv run --extra cloud-gpu \
        uvicorn robohack.cloud.cosmos_service:app --host 127.0.0.1 --port 8702
"""

from __future__ import annotations

import io
import json
import os
import threading

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from PIL import Image

from robohack.cloud import vlm

app = FastAPI(title="Cosmos 3 stream service")
_gpu_lock = threading.Lock()


@app.on_event("startup")
def _preload():
    preload_name = os.environ.get("ROBOHACK_COSMOS_PRELOAD", vlm.DEFAULT_VLM)
    if preload_name and preload_name != "off":
        threading.Thread(target=lambda: vlm.get(preload_name).ensure_loaded(), daemon=True).start()


@app.get("/health")
def health():
    return {"running": True, "stream_models": [m.status() for m in vlm.STREAM_MODELS.values()]}


@app.post("/load")
async def load_model(request: Request):
    body = await request.json()
    try:
        sm = vlm.get(body.get("model"))
    except KeyError as e:
        raise HTTPException(400, str(e))
    if not sm.loaded:
        sm.error = None
    threading.Thread(target=sm.ensure_loaded, daemon=True).start()
    return sm.status()


@app.post("/generate")
async def generate_route(request: Request):
    raw = await request.body()
    try:
        z = np.load(io.BytesIO(raw), allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        n_imgs = int(meta["n_images"])
        images = [Image.fromarray(z[f"img_{i}"]) for i in range(n_imgs)]
        sm = vlm.get(meta.get("model"))
    except KeyError as e:
        raise HTTPException(400, str(e))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"bad request: {type(e).__name__}: {e}")
    if not sm.ensure_loaded():
        raise HTTPException(503, f"{sm.name} unavailable ({sm.error})")
    with _gpu_lock:
        text = sm.generate(images, str(meta["prompt"]))
    return {"text": text, "model": sm.name}
