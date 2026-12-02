"""Scarica i pesi ONNX di FaceFusion (mirror Hugging Face, evita i download a runtime) e quelli di LivePortrait."""

import shutil, os
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
TP = ROOT / "assets" / "third_party"
# FaceFusion
names = {}
for r in ["models-3.0.0", "models-3.1.0", "models-3.2.0", "models-3.3.0", "models-3.4.0", "models-3.5.0"]:
    try:
        for s in HfApi().model_info("facefusion/" + r).siblings:
            names.setdefault(s.rfilename, r)
    except Exception:
        pass
dst = TP / "facefusion" / ".assets" / "models"
dst.mkdir(parents=True, exist_ok=True)
for w in [
    "fairface",
    "2dfan4",
    "arcface_w600k_r50",
    "yoloface_8n",
    "retinaface_10g",
    "scrfd_2.5g",
    "hyperswap_1a_256",
    "hyperswap_1b_256",
    "hyperswap_1c_256",
    "inswapper_128",
    "inswapper_128_fp16",
    "simswap_256",
    "ghost_2_256",
    "blendswap_256",
    "arcface_converter_simswap",
    "arcface_converter_ghost",
    "gfpgan_1.4",
    "codeformer",
    "open_nsfw",
]:
    for ext in (".hash", ".onnx"):
        f = w + ext
        if f in names and not (dst / f).exists():
            shutil.copy(hf_hub_download("facefusion/" + names[f], f), dst / f)
# LivePortrait
snapshot_download(
    "KwaiVGI/LivePortrait",
    local_dir=str(TP / "LivePortrait" / "pretrained_weights"),
    allow_patterns=["liveportrait/*", "insightface/*"],
)
print("pesi terze parti pronti")
