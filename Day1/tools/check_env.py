"""Verifica rapida di un ambiente: import dei pacchetti chiave e (se serve) GPU."""

import importlib, sys

CHECKS = {
    "gen": ["torch", "diffusers", "transformers", "accelerate", "cv2", "insightface", "onnxruntime"],
    "forensics": [
        "torch",
        "diffusers",
        "open_clip",
        "cv2",
        "mediapipe",
        "lpips",
        "art",
        "foolbox",
        "imwatermark",
        "librosa",
    ],
    "audio": ["torch", "torchaudio", "librosa", "soundfile", "TTS", "audioseal"],
    "face": ["torch", "cv2", "insightface", "onnxruntime", "mediapipe"],
    "vbench": ["torch", "vbench", "pyiqa", "decord", "cv2"],
    "openvoice": ["torch", "librosa", "openvoice", "wavmark", "soundfile"],
    "dfbench": ["torch", "dlib", "cv2", "timm", "albumentations", "kornia", "clip"],
}
name = sys.argv[1] if len(sys.argv) > 1 else "gen"
bad = []
for m in CHECKS[name]:
    try:
        mod = importlib.import_module(m)
        print(f"  ok   {m:14s} {getattr(mod, '__version__', '')}")
    except Exception as e:
        bad.append(m)
        print(f"  FAIL {m:14s} {type(e).__name__}: {str(e)[:80]}")
try:
    import torch

    print(
        f"  torch.cuda.is_available() = {torch.cuda.is_available()}",
        f"({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "",
    )
except Exception:
    pass
try:
    import onnxruntime as ort

    print("  onnxruntime providers:", ort.get_available_providers())
except Exception:
    pass
sys.exit(1 if bad else 0)
