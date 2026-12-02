"""Verifica dell'installazione (solo libreria standard: si puo' lanciare con qualunque Python).
python tools/verify_setup.py [--smoke]      --smoke = prova reale di DeepfakeBench su 2 video (~1 minuto, richiede GPU)"""

import sys, os, json, subprocess, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from dfl_config import env_python, DFB_DIR, SYNTH_DATA

ok_all = True


def line(ok, msg):
    global ok_all
    ok_all &= bool(ok)
    print(("  ok    " if ok else "  MANCA ") + msg)


print("== Ambienti conda")
ENVS = {
    "gen": ("dfl-gen",),
    "forensics": ("dfl-forensics",),
    "audio": ("dfl-audio",),
    "face": ("dfl-face",),
    "vbench": ("dfl-vbench",),
    "openvoice": ("dfl-openvoice",),
    "dfbench": ("dfl-dfbench", "DeepfakeBench"),
}
PY = {}
for k, names in ENVS.items():
    try:
        PY[k] = env_python(*names)
        r = subprocess.run([PY[k], str(ROOT / "tools" / "check_env.py"), k], capture_output=True, text=True)
        line(
            r.returncode == 0,
            f"{names[0]}: import dei pacchetti chiave"
            + ("" if r.returncode == 0 else "\n" + r.stdout[-400:]),
        )
    except FileNotFoundError:
        line(False, f"{names[0]}: ambiente non trovato (./setup_envs.sh {k})")
cuda = ""
if "forensics" in PY:
    r = subprocess.run(
        [
            PY["forensics"],
            "-c",
            "import torch;print(torch.cuda.is_available(), torch.cuda.device_count(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')",
        ],
        capture_output=True,
        text=True,
    )
    cuda = r.stdout.strip()
line(
    cuda.startswith("True"),
    f"GPU CUDA visibile da PyTorch: {cuda or 'nessuna (i notebook di generazione e i detector la richiedono)'}",
)

print("== Kernel Jupyter")
kd = [Path.home() / ".local/share/jupyter/kernels", Path(sys.prefix) / "share/jupyter/kernels"]
have = {p.name for d in kd if d.exists() for p in d.iterdir()}
for k in ("gen", "forensics", "audio", "face"):
    line(f"dfl-{k}" in have, f"kernel dfl-{k}")

print("== Componenti del progetto")
line((ROOT / "assets" / "dataset" / "manifest.csv").exists(), "dataset interno (assets/dataset)")
line((ROOT / "assets" / "matched" / "wan").exists(), "coppie reale/sintetico (assets/matched)")
line(
    (ROOT / "assets" / "detector_results" / "DeepfakeBench" / "results").exists(),
    "risultati dei detector pubblici (assets/detector_results)",
)
w = [
    DFB_DIR / "weights" / f
    for f in ("recce_best.pth", "ucf_best.pth", "ProDet_best.pth", "effort_clip_L14_trainOn_FaceForensic.pth")
]
line(
    all(p.exists() for p in w)
    and (DFB_DIR / "preprocessing/dlib_tools/shape_predictor_81_face_landmarks.dat").exists(),
    "DeepfakeBench: codice, pesi dei 4 detector e predittore dlib",
)
for n in ("facefusion", "LivePortrait", "stylegan2-pytorch"):
    line(
        (ROOT / "assets" / "third_party" / n).exists(),
        f"repository esterno {n} (./tools/install_third_party.sh)",
    )
print("== Modelli (cache models_cache)")
hub = ROOT / "models_cache" / "hub"
for label, name in (
    ("CLIP ViT-L/14", "models--timm--vit_large_patch14_clip_224.openai"),
    ("wav2vec2-base", "models--facebook--wav2vec2-base"),
    ("detector audio esterno", "models--MelodyMachine--Deepfake-audio-detection-V2"),
):
    line((hub / name).exists(), f"{label}  (python tools/download_models.py --profilo analisi)")
line((ROOT / "models_cache" / "openvoice_v2" / "converter" / "checkpoint.pth").exists(), "OpenVoice V2")
gen = [
    n
    for n in (
        "models--stabilityai--stable-diffusion-xl-base-1.0",
        "models--Wan-AI--Wan2.2-TI2V-5B-Diffusers",
        "models--Lightricks--LTX-2",
    )
    if (hub / n).exists()
]
print(
    f"  info  modelli di generazione presenti: {len(gen)}/3 (servono solo per rieseguire il Giorno 1: python tools/download_models.py --profilo generazione)"
)
print("== Dati SynthForensics (opzionali)")
print(
    f"  info  {'presenti in ' + str(SYNTH_DATA) if SYNTH_DATA.exists() else 'non presenti: servono solo per rieseguire le celle che leggono i video originali; le feature e gli elenchi salvati bastano per il resto'}"
)

if "--smoke" in sys.argv and "dfbench" in PY:
    print("== Prova reale: DeepfakeBench su 2 video")
    import tempfile

    tmp = Path(tempfile.mkdtemp())
    for s in ("real", "wan"):
        (tmp / s).mkdir()
        [
            (tmp / s / f.name).symlink_to(f)
            for f in sorted((ROOT / "assets" / "matched" / s).glob("*.mp4"))[:2]
        ]
    r = subprocess.run(
        [
            PY["dfbench"],
            str(ROOT / "tools" / "dfbench_run.py"),
            "--out",
            str(tmp / "out"),
            "--n-frames",
            "3",
            "--sets",
            f"real={tmp / 'real'},wan={tmp / 'wan'}",
            "--dets",
            "recce",
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "MPLBACKEND": "Agg"},
    )
    line(
        r.returncode == 0 and (tmp / "out" / "recce.csv").exists(),
        "esecuzione di Recce"
        + ("" if (tmp / "out" / "recce.csv").exists() else "\n" + (r.stdout + r.stderr)[-600:]),
    )
    shutil.rmtree(tmp, ignore_errors=True)
print(
    "\n"
    + (
        "TUTTO A POSTO."
        if ok_all
        else "Ci sono componenti mancanti (righe MANCA): vedi i suggerimenti tra parentesi."
    )
)
sys.exit(0 if ok_all else 1)
