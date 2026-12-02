"""Utility comuni ai notebook del Deepfake Lab."""

import os, sys, json, time, random, hashlib, platform, base64, warnings
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dfl_config import env_python, DFB_DIR, DETECTOR_RESULTS, SYNTH_DATA

ASSETS = ROOT / "assets"
OUTPUTS = ROOT / "outputs"


def out_dir(nb_id):
    p = OUTPUTS / nb_id
    p.mkdir(parents=True, exist_ok=True)
    return p


def seed_everything(seed=42):
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def file_hash(path, n=12):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def provenance(nb_id, seed=None, files=()):
    """Stampa versioni, GPU e hash dei file di modello: serve per la ripetibilita'."""
    print(f"Notebook {nb_id} | {time.strftime('%Y-%m-%d %H:%M')} | seed={seed}")
    print(f"Python {platform.python_version()} | {platform.platform()}")
    for m in ("torch", "diffusers", "transformers", "numpy", "cv2", "librosa", "art", "lpips"):
        try:
            mod = __import__(m)
            print(f"  {m:14s} {getattr(mod, '__version__', '?')}")
        except Exception:
            pass
    try:
        import torch

        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            print(f"GPU: {p.name} ({p.total_memory / 2**30:.0f} GB)")
        else:
            print("GPU: non disponibile (CPU)")
    except Exception:
        pass
    for f in files:
        print(f"  hash {Path(f).name}: {file_hash(f)}")


def show_grid(images, titles=None, cols=4, size=3.2, save=None):
    import matplotlib.pyplot as plt

    rows = (len(images) + cols - 1) // cols
    fig, axs = plt.subplots(rows, cols, figsize=(cols * size, rows * size))
    axs = axs.ravel() if hasattr(axs, "ravel") else [axs]
    for ax in axs:
        ax.axis("off")
    for i, im in enumerate(images):
        axs[i].imshow(im)
        if titles:
            axs[i].set_title(str(titles[i]), fontsize=9)
    plt.tight_layout()
    if save:
        plt.savefig(save, dpi=110, bbox_inches="tight")
    plt.show()


def show_video(path, width=480):
    """Incorpora un mp4 nel notebook (data URI): il file resta visibile anche senza aprire la cartella."""
    from IPython.display import HTML, display

    b = base64.b64encode(Path(path).read_bytes()).decode()
    display(
        HTML(
            f'<video width="{width}" controls loop><source src="data:video/mp4;base64,{b}" type="video/mp4"></video>'
        )
    )


def play_audio(path_or_array, sr=None):
    from IPython.display import Audio

    return (
        Audio(str(path_or_array)) if isinstance(path_or_array, (str, Path)) else Audio(path_or_array, rate=sr)
    )


def ffmpeg_exe():
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def free_gpu():
    import gc

    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:
        pass


def gpu_mem():
    import torch

    return f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB picco"
