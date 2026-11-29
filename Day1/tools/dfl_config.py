"""Percorsi e ambienti del laboratorio: nessun percorso assoluto nei notebook.
Variabili d'ambiente opzionali:
  DFL_ENVS_DIR         cartella che contiene gli ambienti conda (default: ricavata da conda)
  DFL_DFBENCH_DIR      copia di DeepfakeBench (default: assets/third_party/DeepfakeBench)
  DFL_SYNTH_DATA       dati SynthForensics (default: external/SynthForensics/Data), SERVONO SOLO per rieseguire le celle che leggono i video originali
"""

import os, sys, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DFB_DIR = Path(os.environ.get("DFL_DFBENCH_DIR", ROOT / "assets" / "third_party" / "DeepfakeBench"))
DETECTOR_RESULTS = (
    ROOT / "assets" / "detector_results"
)  # risultati gia' calcolati dei detector pubblici (piccoli CSV, inclusi nel progetto)
SYNTH_DATA = Path(os.environ.get("DFL_SYNTH_DATA", ROOT / "external" / "SynthForensics" / "Data"))


def _env_roots():
    roots = []
    if os.environ.get("DFL_ENVS_DIR"):
        roots.append(Path(os.environ["DFL_ENVS_DIR"]))
    p = Path(sys.executable).resolve()
    if p.parent.name == "bin" and p.parent.parent.parent.name == "envs":
        roots.append(p.parent.parent.parent)  # .../envs/<nome>/bin/python
    for var in ("CONDA_PREFIX", "MAMBA_ROOT_PREFIX", "CONDA_ROOT"):
        if os.environ.get(var):
            v = Path(os.environ[var])
            roots += [v / "envs", v.parent if v.parent.name == "envs" else v / "envs"]
    for cmd in (["conda", "info", "--base"], ["micromamba", "info", "--base"]):
        try:
            roots.append(
                Path(subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()) / "envs"
            )
        except Exception:
            pass
    roots += [
        Path.home() / d / "envs"
        for d in ("miniconda3", "miniforge3", "mambaforge", "anaconda3", "micromamba")
    ]
    return [r for r in dict.fromkeys(roots) if r.exists()]


def env_python(*names):
    """Percorso dell'interprete Python di un ambiente conda: prova i nomi nell'ordine (es. env_python("dfl-dfbench", "DeepfakeBench"))."""
    for n in names:
        for r in _env_roots():
            p = r / n / "bin" / "python"
            if p.exists():
                return str(p)
    raise FileNotFoundError(
        f"Ambiente conda non trovato ({', '.join(names)}). Lanciare ./setup_all.sh oppure impostare DFL_ENVS_DIR."
    )
