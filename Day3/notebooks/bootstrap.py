"""Avvio comune dei notebook: trova la cartella del progetto e carica le funzioni di servizio.

Uso in un notebook:
    from bootstrap import *
    NB_ID, SEED = "nome_parte", 42
    OUT = init_notebook(NB_ID, SEED)
"""

import pathlib
import sys

ROOT = next(
    path
    for path in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents]
    if (path / "tools" / "dfl_utils.py").exists()
)
TOOLS_DIR = str(ROOT / "tools")
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

from dfl_utils import *  # noqa: E402,F401,F403


def init_notebook(nb_id: str, seed: int = 42) -> pathlib.Path:
    """Fissa il seed, stampa la provenienza (versioni, GPU) e restituisce la cartella dei risultati."""
    seed_everything(seed)
    provenance(nb_id, seed=seed)
    return out_dir(nb_id)
