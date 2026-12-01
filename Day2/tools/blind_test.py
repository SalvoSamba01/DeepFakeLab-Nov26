"""Test alla cieca "a occhio e orecchio": un insieme misto di immagini, video e audio senza etichette.

prepare(out, seed)  sceglie i contenuti, li copia con nomi anonimi e salva la chiave in un file a parte
show(out)           mostra i contenuti numerati, senza etichetta
reveal(out)         legge la chiave e mostra la tabella delle risposte
"""

import base64
import csv
import json
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "assets" / "dataset"
DAY1_DIR = DATASET_DIR / "giorno1"  # nome della cartella sul disco, invariato
ITEMS_DIRNAME = "cieco"
KEY_FILENAME = "chiave_cieco.json"


def _read_rows(path: Path) -> list[dict]:
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def _candidate_groups() -> list[list[tuple]]:
    """Sei gruppi (reale/sintetico per immagine, video e audio); ogni voce è (tipo, file, risposta, origine)."""
    main = _read_rows(DATASET_DIR / "manifest.csv")
    day1 = _read_rows(DATASET_DIR / "manifest_giorno1.csv")
    real_images = [
        (
            "immagine",
            DATASET_DIR / "frames" / row["frames"].split(";")[0],
            "reale",
            "fotogramma di un video reale",
        )
        for row in main
        if row["label"] == "real" and row["frames"]
    ]
    fake_images = [
        (
            "immagine",
            DATASET_DIR / "frames" / row["frames"],
            "sintetico",
            f"generata con {row['generator'].replace('corso-', '')}",
        )
        for row in main
        if row["generator"].startswith("corso-")
    ]
    real_videos = [
        ("video", DATASET_DIR / "video" / row["video"], "reale", "video reale")
        for row in main
        if row["label"] == "real" and row["video"]
    ]
    fake_videos = [
        ("video", DAY1_DIR / "video" / row["file"], "sintetico", f"{row['gruppo']} ({row['strumento']})")
        for row in day1
        if row["tipo"] == "video"
    ]
    real_audio = [
        ("audio", DAY1_DIR / "audio" / row["file"], "reale", "voce reale")
        for row in day1
        if row["tipo"] == "audio" and row["label"] == "real"
    ]
    fake_audio = [
        ("audio", DAY1_DIR / "audio" / row["file"], "sintetico", row["gruppo"])
        for row in day1
        if row["tipo"] == "audio" and row["label"] == "fake"
    ]
    return [real_images, fake_images, real_videos, fake_videos, real_audio, fake_audio]


def prepare(out: Path, seed: int = 7, per_group: int = 2) -> None:
    """Sceglie per_group contenuti per gruppo, li mescola e li copia con nomi anonimi."""
    rng = random.Random(seed)
    selected = []
    for group in _candidate_groups():
        group = [item for item in group if item[1].exists()]
        selected += rng.sample(group, min(per_group, len(group)))
    rng.shuffle(selected)

    items_dir = Path(out) / ITEMS_DIRNAME
    if items_dir.exists():
        shutil.rmtree(items_dir)
    items_dir.mkdir(parents=True)

    key = []
    for number, (kind, source, answer, origin) in enumerate(selected, 1):
        filename = f"{number:02d}{source.suffix}"
        shutil.copy(source, items_dir / filename)
        key.append(dict(numero=number, tipo=kind, file=filename, risposta=answer, origine=origin))
    (Path(out) / KEY_FILENAME).write_text(json.dumps(key, indent=1, ensure_ascii=False))
    print(f"{len(key)} contenuti pronti in {items_dir.name}/ (la chiave è in un file separato)")


def show(out: Path, width: int = 360) -> None:
    """Mostra i contenuti numerati, senza etichetta."""
    from IPython.display import HTML, Audio, display

    key = json.loads((Path(out) / KEY_FILENAME).read_text())
    items_dir = Path(out) / ITEMS_DIRNAME
    for entry in key:
        path = items_dir / entry["file"]
        display(HTML(f"<h4>Contenuto {entry['numero']} ({entry['tipo']})</h4>"))
        if entry["tipo"] == "immagine":
            data = base64.b64encode(path.read_bytes()).decode()
            display(HTML(f'<img src="data:image/png;base64,{data}" width="{width}">'))
        elif entry["tipo"] == "video":
            data = base64.b64encode(path.read_bytes()).decode()
            display(
                HTML(
                    f'<video width="{width}" controls loop><source src="data:video/mp4;base64,{data}" type="video/mp4"></video>'
                )
            )
        else:
            display(Audio(str(path)))


def reveal(out: Path):
    """Tabella con la risposta corretta e l'origine di ogni contenuto."""
    import pandas as pd

    key = json.loads((Path(out) / KEY_FILENAME).read_text())
    return pd.DataFrame(key)[["numero", "tipo", "risposta", "origine"]].set_index("numero")
