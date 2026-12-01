"""Lettura dei risultati gia' calcolati di detector pubblici (SynthForensics/Detectors): un CSV per esperimento con riepilogo metriche + punteggi per video."""

import re, io, glob, os
import numpy as np, pandas as pd
from dfl_config import DETECTOR_RESULTS

DET = str(DETECTOR_RESULTS)


def read_csv(path):
    txt = open(path).read()
    head, _, body = txt.partition("\nvideo,score")
    m = {}
    for l in head.splitlines()[1:]:
        if "," in l:
            k, v = l.split(",", 1)
            try:
                m[k] = float(v)
            except ValueError:
                pass
    df = (
        pd.read_csv(io.StringIO("video,score" + body))
        if body.strip()
        else pd.DataFrame(columns=["video", "score", "true_label", "pred_label", "error"])
    )
    return m, df


def scan():
    """Ritorna DataFrame di riepilogo: detector, insieme (split/competitor), compressione, generatore, i2v, metriche. Percorsi scritti in colonna 'path'."""
    rows = []
    sub = {"DeepfakeBench": None, "CFM": "cfm", "GenConViT": "genconvit", "DFD-FCG": "dfd-fcg"}
    for f in (
        glob.glob(f"{DET}/*/results/*/*.csv")
        + glob.glob(f"{DET}/DeepfakeBench/results/*/*/*.csv")
        + glob.glob(f"{DET}/*/results/competitors/*.csv")
    ):
        p = f.replace(DET + "/", "").split("/")
        tool = p[0]
        b = os.path.basename(f)[:-4]
        if tool == "DeepfakeBench" and len(p) == 5:
            det, group = p[3], p[2]
        elif len(p) == 4:
            det, group = sub.get(tool, tool.lower()), p[2]
        else:
            continue
        if group == "competitors":
            pre, _, ds = b.partition("_")
            det = {"dfdfcg": "dfd-fcg", "dfd": "dfd-fcg"}.get(pre, pre)
            rows.append(
                dict(detector=det, gruppo="competitors", dataset=ds, comp=None, gen=None, i2v=False, path=f)
            )
        else:
            m = re.match(r"sf(?:ff|cdf|dfd)_(raw|canonical|crf23|crf40)_(.+)", b)
            if not m:
                continue
            rows.append(
                dict(
                    detector=det,
                    gruppo=group.replace("-i2v", ""),
                    dataset=None,
                    comp=m.group(1),
                    gen=m.group(2),
                    i2v=group.endswith("i2v"),
                    path=f,
                )
            )
    df = pd.DataFrame(rows).drop_duplicates(["detector", "gruppo", "dataset", "comp", "gen", "i2v"])
    ms = [read_csv(r)[0] for r in df.path]
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(ms)], axis=1)
