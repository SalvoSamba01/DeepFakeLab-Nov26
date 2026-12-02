"""Esegue VBench (modalita' custom_input, senza prompt) su una cartella di video. Ambiente conda: dfl-vbench.
  python vbench_run.py VIDEO_DIR OUT_JSON [dim1,dim2,...]
Scrive OUT_JSON = {video: {dimensione: punteggio}}."""

import sys, json, os, tempfile
import torch

_l = torch.load
torch.load = lambda *a, **k: _l(*a, **{**k, "weights_only": False})  # checkpoint di VBench: fonte fidata
from vbench import VBench
import vbench

DIMS = [
    "subject_consistency",
    "background_consistency",
    "temporal_flickering",
    "motion_smoothness",
    "dynamic_degree",
    "aesthetic_quality",
    "imaging_quality",
]
vd, out = sys.argv[1], sys.argv[2]
dims = sys.argv[3].split(",") if len(sys.argv) > 3 else DIMS
tmp = tempfile.mkdtemp()
info = os.path.join(os.path.dirname(vbench.__file__), "VBench_full_info.json")
v = VBench(torch.device("cuda"), info, tmp)
v.evaluate(videos_path=vd, name="run", dimension_list=dims, mode="custom_input")
res = json.load(open(os.path.join(tmp, "run_eval_results.json")))
tab = {}
for d, (avg, per) in res.items():
    for r in per:
        tab.setdefault(os.path.basename(r["video_path"]), {})[d] = float(r["video_results"])
json.dump(tab, open(out, "w"), indent=1)
print("ok", len(tab), "video")
