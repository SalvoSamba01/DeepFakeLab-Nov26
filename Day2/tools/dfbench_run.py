"""Esegue i detector frame-level di DeepfakeBench (recce, ucf, effort, prodet) su cartelle di video.
Da lanciare con l'ambiente conda DeepfakeBench:
  python dfbench_run.py --out DIR --n-frames 8 --sets real=path,wan=path --dets recce,ucf
Scrive DIR/<detector>.csv con colonne: video, set, label, score (media sui frame)."""

import os, sys, json, csv, argparse, shutil, subprocess
from pathlib import Path
import numpy as np, cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dfl_config import DFB_DIR as DB

os.chdir(DB)
sys.path.insert(0, str(DB))
import predict_image as P

NAME = "dfl_tmp"
JS = DB / "preprocessing/dataset_json" / f"{NAME}.json"


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", required=True)
    a.add_argument("--n-frames", type=int, default=8)
    a.add_argument("--sets", required=True)
    a.add_argument("--dets", default="recce,ucf,effort,prodet")
    a.add_argument("--work", default=None)
    a = a.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    work = Path(a.work) if a.work else out / "frames"
    work.mkdir(parents=True, exist_ok=True)
    sets = dict(s.split("=", 1) for s in a.sets.split(","))
    det, pred = __import__("dlib").get_frontal_face_detector(), None
    items = []  # (video, set, label, [frame paths])
    for sname, sdir in sets.items():
        label = 0 if sname == "real" else 1
        for v in sorted(Path(sdir).glob("*.mp4")):
            fd = work / f"{sname}__{v.stem}"
            fd.mkdir(parents=True, exist_ok=True)
            paths = sorted(str(p) for p in fd.glob("*.png"))
            if not paths:
                cap = cv2.VideoCapture(str(v))
                n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                for k, i in enumerate(np.linspace(0, n - 1, a.n_frames + 2)[1:-1].astype(int)):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
                    ok, fr = cap.read()
                    if not ok:
                        continue
                    face = P.extract_aligned_face(fr)
                    if face is None:
                        continue
                    p = fd / f"{k:03d}.png"
                    cv2.imwrite(str(p), face)
                    paths.append(str(p))
            if paths:
                items.append((v.stem, sname, label, paths))
    data = {NAME: {}}
    for lab, tag in ((0, "real"), (1, "fake")):
        vids = {
            f"{s}__{n}": {"label": f"SynthForensics_{tag}", "frames": fr} for n, s, l, fr in items if l == lab
        }
        data[NAME][f"SynthForensics_{tag}"] = {"train": {}, "val": vids, "test": vids}
    JS.parent.mkdir(exist_ok=True)
    json.dump(data, open(JS, "w"))
    try:
        for d in a.dets.split(","):
            _, yaml, w = next(x for x in P.DETECTORS if x[0] == d)
            od = out / f"_run_{d}"
            r = subprocess.run(
                [
                    sys.executable,
                    "training/test.py",
                    "--detector_path",
                    f"training/config/detector/{yaml}",
                    "--test_dataset",
                    NAME,
                    "--weights_path",
                    w,
                    "--output_dir",
                    str(od),
                ],
                capture_output=True,
                text=True,
            )
            if r.returncode:
                print(d, "ERRORE", r.stderr[-500:])
                continue
            rows, on = [], False
            for row in csv.reader(open(od / f"{NAME}.csv")):
                if row and row[0] == "video":
                    on = True
                    continue
                if on and len(row) >= 3:
                    nm = row[0].replace(".mp4", "")
                    s, _, v = nm.partition("__")
                    rows.append((v, s, row[2], row[1]))
            with open(out / f"{d}.csv", "w", newline="") as f:
                wr = csv.writer(f)
                wr.writerow(["video", "set", "label", "score"])
                wr.writerows(rows)
            shutil.rmtree(od, ignore_errors=True)
            print(d, "ok", len(rows))
    finally:
        JS.unlink(missing_ok=True)


main()
