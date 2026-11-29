"""Voice conversion con OpenVoice V2 (Tone Color Converter) su tutte le coppie di parlanti di assets/voci6.
Ambiente conda: dfl-openvoice.   python openvoice_run.py OUT_DIR
File prodotti: OUT_DIR/ov_<sorgente>_to_<bersaglio>.wav"""

import sys, json, warnings

warnings.filterwarnings("ignore")
from pathlib import Path
import torch
from openvoice.api import ToneColorConverter

ROOT = Path(__file__).resolve().parents[1]
SPK = ROOT / "assets" / "voci6"
CK = ROOT / "models_cache" / "openvoice_v2" / "converter"
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
tcc = ToneColorConverter(str(CK / "config.json"), device="cuda")
tcc.watermark_model = None
tcc.load_ckpt(str(CK / "checkpoint.pth"))
meta = json.load(open(SPK / "meta.json"))
SP = [k for k in sorted(meta) if len(list(SPK.glob(f"{k}_real*.wav"))) >= 4]
se_src = {k: tcc.extract_se([str(SPK / f"{k}_real0.wav")]) for k in SP}
se_tgt = {k: tcc.extract_se([str(SPK / f"{k}_ref.wav")]) for k in SP}
for i in SP:
    for j in SP:
        if i != j:
            tcc.convert(
                audio_src_path=str(SPK / f"{i}_real0.wav"),
                src_se=se_src[i],
                tgt_se=se_tgt[j],
                output_path=str(out / f"ov_{i}_to_{j}.wav"),
                message="",
            )
print("ok", len(list(out.glob("ov_*.wav"))), "file")
