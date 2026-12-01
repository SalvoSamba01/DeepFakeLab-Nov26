"""Scarica i pesi dei modelli usati nei notebook (cache: ./models_cache).
Uso: python tools/download_models.py [gruppo ...]   oppure   python tools/download_models.py --profilo analisi|generazione"""

import os, sys
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[1] / "models_cache"))
from huggingface_hub import snapshot_download

G = {
    "sd15": [
        (
            "stable-diffusion-v1-5/stable-diffusion-v1-5",
            [
                "*.json",
                "*.txt",
                "unet/*.safetensors",
                "vae/*.safetensors",
                "text_encoder/*.safetensors",
                "tokenizer/*",
            ],
        )
    ],
    "sdxl": [
        (
            "stabilityai/stable-diffusion-xl-base-1.0",
            ["*.json", "*.txt", "*/*.fp16.safetensors", "tokenizer*/*"],
        )
    ],
    "zimage": [("Tongyi-MAI/Z-Image-Turbo", None)],
    "flux2k": [("black-forest-labs/FLUX.2-klein-4B", None)],
    "wan5b": [("Wan-AI/Wan2.2-TI2V-5B-Diffusers", None)],
    "wan14t": [("Wan-AI/Wan2.2-T2V-A14B-Diffusers", None)],
    "wan14i": [("Wan-AI/Wan2.2-I2V-A14B-Diffusers", None)],
    "xtts": [("coqui/XTTS-v2", None)],
    "f5tts": [("SWivid/F5-TTS", None)],
    "mms": [("facebook/mms-tts-eng", None)],
    "musicgen": [
        ("facebook/musicgen-small", None),
        ("facebook/musicgen-medium", ["*.json", "*.safetensors", "*.txt"]),
    ],
    "audiodet": [("MelodyMachine/Deepfake-audio-detection-V2", None)],
    "sdinpaint": [
        (
            "stable-diffusion-v1-5/stable-diffusion-inpainting",
            [
                "*.json",
                "*.txt",
                "unet/*.safetensors",
                "vae/*.safetensors",
                "text_encoder/*.safetensors",
                "tokenizer/*",
            ],
        )
    ],
    "cnet": [
        ("lllyasviel/control_v11p_sd15_canny", ["*.json", "*.safetensors"]),
        ("lllyasviel/control_v11f1p_sd15_depth", ["*.json", "*.safetensors"]),
    ],
    "ip2p": [
        (
            "timbrooks/instruct-pix2pix",
            [
                "*.json",
                "*.txt",
                "unet/*.safetensors",
                "vae/*.safetensors",
                "text_encoder/*.safetensors",
                "tokenizer/*",
            ],
        )
    ],
    "h3": [
        (
            "MiniMaxAI/MiniMax-H3",
            [
                "*.json",
                "*.txt",
                "README.md",
                "processor/*",
                "tokenizer/*",
                "scheduler/*",
                "audio_scheduler/*",
                "text_encoder/*",
                "transformer/*",
                "transformer_ref/*",
                "vae/*",
                "audio_vae/*",
            ],
        )
    ],
    "sigvae": [
        (f"imatag/stable-signature-bzh-sdxl-vae-{k}", None) for k in ("weak", "medium", "strong", "extreme")
    ]
    + [("imatag/stable-signature-bzh-detector-resnet18", None)],
    "lora": [
        ("nerijs/pixel-art-xl", None),
        ("ostris/embroidery_style_lora_sdxl", ["*.safetensors", "*.md"]),
        ("TheLastBen/Papercut_SDXL", ["*.safetensors", "*.md"]),
        ("artificialguybr/StickersRedmond", ["*.safetensors", "*.md"]),
        ("goofyai/3d_render_style_xl", ["*.safetensors", "*.md"]),
    ],
    "speech": [("facebook/wav2vec2-base-960h", None), ("superb/wav2vec2-base-superb-er", None)],
    "ltx": [
        (
            "Lightricks/LTX-2",
            [
                "model_index.json",
                "*/config.json",
                "*/*.json",
                "transformer/*",
                "text_encoder/diffusion_pytorch_model*",
                "vae/*",
                "audio_vae/*",
                "vocoder/*",
                "connectors/*",
                "tokenizer/*",
                "scheduler/*",
            ],
        )
    ],
}
# Gruppi aggiuntivi. Formato: (repo, pattern[, cartella locale]); "dataset:" davanti al repo = dataset Hugging Face.
G.update(
    {
        "clip": [
            ("timm/vit_large_patch14_clip_224.openai", None),
            ("timm/resnet18.a1_in1k", None),
            ("openai/clip-vit-large-patch14", ["*.json", "*.safetensors", "*.txt"]),
        ],  # probe CLIP e ResNet dei detector
        "wav2vec": [
            ("facebook/wav2vec2-base", None),
            ("facebook/wav2vec2-base-960h", None),
        ],  # probe audio e riconoscimento vocale (WER)
        "ecapa": [
            ("speechbrain/spkrec-ecapa-voxceleb", None, "models_cache/ecapa")
        ],  # similarita' del parlante
        "openvoice": [("myshell-ai/OpenVoiceV2", None, "models_cache/openvoice_v2")],
        "ravdess": [("dataset:xbgoose/ravdess", None)],
    }
)
# Profili: quello che serve per rieseguire le celle di analisi (Giorno 2 e 3) e quello che serve per la generazione (Giorno 1)
PROFILI = {
    "analisi": ["clip", "wav2vec", "ecapa", "openvoice", "audiodet", "speech", "sigvae"],
    "generazione": [
        g for g in G if g not in ("clip", "wav2vec", "ecapa", "openvoice", "audiodet", "speech", "sigvae")
    ],
}
ROOT = Path(__file__).resolve().parents[1]
args = sys.argv[1:]
if args and args[0] == "--profilo":
    args = PROFILI[args[1]]
for g in args or G:
    for ent in G[g]:
        repo, pat = ent[0], ent[1]
        loc = ROOT / ent[2] if len(ent) > 2 else None
        rtype = "dataset" if repo.startswith("dataset:") else "model"
        repo = repo.replace("dataset:", "")
        print("->", g, repo, flush=True)
        try:
            snapshot_download(
                repo, allow_patterns=pat, repo_type=rtype, **({"local_dir": str(loc)} if loc else {})
            )
        except Exception as e:
            print("!! FAIL", repo, type(e).__name__, str(e)[:200], flush=True)
print("DONE", flush=True)
