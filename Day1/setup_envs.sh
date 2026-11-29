#!/usr/bin/env bash
# Installa gli ambienti conda del Deepfake Lab.
# Uso:  ./setup_envs.sh [gen|forensics|audio|face|vbench|openvoice|dfbench|all] [--latest] [--no-check]
#   gen forensics audio face = i quattro ambienti dei notebook (kernel Jupyter);  vbench openvoice dfbench = ambienti di strumenti esterni
#   (VBench, OpenVoice, DeepfakeBench) lanciati come processi dai notebook: non sono kernel.
#   --latest   usa environment.yml (versioni non bloccate) invece del lock file
#   --no-check salta il test di verifica finale
# Variabile opzionale:  TORCH_CUDA=cu126|cu128|cu130  forza la versione CUDA di PyTorch (serve solo con driver NVIDIA che non supportano CUDA 13; vedi nvidia-smi)
#   (utile se il driver NVIDIA e' vecchio; senza, si usa il default di pip)
set -euo pipefail
cd "$(dirname "$0")"

TARGET="${1:-all}"; shift || true
USE_LOCK=1; DO_CHECK=1
for a in "$@"; do
  case "$a" in
    --latest)   USE_LOCK=0 ;;
    --no-check) DO_CHECK=0 ;;
    *) echo "Opzione sconosciuta: $a"; exit 1 ;;
  esac
done

# --- 1. Trova un gestore di ambienti (mamba/micromamba/conda) ---
if   command -v mamba      >/dev/null 2>&1; then MGR=mamba
elif command -v micromamba >/dev/null 2>&1; then MGR=micromamba
elif command -v conda      >/dev/null 2>&1; then MGR=conda
else
  cat <<'M'
Nessun gestore conda trovato. Installa Miniforge (Linux/macOS):
  curl -L -O "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
  bash Miniforge3-*.sh -b -p "$HOME/miniforge3" && "$HOME/miniforge3/bin/conda" init bash
poi riapri il terminale e rilancia questo script.
M
  exit 1
fi
echo ">> Gestore: $MGR"

# --- 2. Controlli preliminari ---
if command -v nvidia-smi >/dev/null 2>&1; then
  echo ">> GPU: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1)"
else
  echo ">> ATTENZIONE: nvidia-smi non trovato. Gli ambienti si installano lo stesso, ma i notebook di generazione richiedono una GPU NVIDIA."
fi

ALL="gen forensics audio face vbench openvoice dfbench"
KERNELS="gen forensics audio face"
[ "$TARGET" = "all" ] && TARGET="$ALL"

for name in $TARGET; do
  d="envs/$name"
  [ -d "$d" ] || { echo "Ambiente sconosciuto: $name (disponibili: $ALL)"; exit 1; }
  env_name="dfl-$name"
  if [ "$USE_LOCK" = "1" ] && [ -f "$d/environment.lock.yml" ]; then f="$d/environment.lock.yml"; else f="$d/environment.yml"; fi
  echo; echo "=== $env_name  (da $f) ==="
  if $MGR env list | awk '{print $1}' | grep -qx "$env_name"; then
    echo ">> $env_name esiste gia': lo aggiorno"
    $MGR env update -n "$env_name" -f "$f" --prune
  else
    $MGR env create -n "$env_name" -f "$f"
  fi
  # Correzioni post-installazione (evitano i problemi di configurazione piu' comuni)
  $MGR run -n "$env_name" bash tools/post_install.sh
  [ -f "$d/post_install.sh" ] && $MGR run -n "$env_name" bash "$d/post_install.sh"
  # Registra il kernel Jupyter (compare in Jupyter/VSCode come "dfl-$name"): solo per gli ambienti dei notebook
  case " $KERNELS " in *" $name "*) $MGR run -n "$env_name" python -m ipykernel install --user --name "$env_name" --display-name "dfl-$name" >/dev/null ;; esac
  if [ "$DO_CHECK" = "1" ]; then
    $MGR run -n "$env_name" python tools/check_env.py "$name" || echo "!! Verifica fallita per $env_name (vedi messaggi sopra)"
  fi
done
echo; echo "Fatto. Kernel disponibili: $(jupyter kernelspec list 2>/dev/null | grep -o 'dfl-[a-z]*' | sort -u | tr '\n' ' ')"
