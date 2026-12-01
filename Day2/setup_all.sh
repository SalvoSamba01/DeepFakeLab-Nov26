#!/usr/bin/env bash
# Prepara TUTTO il necessario per eseguire i notebook del Deepfake Lab. Da lanciare una volta all'inizio.
#
# Uso:  ./setup_all.sh [--profilo lettura|analisi|completo] [--synth-data PERCORSO] [--smoke] [--yes]
#
#   Profili
#     lettura   solo gli ambienti conda e i kernel Jupyter: si aprono i notebook, si leggono gli output e si usano gli esercizi
#               interattivi (usano gli output gia' salvati). Poche ore di installazione, ~35 GB di disco.
#     analisi   (predefinito) + modelli piccoli e strumenti esterni: si possono rieseguire le celle di analisi dei Giorni 2 e 3
#               (detector, VBench, OpenVoice, attacchi, watermark). ~+10 GB.
#     completo  + tutti i modelli di generazione del Giorno 1 (Stable Diffusion, Wan 2.2, LTX-2, MiniMax H3, XTTS...):
#               CENTINAIA di GB e una GPU con molta memoria. Chiede conferma.
#
#   --synth-data P  collega i dati SynthForensics (facoltativi: servono solo per rieseguire le celle che leggono i video originali)
#   --smoke         alla fine esegue una prova reale di DeepfakeBench su 2 video
#   --yes           non chiede conferme
#   Variabili:  TORCH_CUDA=cu126|cu128|cu130 forza la versione CUDA di PyTorch (driver NVIDIA vecchio)
#               HF_TOKEN se un modello richiede l'accesso autenticato a Hugging Face
set -uo pipefail
cd "$(dirname "$0")"; ROOT="$PWD"

PROFILO="analisi"; SYNTH=""; SMOKE=0; YES=0
while [ $# -gt 0 ]; do
  case "$1" in
    --profilo) PROFILO="$2"; shift 2 ;;
    --synth-data) SYNTH="$2"; shift 2 ;;
    --smoke) SMOKE=1; shift ;;
    --yes|-y) YES=1; shift ;;
    -h|--help) sed -n 2,21p "$0"; exit 0 ;;
    *) echo "Opzione sconosciuta: $1 (usa --help)"; exit 1 ;;
  esac
done
case "$PROFILO" in lettura|analisi|completo) ;; *) echo "Profilo non valido: $PROFILO"; exit 1 ;; esac
step() { echo; echo "================ $* ================"; }
LOG="$ROOT/logs/setup_$(date +%Y%m%d_%H%M%S).log"; mkdir -p "$ROOT/logs"; echo "Registro completo in $LOG"

step "1/6 Controlli preliminari"
command -v curl >/dev/null || { echo "Manca 'curl'."; exit 1; }
FREE_GB=$(df -Pk "$ROOT" | awk 'NR==2 {printf "%d", $4/1024/1024}')
NEED=35; [ "$PROFILO" = "analisi" ] && NEED=50; [ "$PROFILO" = "completo" ] && NEED=800
echo "Spazio libero: ${FREE_GB} GB (servono circa ${NEED} GB per il profilo '$PROFILO')"
if [ "$FREE_GB" -lt "$NEED" ]; then echo "!! Spazio insufficiente."; [ "$YES" = "1" ] || { read -r -p "Continuare comunque? [s/N] " a; [ "$a" = "s" ] || exit 1; }; fi
if [ "$PROFILO" = "completo" ] && [ "$YES" != "1" ]; then read -r -p "Il profilo 'completo' scarica centinaia di GB. Continuare? [s/N] " a; [ "$a" = "s" ] || exit 1; fi
command -v nvidia-smi >/dev/null && echo "GPU: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -1)" || echo "ATTENZIONE: nessuna GPU NVIDIA rilevata (i notebook di generazione e i detector la richiedono)."

step "2/6 Ambienti conda e kernel Jupyter (7 ambienti)"
./setup_envs.sh all --no-check 2>&1 | tee -a "$LOG" || { echo "!! setup_envs.sh e' fallito: vedi il registro."; exit 1; }
# Un ambiente qualsiasi per gli script Python successivi
MGR=""; for m in mamba micromamba conda; do command -v $m >/dev/null 2>&1 && { MGR=$m; break; }; done
runenv() { local e="$1"; shift; $MGR run -n "$e" "$@"; }

step "3/6 Componenti del progetto (repository esterni, dati opzionali)"
if [ -d assets/third_party/facefusion ] && [ -d assets/third_party/LivePortrait ] && [ -d assets/third_party/stylegan2-pytorch ]; then echo "Repository esterni gia' presenti."
else runenv dfl-face bash tools/install_third_party.sh 2>&1 | tee -a "$LOG"; fi
[ -f assets/third_party/DeepfakeBench/weights/recce_best.pth ] && echo "DeepfakeBench (codice e pesi) presente in assets/third_party." || echo "!! Manca assets/third_party/DeepfakeBench: fa parte del pacchetto del progetto (vedi README)."
if [ -n "$SYNTH" ]; then
  [ -d "$SYNTH/Data" ] || { echo "!! $SYNTH/Data non esiste"; exit 1; }
  mkdir -p external; ln -sfn "$(cd "$SYNTH" && pwd)" external/SynthForensics; echo "Dati SynthForensics collegati: external/SynthForensics -> $SYNTH"
fi

if [ "$PROFILO" != "lettura" ]; then
  step "4/6 Modelli piccoli per le celle di analisi (CLIP, wav2vec2, ECAPA, OpenVoice, detector audio, Stable Signature...)"
  runenv dfl-forensics python tools/download_models.py --profilo analisi 2>&1 | tee -a "$LOG"
  echo "-- kNN-VC (torch.hub) e checkpoint di VBench"
  runenv dfl-audio python -c "import torch; torch.hub.load('bshall/knn-vc','knn_vc',prematched=True,trust_repo=True,pretrained=True,device='cpu'); print('kNN-VC ok')" 2>&1 | tail -2 | tee -a "$LOG"
  SM=$(mktemp -d); for f in $(ls assets/matched/wan | head -2); do ln -s "$ROOT/assets/matched/wan/$f" "$SM/$f"; done
  runenv dfl-vbench python tools/vbench_run.py "$SM" "$SM/out.json" 2>&1 | tail -1 | tee -a "$LOG"; rm -rf "$SM"
else step "4/6 Modelli: saltati (profilo 'lettura')"; fi

if [ "$PROFILO" = "completo" ]; then
  step "5/6 Modelli di generazione (Giorno 1): possono richiedere ore"
  runenv dfl-forensics python tools/download_models.py --profilo generazione 2>&1 | tee -a "$LOG"
else step "5/6 Modelli di generazione: saltati (servono solo per rieseguire la generazione del Giorno 1)"; fi

step "6/6 Verifica finale"
ARGS=""; [ "$SMOKE" = "1" ] && ARGS="--smoke"
python3 tools/verify_setup.py $ARGS 2>&1 | tee -a "$LOG"
echo
echo "Per lavorare: apri la cartella 'notebooks' in JupyterLab o in VS Code e scegli il kernel indicato in cima a ogni notebook"
echo "(dfl-gen, dfl-forensics, dfl-audio, dfl-face). Il glossario e' in 00_Setup_e_dataset."
