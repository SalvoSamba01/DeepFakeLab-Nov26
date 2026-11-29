#!/usr/bin/env bash
# Scarica i repository esterni (a commit fissati) e i pesi non gestiti da Hugging Face cache.
# Uso: ./tools/install_third_party.sh      (richiede git e connessione internet; usa l'env dfl-face)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; TP="$ROOT/assets/third_party"; mkdir -p "$TP" "$ROOT/models_cache/mediapipe"
clone() {  # nome url commit
  if [ ! -d "$TP/$1/.git" ]; then git clone -q "$2" "$TP/$1"; fi
  git -C "$TP/$1" fetch -q --depth 1 origin "$3" 2>/dev/null || git -C "$TP/$1" fetch -q origin; git -C "$TP/$1" checkout -q "$3"; echo "  $1 @ $3"
}
echo "== Repository esterni"
clone facefusion       https://github.com/facefusion/facefusion.git        358f169e95e2b02431722cc287db8acda6658df1
clone LivePortrait     https://github.com/KwaiVGI/LivePortrait.git         9b294b3d0536135442ea73cb01e6cb3ca7029dd3
clone stylegan2-pytorch https://github.com/rosinality/stylegan2-pytorch.git bef283a1c24087da704d16c30abc8e36e63efa0e
echo "== MediaPipe FaceLandmarker"
[ -f "$ROOT/models_cache/mediapipe/face_landmarker.task" ] || curl -sL -o "$ROOT/models_cache/mediapipe/face_landmarker.task" \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
echo "== Pesi FaceFusion e LivePortrait (da Hugging Face)"
python "$ROOT/tools/prefetch_third_party.py"
echo "Fatto."
