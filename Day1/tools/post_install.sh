#!/usr/bin/env bash
# Eseguito DENTRO l'ambiente appena creato.
set -u
# 1) onnxruntime: 'insightface' installa la versione CPU accanto a quella GPU e le due si
#    sovrascrivono a vicenda (la GPU non viene piu' usata). Si tiene solo onnxruntime-gpu.
if pip list 2>/dev/null | grep -qi "^onnxruntime-gpu"; then
  pip uninstall -y onnxruntime onnxruntime-gpu >/dev/null 2>&1
  pip install onnxruntime-gpu >/dev/null 2>&1 && echo ">> onnxruntime-gpu ripristinato"
fi
# 2) PyTorch con una specifica versione CUDA (opzionale)
if [ -n "${TORCH_CUDA:-}" ]; then
  echo ">> PyTorch per $TORCH_CUDA"
  pkgs="torch"; pip list 2>/dev/null | grep -qi "^torchvision" && pkgs="$pkgs torchvision"; pip list 2>/dev/null | grep -qi "^torchaudio" && pkgs="$pkgs torchaudio"
  pip install --force-reinstall --no-deps $pkgs --index-url "https://download.pytorch.org/whl/$TORCH_CUDA"
  # --no-deps lascia le librerie NVIDIA della versione CUDA precedente: senza questo passo torch non si importa
  # (es. "libcufile.so.0: cannot open shared object file"). Si installano le dipendenze della nuova build.
  pip install $pkgs --index-url "https://download.pytorch.org/whl/$TORCH_CUDA" --extra-index-url https://pypi.org/simple
  python -c "import torch; print('>> torch', torch.__version__, '| CUDA', torch.version.cuda)" || echo "!! torch non si importa dopo il cambio di versione CUDA"
fi
exit 0
