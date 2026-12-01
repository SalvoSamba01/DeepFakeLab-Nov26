# Deepfake Lab: Day 1, generazione

Notebook del primo giorno del laboratorio: generazione di immagini, volti, video e voci sintetiche con modelli open-weight eseguiti in locale.

I notebook sono già eseguiti e contengono tutti i risultati: testi, tabelle, grafici, immagini, video e audio. Per consultarli non serve installare nulla.

## Notebook

| Notebook | Kernel | Contenuto |
|---|---|---|
| `01_Immagini` | `dfl-gen` | text-to-image (modelli, prompt, seed), editing di immagini reali, artefatti tipici |
| `02_Face_Swap_Reenactment` | `dfl-face` | face swap con FaceFusion, reenactment con LivePortrait |
| `03_Video` | `dfl-forensics` | text-to-video, image-to-video e deriva dell'identità, video con audio nativo, reference-to-video, qualità con VBench |
| `04_Audio` | `dfl-audio` | clonazione vocale, voice conversion ed emozione, OpenVoice, TTS multilingue e musica |

Ogni notebook è diviso in parti indipendenti. Ogni parte inizia con una cella di avvio e si può eseguire da sola.

## Struttura della cartella

| Cartella | Contenuto |
|---|---|
| `notebooks/` | i quattro notebook e `bootstrap.py`, che la cella di avvio di ogni parte carica |
| `outputs/` | immagini, video, audio e tabelle prodotti da ciascuna parte, in una sottocartella per parte |
| `assets/` | dati di partenza: immagini e video reali (`dataset`), coppie di video abbinati (`matched`), voci reali (`voci`, `voci6`) |
| `tools/` | funzioni di servizio usate dai notebook e script di installazione |
| `envs/` | definizioni degli ambienti conda |

I pesi dei modelli e i programmi esterni (FaceFusion, LivePortrait) non sono nel repository: li scarica lo script di installazione.

## Installazione per eseguire i notebook

Requisiti:
- Linux con GPU NVIDIA; le parti di generazione richiedono molta memoria video (sono state eseguite su schede da 80 GB);
- conda, mamba o micromamba (se mancano, `setup_envs.sh` spiega come installare Miniforge);
- `curl`, `git` e una connessione a internet.

Dalla cartella `Day1`:

```bash
./setup_all.sh --profilo lettura    # solo ambienti e kernel Jupyter
./setup_all.sh                      # profilo "analisi": + modelli per le misure (CLIP, ECAPA, VBench, OpenVoice...)
./setup_all.sh --profilo completo   # + modelli di generazione: necessario per rigenerare immagini, video e voci
```

| Profilo | Cosa permette | Disco |
|---|---|---|
| `lettura` | aprire i notebook con il kernel corretto | ~35 GB |
| `analisi` | rieseguire le celle di misura e analisi | ~50 GB |
| `completo` | rieseguire anche la generazione | centinaia di GB |

Lo script crea gli ambienti conda, registra i kernel Jupyter, installa FaceFusion e LivePortrait in `assets/third_party/` e scarica i modelli in `models_cache/`. Si può rilanciare in qualsiasi momento: non ripete ciò che è già installato. Il registro dell'installazione è in `logs/`.

Note:
- a fine installazione lo script segnala che manca DeepfakeBench: serve solo ai notebook dei giorni successivi e per il Day 1 si può ignorare;
- con un driver NVIDIA non recente: `TORCH_CUDA=cu126 ./setup_all.sh` (oppure `cu128`);
- se un modello richiede l'accesso autenticato a Hugging Face, impostare `HF_TOKEN` prima di lanciare lo script.

## Esecuzione

1. Aprire la cartella `notebooks` in JupyterLab o in VS Code.
2. Scegliere il kernel indicato nella tabella dei notebook.
3. Eseguire una parte a partire dalla sua cella di avvio. Nella cella `PARAMETRI` si possono modificare i valori e rieseguire le celle successive.

I risultati vengono scritti in `outputs/<nome_parte>/` e sostituiscono quelli forniti. Alcune parti usano risultati di altre parti già presenti in `outputs/`: per esempio image-to-video, face swap e reenactment animano il ritratto generato in text-to-image, e reference-to-video usa anche la voce clonata in `04_Audio`.
