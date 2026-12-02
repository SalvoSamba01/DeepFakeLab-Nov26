# Deepfake Lab: Day 3, attacchi e contromisure

Notebook del terzo giorno del laboratorio: laundering dei contenuti, attacchi ai detector, watermark e provenienza.

I notebook sono già eseguiti e contengono tutti i risultati: testi, tabelle, grafici, immagini e audio. Per consultarli non serve installare nulla.

## Notebook

| Notebook | Kernel | Contenuto |
|---|---|---|
| `07_Laundering` | `dfl-forensics` | tracce cancellate dalla condivisione (spettro, metadati, C2PA), effetto di compressione, resize e filtri su un detector, testo sovrapposto |
| `08_Adversarial_attack` | `dfl-forensics` | adversarial attack FGSM e PGD, adversarial training, model extraction, data poisoning, backdoor |
| `09_Watermark` | `dfl-forensics` | watermark invisibile, Tree-Ring, AudioSeal, C2PA, watermark su video, Stable Signature |

Ogni notebook è diviso in parti indipendenti. Ogni parte inizia con una cella di avvio e si può eseguire da sola.

## Struttura della cartella

| Cartella | Contenuto |
|---|---|
| `notebooks/` | i tre notebook e `bootstrap.py`, che la cella di avvio di ogni parte carica |
| `outputs/` | risultati di ciascuna parte, in una sottocartella per parte; contiene anche le immagini e le voci generate nel Day 1 che il Day 3 usa (`text_to_image`, `clonazione_vocale`) e le feature CLIP già calcolate del dataset (`features`) |
| `assets/` | dati di partenza: frame reali e sintetici (`dataset`), coppie di video abbinati (`matched`), voci reali (`voci`) |
| `tools/` | funzioni di servizio usate dai notebook e script di installazione |
| `envs/` | definizioni degli ambienti conda |

## Cosa non è incluso

- **Pesi dei modelli e programmi esterni**: li scarica lo script di installazione.
- **Video originali dei dataset di partenza** (Celeb-DF e SynthForensics). Le parti che li leggono si consultano con tutti i risultati, ma non si possono rieseguire:
  - `07`: «Post-processing e laundering dei contenuti sintetici» e «Testo sovrapposto»;
  - `08`: «FGSM e PGD contro un detector», «Difesa: adversarial training» e «Backdoor».

  Le parti «Model extraction» e «Data poisoning» dell'`08` usano le feature CLIP già calcolate (`outputs/features`) e si rieseguono in pochi secondi, anche senza GPU.

## Installazione per eseguire i notebook

Requisiti:
- Linux con GPU NVIDIA;
- conda, mamba o micromamba (se mancano, `setup_envs.sh` spiega come installare Miniforge);
- `curl`, `git` e una connessione a internet.

Dalla cartella `Day3`:

```bash
./setup_all.sh --profilo lettura    # solo ambienti e kernel Jupyter
./setup_all.sh                      # profilo "analisi": + modelli per le analisi (CLIP, detector Stable Signature...)
./setup_all.sh --profilo completo   # + modelli di generazione: necessario per Tree-Ring e Stable Signature
```

| Profilo | Cosa permette | Disco |
|---|---|---|
| `lettura` | aprire i notebook con il kernel corretto | ~35 GB |
| `analisi` | rieseguire le celle di analisi | ~50 GB |
| `completo` | rieseguire anche le parti che generano immagini (Tree-Ring con Stable Diffusion 1.5, Stable Signature con SDXL) | centinaia di GB |

Lo script crea gli ambienti conda, registra i kernel Jupyter e scarica i modelli in `models_cache/`. Si può rilanciare in qualsiasi momento: non ripete ciò che è già installato. Il registro dell'installazione è in `logs/`.

Note:
- per Tree-Ring e Stable Signature non serve tutto il profilo `completo`: dopo il profilo `analisi` è sufficiente scaricare solo Stable Diffusion 1.5 e SDXL con `conda run -n dfl-forensics python tools/download_models.py sd15 sdxl`;
- a fine installazione lo script segnala che manca DeepfakeBench: per il Day 3 si può ignorare;
- con un driver NVIDIA non recente: `TORCH_CUDA=cu126 ./setup_all.sh` (oppure `cu128`);
- se un modello richiede l'accesso autenticato a Hugging Face, impostare `HF_TOKEN` prima di lanciare lo script.

## Esecuzione

1. Aprire la cartella `notebooks` in JupyterLab o in VS Code.
2. Scegliere il kernel indicato nella tabella dei notebook.
3. Eseguire una parte a partire dalla sua cella di avvio. Nella cella `PARAMETRI` si possono modificare i valori e rieseguire le celle successive.

I risultati vengono scritti in `outputs/<nome_parte>/` e sostituiscono quelli forniti.
