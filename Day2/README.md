# Deepfake Lab: Day 2, rilevazione

Notebook del secondo giorno del laboratorio: analisi forense di immagini, video e audio, detector a confronto e loro limiti.

I notebook sono già eseguiti e contengono tutti i risultati: testi, tabelle, grafici, immagini, video e audio. Per consultarli non serve installare nulla.

## Notebook

| Notebook | Kernel | Contenuto |
|---|---|---|
| `05_Forense_visiva_e_detector` | `dfl-forensics` | spettro; detector a confronto; detector pubblici su dieci dataset e compressione; localizzazione con Grad-CAM |
| `06_Forense_audio` | `dfl-audio` | detector audio su ASVspoof 2019, voci clonate e convertite nel corso |
| `07_Test_cieco_e_limiti` | `dfl-forensics` | test alla cieca, generalizzazione tra generatori, test delle coppie abbinate, contenuti del Day 1 sotto i detector pubblici |

Ogni notebook è diviso in parti indipendenti. Ogni parte inizia con una cella di avvio e si può eseguire da sola.

## Struttura della cartella

| Cartella | Contenuto |
|---|---|
| `notebooks/` | i tre notebook e `bootstrap.py`, che la cella di avvio di ogni parte carica |
| `outputs/` | risultati di ciascuna parte, in una sottocartella per parte; contiene anche i contenuti generati nel Day 1 che il Day 2 analizza |
| `assets/` | dati di partenza: immagini e video reali e sintetici (`dataset`), voci reali e sintetiche di ASVspoof 2019 (`audio_dataset`), risultati già calcolati dei detector pubblici (`detector_results`), coppie di video abbinati (`matched`), voci reali (`voci`, `voci6`) |
| `tools/` | funzioni di servizio usate dai notebook e script di installazione |
| `envs/` | definizioni degli ambienti conda |

## Cosa non è incluso

- **Pesi dei modelli e programmi esterni**: li scarica lo script di installazione.
- **Video originali dei dataset di partenza** (Celeb-DF e SynthForensics). Le parti che li leggono si consultano con tutti i risultati, ma non si possono rieseguire:
  - `05`: «Confronto tra detector» e «Localizzazione»;
  - `07`: «Test alla cieca, attribuzione e metriche» (la parte con il detector; il test per i partecipanti funziona), «Generalizzazione tra generatori» e «Limiti dei detector: il test delle coppie abbinate».
- **DeepfakeBench**: i risultati dei detector pubblici sono già calcolati e inclusi (`assets/detector_results`, `outputs/media_giorno1/dfb`). Le celle che li usano leggono questi file e si rieseguono normalmente.

## Installazione per eseguire i notebook

Requisiti:
- Linux con GPU NVIDIA;
- conda, mamba o micromamba (se mancano, `setup_envs.sh` spiega come installare Miniforge);
- `curl`, `git` e una connessione a internet.

Dalla cartella `Day2`:

```bash
./setup_all.sh --profilo lettura    # solo ambienti e kernel Jupyter
./setup_all.sh                      # profilo "analisi": + modelli per le analisi (CLIP, wav2vec2, detector audio...)
```

| Profilo | Cosa permette | Disco |
|---|---|---|
| `lettura` | aprire i notebook con il kernel corretto | ~35 GB |
| `analisi` | rieseguire le celle di analisi | ~50 GB |

Lo script crea gli ambienti conda, registra i kernel Jupyter e scarica i modelli in `models_cache/`. Si può rilanciare in qualsiasi momento: non ripete ciò che è già installato. Il registro dell'installazione è in `logs/`.

Note:
- a fine installazione lo script segnala che manca DeepfakeBench: per il Day 2 si può ignorare, perché i suoi risultati sono già inclusi;
- con un driver NVIDIA non recente: `TORCH_CUDA=cu126 ./setup_all.sh` (oppure `cu128`);
- se un modello richiede l'accesso autenticato a Hugging Face, impostare `HF_TOKEN` prima di lanciare lo script.

## Esecuzione

1. Aprire la cartella `notebooks` in JupyterLab o in VS Code.
2. Scegliere il kernel indicato nella tabella dei notebook.
3. Eseguire una parte a partire dalla sua cella di avvio. Nella cella `PARAMETRI` si possono modificare i valori e rieseguire le celle successive.

I risultati vengono scritti in `outputs/<nome_parte>/` e sostituiscono quelli forniti.
