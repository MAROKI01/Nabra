# Nabra

Nabra (نبرة) is an academic NLP project for Moroccan Darija customer sentiment analysis, including Arabic script, Arabizi and code-switching.

## Final model

The deployed sentiment classifier blends 60% DarijaBERT-mix with weighted synthetic V4 and 40% logistic regression with synthetic V3. The weights were selected on validation macro F1.

| Metric | Week 5 test results |
|---|---:|
| Accuracy | 77.95% (99/127) |
| Macro F1 | 72.48% |
| Neutral recall | 55.56% (10/18) |

The same 127 reference labels were reproduced through fresh CPU inference, FastAPI, and a Docker container with networking disabled. The evaluation is exploratory because the existing test set was reused during model development.

## Features

- Analyze individual or multiline reviews and import CSV/XLSX files.
- Examine sentiment scores and word-removal explanations.
- Track the satisfaction index, filter reviews and export results.
- Record voice in the browser, preview it, and transcribe locally with Whisper. Audio upload also supports common formats.
- Run locally using the React frontend, FastAPI backend and CPU-only Docker image.

## Project structure

- backend/app — FastAPI routes, inference and preprocessing.
- frontend/src — React interface and styles.
- research/experiments/legacy — historical baselines, training scripts and local research assets.
- research/experiments/ensemble — preserved Week 5 research snapshot.
- models — local runtime copies of the trained model artifacts.
- tests — baseline, fresh inference and HTTP parity verification.
- docs — technical status, local academic reports and presentation.

The root features.py is a compatibility module for serialized scikit-learn preprocessors. Each research snapshot retains its original working-directory layout, including datasets and experimental outputs supplied separately.

## Run locally

Requirements are Docker Engine and Compose, Linux x86_64, and the local trained assets supplied separately with the project. A source checkout alone does not contain the trained weights.

Place the files from the original research archive in the following locations without rerunning training:

| Path relative to the checkout | Purpose |
|---|---|
| models/baseline/advanced.joblib | Previous baseline |
| models/ensemble/selected.pt | Tuned DarijaBERT final block and head |
| models/ensemble/lr.joblib | Fitted final logistic regression pipeline |
| ../.models/darijabert-mix/ | Full pretrained base and tokenizer |
| ../.models/whisper-tiny/ | Offline speech recognition model and tokenizer |

The verified base is SI2M-Lab/DarijaBERT-mix revision 68e4e7b88767fa9bc6ad5ce1c602c405ab3bfff7. The model directory can be overridden using NABRA_BASE_MODEL.

Provision the pinned multilingual Whisper-tiny snapshot once using the following command. It verifies each file by SHA-256 and reuses valid local files. Set NABRA_WHISPER_MODEL to override its Docker bind mount.

~~~bash
python3.12 scripts/download_whisper.py
~~~

~~~bash
docker compose build
docker compose up -d --no-build --wait --wait-timeout 150
~~~

Open http://127.0.0.1:8000 for the dashboard and http://127.0.0.1:8000/docs for API documentation. Stop the local service using docker compose stop. With prebuilt images and local model assets, the sentiment runtime works offline. Whisper also runs offline using the read-only local model mount. For recording, use localhost or HTTPS and grant microphone permission. Record up to 30 seconds, replay or discard the clip, transcribe, then check/edit the transcript before analysis. Upload limit is 10 MB. Tested formats are WAV, MP3, OGG/Opus, FLAC, WebM/Opus and M4A/AAC. Speech recognition can make mistakes, especially with dialect and background noise.

## Native development

Install Python 3.12, FFmpeg and Node.js 22. From the application checkout:

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r backend/requirements.txt
(cd frontend && npm ci && npm run build)
export HF_HUB_OFFLINE=1
export BASE_MODEL="$(realpath ../.models/darijabert-mix)"
export WHISPER_MODEL="$(realpath ../.models/whisper-tiny)"
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
~~~

Set NABRA_MODEL=baseline to use the previous classical model. The active final ensemble is the default.

## Verification and research

See [Week 6 status](docs/STATUS.md) for measured results and limitations, and the [research snapshot guide](research/experiments/ensemble/GUIDE.md) for model methodology. Verification requires test.csv and comparison.csv in research/experiments/ensemble and advanced_predictions.csv in research/experiments/legacy, provided separately in the research archive.

~~~bash
python tests/verify_container.py
NABRA_MODEL=baseline python tests/test_baseline.py
~~~

The research sources are preserved for academic reproducibility. Datasets, individual predictions, trained binaries, derived feature caches and personal feedback are distributed separately from this source repository. The original local archive also contains the academic notebooks and reports.

Datasets include ohidaoui/darija-reviews and the Moroccan Arabic Corpus by Garouani and Kharroubi. Use their applicable licenses when acquiring data.

## Audio verification

See [audio verification](docs/audio.md) for the real-speech and controlled-recording test procedures.

## Future work

Social media and e-commerce integrations, product-level sentiment analysis, and evidence-based AI suggestions for merchants.

**Author** — Noureddine Tahadout
