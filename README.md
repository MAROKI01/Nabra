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
- Automatically restore analyzed reviews, scores, cached explanations and unfinished text drafts on reload.
- Record voice in the browser, preview it, and transcribe locally with fihrIA-ASR (Moroccan Darija). Audio upload also supports common formats.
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
| ../.models/whisper-tiny/ | Alternative offline Whisper model and tokenizer |
| ../.models/fihria-asr-0.6b/ | Quantized Darija ASR and audio projector |
| ../.models/llama-b13572/ | CPU inference engine for Darija ASR |

The verified base is SI2M-Lab/DarijaBERT-mix revision 68e4e7b88767fa9bc6ad5ce1c602c405ab3bfff7. The model directory can be overridden using NABRA_BASE_MODEL.

Provision both pinned offline speech models and the CPU inference engine once. The scripts verify SHA-256 hashes and reuse valid local files. fihrIA-ASR 0.6B is the default Darija recognizer. Set NABRA_ASR=whisper to explicitly select Whisper-tiny.

~~~bash
python3.12 scripts/download_whisper.py
python3.12 scripts/download_darija_asr.py
~~~

~~~bash
docker compose build
docker compose up -d --no-build --wait --wait-timeout 150
~~~

Open http://127.0.0.1:8000 for the dashboard and http://127.0.0.1:8000/docs for API documentation. Stop the local service using docker compose stop. With prebuilt images and local model assets, the sentiment runtime works offline. Both speech engines run offline using read-only local model mounts. For recording, use localhost or HTTPS and grant microphone permission. Record up to 30 seconds, replay or discard the clip, transcribe, then check/edit the transcript before analysis. Upload limit is 10 MB. Tested formats are WAV, MP3, OGG/Opus, FLAC, WebM/Opus and M4A/AAC. Speech recognition can make mistakes, especially with dialect and background noise.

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
export FIHRIA_MODEL_DIR="$(realpath ../.models/fihria-asr-0.6b)"
export LLAMA_MTMD_CLI="$(realpath ../.models/llama-b13572/llama-mtmd-cli)"
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
~~~

Set NABRA_MODEL=baseline to use the previous classical model. The active final ensemble is the default.

The runtime ensemble also normalizes a small set of standalone Darija negation variants in Arabic and Arabizi before inference. The original 60/40 probability blend and model files are preserved. Set `NABRA_NEGATION=off` to reproduce the original Week 5 inference pipeline without this normalization. Both modes reproduced the 127 reference predictions; see [the verification log](docs/STATUS.md).

The default preprocessing revision also handles expressive repeated letters in known sentiment words, selected Arabic and Arabizi spelling variants, unambiguous standalone slang and emoji-only opinions. An explicit contrast can trigger a mixed-opinion indicator when the two clauses receive opposing predictions. Reviews with a leading model score below 50% are marked uncertain. These indicators retain the ensemble's three-class decision and satisfaction-index calculation. Set `NABRA_PREPROCESSING=off` to return to the negation-only revision.

Contextual negation also separates known fused negative verbs inside longer reviews, retaining surrounding words. Set `NABRA_CONTEXTUAL_NEGATION=off` to restore the prior preprocessing revision. Saved reviews and explanations are refreshed when the model version changes.

The retail vocabulary revision normalizes complete quality judgments and moderate assessments into canonical Darija expressions before scoring. It also recognizes more explicit contrast markers for the mixed-opinion indicator. Set `NABRA_RETAIL_RULES=off` to restore the previous contextual-negation revision.

## Saved session

Nabra saves reviewed text, prediction scores, cached word impacts and the unfinished draft in the browser's local storage, separated by active model version. Reopen the same browser and URL to continue. Clear session removes the active saved history. Raw recordings remain temporary; transcripts are saved in the editor. No server-side customer history is maintained. Browser storage is limited and can be deleted by clearing site data or private browsing. Export CSV for a separate copy.

When upgrading from the original Week 5 runtime or negation-only revision, Nabra refreshes saved review scores, retains their identifiers and draft, and recalculates word impacts on demand. The earlier versions' local history is retained for rollback.

## Verification and research

See the [Week 6 deliverables report](docs/WEEK6-REPORT.md), [API contract](docs/API.md), and [local deployment guide](docs/DEPLOYMENT.md). The [Week 6 status](docs/STATUS.md) contains the detailed phase evidence and limitations. The [research snapshot guide](research/experiments/ensemble/GUIDE.md) documents model methodology. Verification requires `test.csv` and `comparison.csv` in `research/experiments/ensemble` and `advanced_predictions.csv` in `research/experiments/legacy`, provided separately in the research archive.

~~~bash
python tests/verify_container.py
python tests/verify_negation.py
python tests/verify_preprocessing.py
NABRA_MODEL=baseline python tests/test_baseline.py
~~~

The research sources are preserved for academic reproducibility. Datasets, individual predictions, trained binaries, derived feature caches and personal feedback are distributed separately from this source repository. The original local archive also contains the academic notebooks and reports.

Datasets include ohidaoui/darija-reviews and the Moroccan Arabic Corpus by Garouani and Kharroubi. Use their applicable licenses when acquiring data.

## Audio verification

See [audio verification](docs/audio.md) for the real-speech and controlled-recording test procedures.

## Future work

Social media and e-commerce integrations, product-level sentiment analysis, and evidence-based AI suggestions for merchants.

**Author** — Noureddine Tahadout
