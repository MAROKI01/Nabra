# Local deployment

Nabra is a local CPU application. FastAPI serves the API and the compiled React dashboard on port 8000. No hosted service or public deployment is configured.

## Required files

The Git checkout intentionally excludes trained binaries and large speech assets. Obtain the project artifacts from the owner/archive without retraining, then place them relative to the application checkout as follows:

| Path | Required for |
|---|---|
| `models/ensemble/selected.pt` | DarijaBERT final block and classification head |
| `models/ensemble/lr.joblib` | Week 5 Logistic Regression pipeline |
| `models/baseline/advanced.joblib` | Optional preserved baseline mode |
| `../.models/darijabert-mix/` | Base encoder and tokenizer for the ensemble |
| `../.models/fihria-asr-0.6b/` plus `../.models/llama-b13572/llama-mtmd-cli` | Default offline fihrIA audio transcription |
| `../.models/whisper-tiny/` | Optional offline Whisper transcription |

The ensemble cannot initialize if its checkpoint, LR pipeline, or compatible base encoder is missing. It fails explicitly; it does not silently substitute the baseline. Audio transcription is optional and returns `503` when the selected ASR assets are absent. The base encoder revision is `68e4e7b88767fa9bc6ad5ce1c602c405ab3bfff7`.

## Prerequisites

- Linux x86_64 (the verified environment is Ubuntu under WSL2)
- Docker Engine with Compose v2, recommended for the reproducible packaged run
- For native development: Python 3.12, Node.js 22/npm, and FFmpeg
- The model files in the table above

## Docker run

From the `Nabra` application root:

```bash
docker compose build
docker compose up -d --no-build --wait --wait-timeout 150
docker compose ps
```

Compose binds only to loopback at `127.0.0.1:8000`. Open the UI at [http://127.0.0.1:8000/](http://127.0.0.1:8000/), interactive API docs at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs), and readiness at [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health). The container runs as an unprivileged user, uses CPU Torch, mounts model assets read-only, and keeps Hugging Face offline mode enabled. A named volume stores the runtime model cache.

Stop with `docker compose stop`; resume with `docker compose start`. Remove the container with `docker compose down`. The named model cache is retained by `down` unless volumes are explicitly removed.

## Environment variables

Compose reads these optional variables from the shell or a local `.env` file in the application root:

| Variable | Default | Meaning |
|---|---|---|
| `NABRA_MODEL` | `ensemble` | `ensemble` selects Week 5 60/40; `baseline` selects the preserved classical baseline |
| `NABRA_NEGATION` | `on` | `on` applies the small standalone negation normalization; `off` restores original Week 5 inference |
| `NABRA_PREPROCESSING` | `on` | `on` applies the additional benchmark-preserving normalization; `off` retains negation-only behavior |
| `NABRA_CONTEXTUAL_NEGATION` | `on` | Separates known fused negative verbs in longer reviews; `off` restores the previous preprocessing revision |
| `NABRA_RETAIL_RULES` | `on` | Enables retail vocabulary, moderate-assessment normalization and expanded contrast detection; `off` restores the contextual-negation revision |
| `NABRA_ASR` | `fihria` | Local audio recognizer: `fihria` or `whisper` |
| `NABRA_BASE_MODEL` | `../.models/darijabert-mix` | Host path for the DarijaBERT base directory |
| `NABRA_FIHRIA_MODEL` | `../.models/fihria-asr-0.6b` | Host path for fihrIA model files |
| `NABRA_LLAMA_BIN` | `../.models/llama-b13572` | Host path containing `llama-mtmd-cli` |
| `NABRA_WHISPER_MODEL` | `../.models/whisper-tiny` | Host path for the optional Whisper model |

For a native process, `BASE_MODEL`, `WHISPER_MODEL`, `FIHRIA_MODEL_DIR`, and `LLAMA_MTMD_CLI` are the corresponding direct path variables. `INFERENCE_BATCH_SIZE` accepts 1–32. `HF_HUB_OFFLINE=1` prevents network retrieval; use it when the local base model is provisioned.

Example selecting the preserved original inference pipeline in Docker:

```bash
NABRA_NEGATION=off NABRA_PREPROCESSING=off docker compose up -d --build --wait
```

## Native development

From the application root, with the local model assets in place:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r backend/requirements.txt
cd frontend && npm ci && npm run build && cd ..
export HF_HUB_OFFLINE=1
export BASE_MODEL="$(realpath ../.models/darijabert-mix)"
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

## Offline speech provisioning

Provision the selected ASR assets before running offline transcription. These commands fetch model files once and are not needed for sentiment-only use:

```bash
python3.12 scripts/download_darija_asr.py
python3.12 scripts/download_whisper.py
```

Then rebuild/restart Compose. The active recognizer is selected with `NABRA_ASR`. Physical microphone capture requires browser microphone permission and localhost or HTTPS. Transcripts should be reviewed before classification.

## Local verification

From the application root with `.venv-week6` prepared and model files present:

```bash
export PATH="$(realpath ../.week6-tools/bin):$PATH"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export BASE_MODEL="$(realpath ../.models/darijabert-mix)"
../.venv-week6/bin/python -m pip check
../.venv-week6/bin/python tests/verify_week5.py
../.venv-week6/bin/python tests/verify_api.py
../.venv-week6/bin/python tests/verify_negation.py
../.venv-week6/bin/python tests/verify_preprocessing.py
NABRA_MODEL=baseline ../.venv-week6/bin/python tests/test_baseline.py
(cd frontend && npm run build)
sha256sum -c ../.week6-tools/research-reorganized.sha256
```

For a live Docker HTTP parity run, first start Compose and run `../.venv-week6/bin/python tests/verify_container.py`. The manifest is private local research tooling and is not part of the public source checkout. Do not claim checksum verification on a machine where the separately supplied manifest or artifacts are unavailable.
