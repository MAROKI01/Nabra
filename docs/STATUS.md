# Nabra Week 6 status

## Phase 1 — Local environment and baseline (passed)

Python 3.12.3 on Ubuntu WSL x86_64. Fresh isolated environment: `../.venv-week6` (relative to the application root). The incomplete original environment was preserved. Installed the root pins with Torch 2.16.0+cpu from the official CPU wheel index, matching the final research snapshot. All dependencies resolved and pip check passed. The exact installed packages are recorded in `week6-environment.txt`.

FFmpeg 7.0.2-static was extracted from imageio-ffmpeg 0.6.0 into `../.week6-tools/bin/ffmpeg` for local testing. No system packages were changed.

Original checks.py passed unchanged, including 127/127 baseline predictions, invalid input, batch/single consistency, explanations, CSV/XLSX import, and invalid/silent audio. HTTP TestClient latency for the 127 single requests was median 9.30 ms, p95 12.66 ms. Total regression suite wall time was 3.61 s. A temporary localhost Uvicorn instance returned HTTP 200 for health, the frontend HTML and JS/CSS assets, and a negative prediction for ma3jebnich. Time to ready was 2.124 s, and resident memory was 186268 KiB (~182 MiB). The server was stopped after testing. Full browser UI interaction and valid audio transcription remain pending. Starlette emitted a deprecation warning for httpx-backed TestClient, though the suite passed.

## Phase 2 — Fresh final model inference (passed)

Base: SI2M-Lab/DarijaBERT-mix, public revision 68e4e7b88767fa9bc6ad5ce1c602c405ab3bfff7. Local copy: `../.models/darijabert-mix`. SHA-256 of pytorch_model.bin: 0a738e7884564f5e4bccfd4358ced7b5564cc94a039d11e408d41b9a41fa94c5. The precise revision originally used in Week 5 was not recorded, but this revision reproduced every label.

Original ensemble.py returned positive (negative 0.0886, neutral 0.0581, positive 0.8534) for منتوج زوين بزاف. Original bert.predict and the serialized LR were then evaluated on all 127 test texts in batches of 32. Predictions were joined to comparison.csv by unique row_id, with actual labels checked. The script never reads cached BERT probabilities or rewrites the research outputs.

| Check | Result |
|---|---:|
| Ensemble reference labels matched | 127/127 |
| DarijaBERT V4 reference labels matched | 127/127 |
| LR V3 reference labels matched | 127/127 |
| Correct labels | 99/127 |
| Accuracy | 77.9527559% |
| Macro F1 | 72.4757561% |
| Neutral recall | 55.5555556% (10/18) |

Confusion matrix (true rows, predicted columns; negative, neutral, positive):

    [[35, 3, 3],
     [2, 10, 6],
     [7, 7, 54]]

There were zero mismatches. Loading both models took 3.374 s. Scoring all 127 reviews took 24.763 s (~5.13 reviews/s), with one Torch thread as in the original bert.py. Peak process RSS was 1032.45 MiB, including model loading and the verification run. These are single-run local measurements. Single-review ensemble latency and full API performance remain Phase 4 work.

The benchmark remains exploratory due to previous reuse of this test set.

## Reproduction commands

Run from the application root, Nabra-offline/Nabra, inside WSL.

~~~bash
python3.12 -m venv ../.venv-week6
../.venv-week6/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r docs/week6-environment.txt
export PATH="$(realpath ../.week6-tools/bin):$PATH"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 BASE_MODEL="$(realpath ../.models/darijabert-mix)"
../.venv-week6/bin/python -m pip check
NABRA_MODEL=baseline ../.venv-week6/bin/python checks.py
(cd final_model && ../../.venv-week6/bin/python ensemble.py "منتوج زوين بزاف")
../.venv-week6/bin/python docs/verify_week5.py
sha256sum -c ../.week6-tools/research.sha256
~~~

The local integrity manifest covers the two model families, reference predictions, final checkpoint, LR pipeline, test CSV, both BERT caches and ensemble weight. All nine checks passed after inference. No training or data generation occurred. Existing application code and the research snapshot were preserved.

## Phase 3 — FastAPI integration (passed)

The default model is now the Week 5 ensemble. Set NABRA_MODEL=baseline to select the saved advanced model. Unknown modes and initialization errors fail explicitly. Both models load once per process. BASE_MODEL can point to a local copy, with the verified workspace copy discovered automatically or the pinned public revision used by default. The loaded classifier class order is validated. Runtime paths are independent of the current working directory.

The inference layer preserves the original BERT tokenization (do_lower_case=False, 96-token truncation), masked mean pooling, checkpoint block/head and 60/40 softmax probability blend. Requests use batches of up to 32 internally, configurable through INFERENCE_BATCH_SIZE (1–32). Transformer inference is serialized per process to bound resource consumption. Both joblib models use the unchanged root features.py preprocessing, whose implementation matches the research snapshot.

Existing endpoint paths and prediction response fields are preserved. /health additionally returns the active model, version and weights.

### Verification

- Original checks.py passed in baseline mode, including all 127 reference predictions, explanations, CSV/XLSX imports, malformed and silent audio.
- Ensemble API test ran from the outer workspace with NABRA_MODEL unset, proving default mode and working-directory independence.
- /batch: 127/127 reference predictions with input ordering preserved.
- /predict: 127/127 reference predictions.
- Accuracy 77.9527559%, macro F1 72.4757561%, neutral recall 55.5555556% (10/18).
- Confusion matrix [[35, 3, 3], [2, 10, 6], [7, 7, 54]].
- Each probability vector summed to one within floating point tolerance. Maximum single-versus-batch score difference was 0.0000469685 (0.00470 percentage points), with identical labels. The parity check permits up to 0.0001 absolute score difference.
- Ensemble smoke checks passed for health, frontend route, blank input, single-word explanation, CSV import and malformed audio.
- All nine original artifact SHA-256 checks passed after integration.

From the application root in the Phase 1 environment:

~~~bash
NABRA_MODEL=baseline ../.venv-week6/bin/python checks.py
NABRA_MODEL=ensemble ../.venv-week6/bin/python docs/verify_api.py
sha256sum -c ../.week6-tools/research.sha256
~~~

The tests use local ASGI TestClient requests. Full ensemble endpoint stress tests, live network/browser verification, latency and memory measurements, valid audio, and Docker changes remain subsequent phases. The existing Dockerfile still packages the baseline-era application and requires the Phase 6 update.

## Phase 4 — Functional, HTTP performance and browser verification (passed, optional ASR unavailable)

Executed `docs/verify_phase4.py` against a real Uvicorn listener on 127.0.0.1:18764, using the ensemble, offline model assets and one Torch CPU thread. The machine reported Intel Core i5-8350U (8 logical CPUs), x86_64 WSL, 7.4 GiB RAM. Both temporary loopback servers were stopped and their ports checked.

Raw measurements are in `phase4-results.json`, with startup/shutdown evidence in `phase4-server.log`. Eighteen test groups passed:

- Health, OpenAPI routes, frontend HTML and static assets.
- Arabic, Arabizi, code-switching, mixed opinion and question-style inputs, checked for valid score vectors, preserved text/order and consistent labels.
- Eight invalid single inputs, seven invalid batch inputs, and exact 2000-character input boundary.
- UTF-8 BOM CSV, comma/semicolon formats, XLSX, empty rows, bad format, missing column, empty import, >500 reviews and >5 MB upload.
- Single-word and multiword explanations, 70-word input (first 60 words evaluated), top-six result sorting and invalid input.
- Malformed, silent, >30-second and >10 MB audio rejection. A valid audible WAV tone decoded successfully and received HTTP 503 because the optional Whisper model was not available offline. Successful speech recognition remains unverified.
- Batches of 1, 8, 32, 100 and 500 reviews, including order/label consistency, plus four concurrent single requests.
- Fresh real HTTP inference on 127 original test rows matched all 127 reference predictions. Accuracy 77.9527559%, macro F1 72.4757561%, neutral recall 55.5555556% (10/18). Confusion matrix remained [[35,3,3],[2,10,6],[7,7,54]].
- All nine original research artifact checksums matched.

The brief illustrative inputs are qualitative smoke checks, not new evaluation data. The model classified "livraison bti2a" as positive, illustrating remaining generalization errors. No threshold changes, training or additional datasets were introduced.

### CPU and memory results

All values are local HTTP wall-clock measurements (single run except 30 warmed single-review calls). Batch timings for sizes 1–500 use six short repeated smoke-test inputs, while the benchmark batch uses actual held-out review lengths.

| Metric | Measured |
|---|---:|
| Process launch to health readiness | 21.183 s |
| Single request median (30 calls) | 242.41 ms |
| Single request p95 | 512.86 ms |
| Batch 1 | 157.73 ms |
| Batch 8 | 472.05 ms |
| Batch 32 | 1.181 s |
| Batch 100 | 3.629 s |
| Batch 500 | 23.159 s |
| Four concurrent singles, wall time | 660.90 ms |
| Benchmark 127 actual reviews | 36.875 s |
| Explain 1 word | 399.23 ms |
| Explain 5 words | 632.45 ms |
| Explain 70 words (60 candidates) | 18.291 s |
| RSS at readiness | 521.47 MiB |
| Warm RSS | 929.95 MiB |
| RSS after 500 short reviews | 930.41 MiB |
| Maximum RSS (Linux VmHWM) | 1163.00 MiB |
| Final RSS | 1044.26 MiB |

Long explanations and large requests can take tens of seconds with CPU inference. The present 60-word cap and 32-item internal chunks are effective bounds for the tested cases. Phase 5 should provide visible explanation loading/error states, and Phase 6 should align HTTP timeout limits with measured behavior. A 4 GiB hosting candidate remains plausible for one sentiment worker, subject to container-level checks. Whisper memory and latency have not been measured.

### Browser verification

Opened the existing React production distribution at http://127.0.0.1:18763 in the in-app browser. An Arabic, Arabizi and code-switched three-review submission yielded two positive and one negative review, satisfaction index 66.7. Expanded the negative review, observed the three probability scores and a word-removal explanation. Sentiment filtering (one negative), search (zero nonmatching), CSV export and clearing the session worked. The exported CSV was read back and contained three ordered rows with labels and scores. No browser console warnings/errors were observed during these interactions. The server log recorded a harmless favicon 404. Browser file upload dialogs and full cross-device visual/accessibility review were not exercised in this phase; the HTTP import endpoints were tested directly.

Reproduce from Nabra-offline/Nabra in WSL with the Phase 1 environment and local FFmpeg:

~~~bash
export PATH="$(realpath ../.week6-tools/bin):$PATH"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
../.venv-week6/bin/python docs/verify_phase4.py
sha256sum -c ../.week6-tools/research.sha256
~~~

## Phase 5 — Frontend finalization

The production React build now displays the model and blend weights from /health. The responsive editor includes review limits, upload feedback, validation, draft retention on failure, word-impact progress and retry, and accessible keyboard focus. The satisfaction gauge and sentiment controls share the same session totals. Manrope and the interface icons are packaged locally. The Phase 4 asset check now discovers hashed JS and CSS paths in the current HTML.

Run from Nabra in WSL with the Phase 1 environment and FFmpeg on PATH:

~~~bash
(cd web && npm ci --no-audit --no-fund && npm run build)
HF_HUB_OFFLINE=1 ../.venv-week6/bin/python docs/verify_api.py
sha256sum -c ../.week6-tools/research.sha256
HF_HUB_OFFLINE=1 ../.venv-week6/bin/python -m uvicorn service:app --host 127.0.0.1 --port 18763
~~~

Clean installation, strict TypeScript and Vite production build passed. Both single and batch inference matched 127/127 reference labels. Accuracy 77.95%, macro F1 72.48%, neutral recall 55.56%. All nine integrity checks passed.

Browser verification covered widths from 320 to 1280 CSS pixels, including desktop and phone visual review, mixed-script examples, index 66.7 for two positive and one negative, word-impact progress and results, search, sentiment filtering, no matches, invalid URL-only input with retained draft, dismissal and session reset. Reloading was necessary to replace a cached older page. The native chooser test stalled. A separate local jsdom 24.1.3 harness exercised the compiled bundle against the live API for CSV import, export contents and reimport, XLSX import and invalid audio rejection. The harness and its test workbook are outside the app under ../.week6-tools/frontend-test. Run node ../.week6-tools/frontend-test/test.cjs while the server is running. Successful Whisper transcription remains unverified. The loopback server was stopped.

## Phase 6 — Local Docker packaging and verification (passed)

Docker Engine 29.9.2 on WSL x86_64 built nabra-week6:local. The frontend stage uses Node 22 and npm ci plus the strict TypeScript/Vite build. The Python 3.12 slim Bookworm runtime installs the Phase 1 dependency lock (CPU Torch 2.16.0) and FFmpeg. pip check passed. The runtime runs as UID 10001, contains only required application/model artifacts and compiled frontend, and uses a read-only bind of the pinned local DarijaBERT base with an independent cache volume. The source build context was 31.17 MB. Research datasets and historical experiment artifacts were excluded from the image.

Image ID sha256:5f84e7bdcc586bc65db325e52237249c8c523ad5189cba6ba74ec927320093f4 (2,865,678,510 bytes uncompressed). Base image digests observed at build:
- Node: sha256:c88745c2d38bc82ba20d2bdfdb18423b1d2b8968dbcfc6dbae140044ed14b31e
- Python: sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2

The Compose service became healthy in 13.448 s (including the health wait). Port 8000 is published exclusively on 127.0.0.1. Docker stats reported 413 MiB at readiness and 528.6 MiB following the restarted benchmark run (these are Docker working-set readings, distinct from Phase 4 process peak RSS).

| Verification | Result |
|---|---|
| Initial container /batch | 127/127, 28.26 s |
| Initial container /predict | 127/127 |
| Restart | Same container ID, new start time, healthy |
| Post-restart /batch | 127/127, 32.99 s |
| Network-disabled fresh container | healthy, network=none |
| Offline /batch | 127/127, 28.76 s |
| Offline /predict | 127/127 |
| Baseline image mode (network=none, no base mount) | healthy, negative example classified |
| All nine research checksums | passed |

Both full parity runs recorded maximum single/batch score delta 0.00004697. Accuracy 77.9527559%, macro F1 72.4757560%, neutral recall 55.5555556% (10/18), confusion matrix [[35,3,3],[2,10,6],[7,7,54]]. Static HTML/JS/CSS, validation, explanations, CSV import and invalid audio also passed over HTTP. Browser at http://127.0.0.1:8000 displayed the live 60/40 ensemble, three multilingual predictions (two positive and one negative), satisfaction index 66.7. Optional successful Whisper transcription remains unverified, and its model is not bundled.

Run in WSL from Nabra-offline/Nabra:

~~~bash
docker compose --progress plain build
docker compose up -d --no-build --wait --wait-timeout 150
../.venv-week6/bin/python docs/verify_container.py
docker compose restart nabra
docker compose up -d --no-build --wait --wait-timeout 150
../.venv-week6/bin/python docs/verify_container.py --batch-only
sha256sum -c ../.week6-tools/research.sha256
~~~

Offline verification uses docker run --network none with read-only mounts of the base model, docs/verify_container.py at /tmp/verify_container.py and test.csv/comparison.csv at /tmp/ respectively. After healthy readiness, execute python /tmp/verify_container.py --data /tmp inside the container. These evaluation files are mounted only into the temporary verification container and are absent from the image.

Local offline recovery backup is at ../.week6-backup (1.5 GiB). It contains the docker save archive, separate base model copy, Compose configuration, SHA256SUMS and recovery README. All archive checksums passed, docker load recovered the same image ID, and a network-disabled container using the backup model copy became healthy and classified ma3jebnich as negative. Temporary verification containers were stopped. The original local Compose service remains healthy for the demo and can be stopped using docker compose stop.

## Next milestone

Phase 7 hosted deployment requires owner selection of hosting target and authorization. Phase 6 ran exclusively on the local machine. No registry push or hosted publishing occurred.

### Typography refinement after Phase 6

Alexandria Variable 5.3.1 (SIL OFL 1.1) is bundled for Arabic codepoints only, with Manrope retained for Latin script. The font and license are served from the local production image. Updated image sha256:c7fcf137c7079670e103f76196bbcb5ff4f540a834a6440205c464ce043df544 rebuilt and healthy. Browser confirmed Arabic logo, review and mixed-script results rendered with the new font. Batch parity 127/127 (23.27 s), all nine original research checksums passed. The original verified Phase 6 recovery archive remains available with its earlier typography.

### Repository organization

The source tree was reorganized after the initial GitHub submission. Use the root README for the current commands. Earlier phase logs retain the original paths as recorded at the time.

- backend/app/main.py is the FastAPI entry point (backend.app.main:app).
- backend/requirements.txt is the verified runtime dependency lock.
- frontend/src contains the React application and styles.
- research/experiments/legacy retains the older experiment scripts, manifests, notebooks, local datasets and outputs in their original relative layout.
- research/experiments/ensemble retains the original final_model research snapshot.
- models/baseline and models/ensemble contain local byte-identical runtime copies, with the original artifacts retained in the research snapshots.
- tests contains verification scripts. Academic PDF/TeX and PowerPoint artifacts are retained locally in docs/reports and docs/presentations.
- Root features.py re-exports the historical preprocessing functions for compatibility with the saved joblib models.

Verified the native frontend build (identical hashed JS, CSS and font assets), baseline regression suite, and fresh Week 5 inference (127/127 for each component and the ensemble). The rebuilt Compose image became healthy and both /predict and /batch matched 127/127 reference labels. Test accuracy, macro F1 and neutral recall remain 77.95%, 72.48% and 55.56%. The original nine checksums and three runtime-copy checks passed using ../.week6-tools/research-reorganized.sha256. All private artifacts remain excluded from Git. The Phase 6 recovery archive retains its original self-contained directory layout.
Offline container with network=none: healthy; batch parity 127/127 (29.92 s), HTTP checks and all checksums passed.

### Direct microphone recording and offline speech recognition

Added MediaRecorder capture with manual stop, automatic stop at approximately 29.5 seconds, playback, discard and explicit transcription. The resulting transcript is editable before sentiment analysis. Tracks are released after recording, and the playback URL is revoked on discard/unmount. A secure browser origin (localhost or HTTPS) and microphone permission are required.

The multilingual openai/whisper-tiny snapshot is pinned to 169d4a4341b33bc18d8881c4b69c2e104e1cc0af. scripts/download_whisper.py verifies all eleven files by SHA-256 and stores them outside the repository. Compose mounts the model read-only with WHISPER_MODEL=/models/whisper-tiny. Transcription loads the local safetensors and processor with local_files_only, and serializes Whisper requests. No cloud transcription service is used.

Testing used a public-domain Arabic greeting from Wikimedia Commons (TwoThirty; source specified in docs/audio.md). Pronunciation was transcribed as السلام عليكم in WAV, MP3, OGG/Opus, FLAC, WebM/Opus and M4A/AAC. All six passed with networking disabled (1.45–2.20 s per clip), as well as malformed/empty/silent/oversized/over-duration validation and transcript-to-prediction. Ordinary non-faststart M4A also passed on the live Compose service. The compiled recording workflow was tested using controlled microphone events with real WebM speech. Start, manual/automatic stop, preview, discard, permission denial, track cleanup, transfer to the review editor, prediction and clearing results passed. The desktop and 375 px browser layout were visually checked, including no horizontal overflow. Physical microphone capture and Darija speech recognition quality remain device/speaker dependent and were not directly measured.

The original baseline suite passed. The rebuilt Docker service matched all 127 reference labels in single and batch mode, and the network-disabled service matched all 127 in batch mode. Metrics remain 77.95% accuracy, 72.48% macro F1, 55.56% neutral recall. All twelve research/runtime-copy checksum checks passed and all eleven Whisper file hashes verified. The original Phase 6 recovery archive remains its earlier self-contained version.

The comprehensive Phase 4 suite passed again with Whisper enabled (18/18 test groups, including 500-review batch, XLSX/CSV imports and concurrent prediction). Peak process RSS with both models loaded was 1360 MiB. The audible synthetic tone produced a spurious transcript, illustrating that the silence check is not a general speech detector. Users should review the transcript before sentiment analysis. The original Phase 4 measurements are retained separately.

### Darija ASR accuracy improvement

The default ASR is now fihrIA-ASR 0.6B Q4_K_M with the matching BF16 projector, executed on CPU using the verified llama.cpp b13572 release. Whisper-tiny remains selectable with NABRA_ASR=whisper. Both model files and the runtime release are provisioned by scripts/download_darija_asr.py with pinned SHA-256 hashes and mounted read-only by Compose. The model is loaded for each transcription to avoid holding its memory indefinitely. A temporary 16 kHz PCM WAV is removed after inference. The ASR output line is parsed and special language markers/trailing chat text are discarded.

A diagnostic comparison on six real speech clips (one fihrIA model-card sample and five anassdabaghi/tts_darija subtitle-aligned examples) produced approximate normalized CER of 62.96% for Whisper-tiny and 23.61% for fihrIA-ASR. The six clips are not a formal independent evaluation, and the user's specific recording was not available. The code-switched phone example was transcribed as التلفون ديالي طاح وتهرس ليه l'écran, compared with Whisper's تالي فونديالي تحو ترسلي لكه. The second example, ما بغيت دار، ما بغيت طوموبيل، ما بغيت فلوس, was correctly reproduced by the specialized model. The reference samples and model documentation are linked in docs/audio.md.

All six audio formats and validation tests passed against the rebuilt Compose service, and the recording workflow integration test passed. A network-disabled container became healthy, reproduced both Darija regression phrases (5.85 and 3.25 seconds), and matched 127/127 sentiment reference labels. Accuracy 77.95%, macro F1 72.48%, neutral recall 55.56%. All twelve research and runtime-copy checksum checks passed. No ASR or sentiment model training was conducted.

### Persistent browser session and explanation cache

The frontend now stores completed reviews, class probabilities, successfully generated explanations and the editable draft in browser localStorage. Session keys include the active sentiment model version, preventing baseline and ensemble results from being mixed. Fresh imports and analyses append to the saved history with stable row IDs. Raw microphone recordings remain temporary. Clear session removes the active model's saved history (including its draft and cached explanations). Browser storage errors are displayed while preserving in-memory work for CSV export. Storage is browser/profile/origin-specific and has finite quota; clearing browser data removes it.

The compiled UI passed tests/verify_session.cjs with real API responses, including reload, draft, cached explanation reuse, export, different-model isolation, clear and quota failure. The existing controlled voice-recording test also passed. A real browser reload on an isolated localhost test origin restored two reviews, satisfaction index 50.0 and an unfinished draft. Clear session followed by reload restored an empty session. The production Docker build is healthy. Fresh batch parity remains 127/127 (77.95% accuracy, 72.48% macro F1, 55.56% neutral recall), and all twelve artifact checksum checks passed.

### Standalone negation normalization

Added targeted normalization of equivalent standalone complaints in Arabic script and Arabizi before both classifiers. The shared 60/40 probability blend uses the same trained models and preserves the original review text in API results. The runtime version is `week5-darijabert-v4-lr-v3-negation-v1`. Set `NABRA_NEGATION=off` to select the original Week 5 pipeline. Baseline mode is independent. No retraining, threshold adjustment or dataset modification was performed.

The rebuilt local Docker API reproduced all 127 saved labels in batch (30.94 s) and single prediction mode, with maximum single/batch score delta 0.00004697. Accuracy 77.9527559%, macro F1 72.4757560%, neutral recall 55.5555556% and confusion matrix [[35,3,3],[2,10,6],[7,7,54]] were reproduced. All twelve original artifact hashes and HTTP smoke checks passed. Fifteen standalone negation cases passed batch, single and CSV inference plus explanation checks (`tests/verify_negation.py`). A separate offline native run with `NABRA_NEGATION=off` reproduced all 127 labels in both modes and passed the same API contract checks, confirming the original pipeline remains available.

Fresh before/after inference on the ten previously collected public product reviews corrected one false positive and preserved the other nine labels. The corrected complaint score was 63.53% negative (previously 51.6% positive). The sample distribution changed from 6 positive / 4 negative to 5 positive / 5 negative, with satisfaction index changing from 60 to 50. Mixed sentiments and negations outside the supported standalone expressions remain limitations. This small diagnostic sample is separate from the research benchmark; its raw text and predictions are retained only in the private workspace tooling directory.

Browser verification confirmed migration of all ten saved reviews, the revised scores and the corrected sentiment after refreshing the existing dashboard. The upgrade preserves the original model-specific cache and draft, refreshes prediction scores and recalculates explanations on demand. The compiled session tests passed migration, reload, export, explanation reuse, clear without legacy-history resurrection, quota failure and model isolation. The recording integration test passed with the existing WebM fixture, and the baseline regression suite passed with the local FFmpeg binary.

### Extended Darija linguistic preprocessing

Five candidate normalizers were evaluated consecutively with fresh offline inference on the 127 benchmark records and ten existing Jumia reviews. Each candidate only entered the next stage after reproducing the benchmark prediction vector and the existing corrected Jumia labels. The original models, 60/40 blend and datasets were fixed. There was no threshold tuning. The limited rules are defined in `backend/app/preprocessing.py`.

| Stage | Benchmark inputs affected | Reference labels reproduced | Jumia labels changed |
|---|---:|---:|---:|
| Existing negation layer | — | 127/127 | — |
| Expressive repeated letters | 1 | 127/127 | 0 |
| Arabic spelling variants | 0 | 127/127 | 0 |
| Arabizi spelling variants | 0 | 127/127 | 0 |
| Standalone slang | 1 | 127/127 | 0 |
| Standalone emoji | 0 | 127/127 | 0 |

Every stage reproduced accuracy 77.95%, macro F1 72.48% and neutral recall 55.56%. The stages changed the classifications of additional diagnostic examples, including an elongated negative adjective, feminine/contracted negation, an Arabizi negation variant, and standalone happy/angry emoji. The repeated-letter normalizer also raised the negative score of one real review from 57.32% to 65.73%. The other normalization stages did not change any Jumia input in the sample. These diagnostic examples demonstrate coverage of the selected expressions; they are not an independent accuracy estimate. Broad spelling changes, ambiguous slang, multi-clause negation scope and mixed text/emoji remain outside the normalization rules.

Contrast detection splits a single explicit contrast and marks mixed sentiment only when the existing ensemble predicts opposing positive and negative clauses. The whole-review prediction remains the research-compatible three-class label. Two benchmark and two Jumia reviews were flagged after independent clause inference. The dashboard also displays the leading class score and flags scores below 0.5 as uncertain, without changing the final decision. These scores have not been calibrated as probabilities of correctness. The ten Jumia reviews remain five positive and five negative, with three uncertain indicators and two mixed-opinion indicators. A real browser refresh migrated all ten saved reviews to the new model revision and displayed those indicators.

The default runtime version is `week5-darijabert-v4-lr-v3-negation-v1-preprocessing-v1`. Roll back to negation-only with `NABRA_PREPROCESSING=off`, or to original ensemble inference with `NABRA_NEGATION=off`. The original cached history is retained and the latest history is migrated with refreshed scores and mixed-opinion flags. To repeat the staged evaluation now that preprocessing is enabled by default, run `NABRA_PREPROCESSING=off HF_HUB_OFFLINE=1 ../.venv-week6/bin/python ../.week6-tools/evaluate_preprocessing.py`. The private results and previously collected Jumia sample remain outside Git in `../.week6-tools/`. Public regression coverage is provided by `tests/verify_preprocessing.py` and `tests/verify_container.py`.

The final rebuilt Docker image became healthy and passed the preprocessing and negation tests, HTTP checks, all 127 reference labels in both batch and single inference, and all twelve artifact checksums. Batch inference took 26.38 s including contrast inference, with maximum single/batch score delta 0.00004697. The final confusion matrix remained [[35,3,3],[2,10,6],[7,7,54]]. The benchmark contained two mixed-opinion and 44 uncertain indicators. The final ten-review Jumia API retest preserved the corrected labels and the browser displayed the expected indicators. The TypeScript/Vite build, saved-session regression (including migration from the negation-only version) and microphone recording integration test all passed.

### Independent 300-review Jumia evaluation

A separate sample of 300 published Jumia Morocco verified-purchase review bodies was collected through allowed public routes and frozen before inference. It contains 100 positive, 100 neutral and 100 negative text labels, covering 106 products, eight retail categories and 179 review pages. A single AI assistant screened 579 distinct Arabic-script or recognizably Arabizi candidates and annotated sentiment independently of model predictions. Nine unclear or irrelevant entries were excluded. A deterministic product-diverse sample was selected by label. Exact normalized-text overlaps with the earlier Jumia sample and all available research CSV text columns were excluded. The reference labels have not been independently human-adjudicated, and a balanced sample does not estimate the natural class distribution.

| Configuration | Correct | Accuracy | Macro F1 | Neutral recall | Original benchmark parity |
|---|---:|---:|---:|---:|---:|
| Original 60/40 ensemble | 155/300 | 51.67% | 48.21% | 18.00% | 127/127 |
| Negation only | 155/300 | 51.67% | 48.21% | 18.00% | 127/127 |
| Full preprocessing | 155/300 | 51.67% | 48.21% | 18.00% | 127/127 |

None of the 300 texts matched the current narrow normalization rules, so zero inputs or predicted labels changed. The three modes reproduced the same Jumia confusion matrix [[62,12,26],[49,18,33],[16,9,75]], with negative, neutral and positive recall of 62%, 18% and 75%. The observed gain on this independent balanced convenience sample is 0 percentage points. The earlier targeted diagnostic improvements remain demonstrated, but a broad generalization improvement was not established by this study. Neutral and mixed feedback were the most challenging category under this text-annotation rubric.

Fresh offline inference covered all 300 new and 127 original reviews in each mode. All twelve research and runtime-copy checksums passed before and after, and the Week 5 benchmark remained 77.95% accuracy, 72.48% macro F1 and 55.56% neutral recall. No training, threshold adjustment or original dataset change was performed. The private data, source links, prediction scores, exact metrics, sample selection and report are stored under `../.week6-tools/jumia-eval/`. Reproduction command: `HF_HUB_OFFLINE=1 ../.venv-week6/bin/python ../.week6-tools/jumia-eval/evaluate.py`.

### Jumia error analysis and candidate linguistic improvements

The 300-review sample becomes a development/error-analysis set for this phase. Of its 145 original errors, 82 were neutral reviews. Manual error categorization assigned 41 to mixed or qualified opinions, 23 to moderate or acceptable judgments, and 18 to factual descriptions, improvement requests or pending evaluations. Original benchmark neutral examples mostly concern questions and factual statements. The real training split contains 85 neutral, 188 negative and 318 positive examples. This domain and annotation-rubric difference helps explain the difficulty of retail neutral opinions.

| Exploratory candidate | Accuracy | Macro F1 | Neutral recall | Original benchmark parity |
|---|---:|---:|---:|---:|
| Current preprocessing | 51.67% | 48.21% | 18% | 127/127 |
| Contextual token normalization | 52.67% | 49.06% | 18% | 127/127 |
| Moderate/acceptable neutral decision rule | 58.33% | 57.36% | 38% | 127/127 |
| Opposing contrast as neutral | 54.33% | 52.34% | 28% | 125/127 |
| Contextual normalization plus moderate-neutral rule | 59.33% | 58.31% | 38% | 127/127 |
| All candidates including contrast | 62.00% | 61.57% | 48% | 125/127 |

The benchmark-preserving combination rewrote nine Jumia inputs and recognized 24 moderate/acceptable opinions. It corrected 23 predictions, changed one incorrect label to another incorrect label, and introduced no new errors on the development sample. It preserved the original accuracy, macro F1 and neutral recall on fresh inference. The neutral rule is explicitly a classification decision, while contextual rewrites feed the trained ensemble. The contrast override changed reference rows 133 and 247 and is excluded from the benchmark-preserving candidate. The production dashboard retains its existing mixed-opinion and uncertainty indicators.

The previously unevaluated remainder of the collected annotation pool contained 270 reviews (247 positive, 16 negative and seven neutral). On that imbalanced check the candidate improved accuracy from 81.85% to 82.59% and macro F1 from 43.51% to 45.38%, correcting two negative reviews with no new errors. No moderate-neutral rules matched in that remainder, and neutral recall remained 0/7. A fresh, balanced, human-reviewed retail holdout is needed to validate the neutral gains. A separate domain-adapted LR revision is a reasonable subsequent training experiment after establishing the target rubric and collecting disjoint train/validation/test data. Preserve the original model artifacts and 60/40 configuration.

The candidate experiments and row-level analysis are local under `../.week6-tools/jumia-eval/` (`error_analysis_report.md`, `error_analysis.csv`, `error_candidates.py`, `error_candidate_metrics.json`, `error_remainder.py`). All original research and runtime artifact checksums passed. No model training, production code change, benchmark mutation or publication was performed.

### Fresh retail holdout and separate Logistic Regression adaptation

After the owner approved a separate training experiment, a new 300-review Jumia holdout was frozen before inference. It contains 100 examples per sentiment class, 168 product SKUs and 216 review-page URLs. Of 566 screened candidates, 558 were eligible for sampling. Exact normalized-text overlaps and product SKU overlaps with the preceding Jumia collection were excluded. The prior retail annotations were used for candidate development only. The text labels were assigned by a single assistant independently of inference and have not undergone human adjudication. Collection used allowed public review routes, with the last few reviews sourced from targeted public product searches to complete the class balance.

The separate retail LR was trained with the original mixed word/character TF-IDF architecture, C=4 and balanced class weights on the original 591 real and 300 V3 training examples plus 455 earlier retail review annotations. A frozen product-grouped split retained 115 retail annotations from 22 different products for development validation. The new standalone LR improved retail validation accuracy from 62.61% to 73.04%, macro F1 from 46.80% to 61.78% and neutral recall from 9.09% to 40.91%. The original LR and DarijaBERT model binaries were untouched. No new holdout row was used for training or rule tuning.

| Configuration | Fresh 300 accuracy | Fresh macro F1 | Fresh neutral recall | Week 5 accuracy | Week 5 macro F1 | Reference parity |
|---|---:|---:|---:|---:|---:|---:|
| Original 60/40 ensemble | 54.00% | 49.61% | 15% | 77.95% | 72.48% | 127/127 |
| Current preprocessing | 54.00% | 49.61% | 15% | 77.95% | 72.48% | 127/127 |
| Frozen improved preprocessing | 54.67% | 50.66% | 17% | 77.95% | 72.48% | 127/127 |
| Original LR alone | 52.33% | 46.77% | 10% | 74.02% | 67.33% | 108/127 |
| Retail-adapted LR alone | 66.33% | 64.10% | 36% | 70.08% | 62.60% | 107/127 |
| Fixed 60/40 with retail LR | 62.67% | 60.35% | 33% | 75.59% | 70.43% | 123/127 |
| Retail LR ensemble plus improved rules | 63.33% | 61.23% | 35% | 75.59% | 70.43% | 123/127 |

The independently frozen improved preprocessing candidate corrected three predictions and regressed one relative to the original ensemble on the new holdout, with zero benchmark-label changes. The retail-adapted LR was the highest-performing configuration on the fresh retail holdout. Direct replacement of the original ensemble component would reduce Week 5 benchmark accuracy and change four reference labels, so the production 60/40 version remains active and the retail LR is a separate research artifact. The original benchmark neutral recall is unchanged at 55.56%. All twelve protected artifacts passed SHA-256 verification before and after both training and inference.

The private experiment is stored under `../.week6-tools/jumia-holdout/`, including `jumia_300_fresh.csv`, `retail_lr.joblib`, `training_manifest.json`, `holdout_predictions.csv`, `holdout_metrics.json`, `frozen_rules.py`, `train_lr.py`, `evaluate.py`, and `report.md`. The retail LR SHA-256 is `8c77dd2d9c91be95edbac7e3e01088fa83cbb6033582857816c02457bc21a730`. The frozen sample SHA-256 is `3ba1aa40d4147610d0cd77f736f8442a0f644c4dce7ddcc161464b655942e5ac`. Reproduce inference using `HF_HUB_OFFLINE=1 ../.venv-week6/bin/python ../.week6-tools/jumia-holdout/evaluate.py`. No production model switch or publication occurred.

### Contextual negation regression fix

The diagnostic review “المنتج معجبنيش بزاف” was reproduced with the original active preprocessing (50.63% positive). A token-boundary normalization of known fused negated verbs preserves adjacent words and punctuation: “المنتج ما عجبنيش بزاف” scores 49.13% negative, 3.46% neutral, and 47.41% positive. The result remains uncertain under the dashboard's 50% leading-score criterion. The affirmative equivalent retains its positive prediction. The contextual revision runs only when full preprocessing is enabled, and can be disabled independently via NABRA_CONTEXTUAL_NEGATION=off. Its model version suffix triggers a saved-session migration that refreshes scores and invalidates cached explanations.

Fresh CPU inference was performed on all 127 benchmark rows and both previously frozen 300-review Jumia sets with the existing models, rescoring every input affected by the contextual change. The benchmark retained all 127 reference labels (99 correct, accuracy 77.95%, macro F1 72.48%, neutral recall 55.56%, confusion matrix [[35,3,3],[2,10,6],[7,7,54]]). The original Jumia development set retained 155/300 correct (51.67% accuracy, 48.21% F1, 18% neutral recall); the fresh retail holdout retained 162/300 (54.00%, 49.61%, 15%). Two benchmark input forms and one fresh retail input form changed; zero labels changed across these datasets. The diagnostic complaint and a spelling variant were corrected. These results demonstrate a targeted fix, with no measured aggregate retail gain. The retail annotations remain single-assistant labels. No models were trained. The frontend build and Docker image build passed, and all 12 protected research/runtime artifact checksums passed. The private evaluation script and result JSON are stored at ../.week6-tools/evaluate_context_negation.py and ../.week6-tools/context_negation_results.json.

The updated local Compose service became healthy. The expanded preprocessing regression passed (single/batch, CSV and word explanation), all 15 standalone negation cases passed, and the live Docker batch reproduced 127/127 reference labels in 39.12 s with unchanged metrics. The saved-session migration regression initially lacked jsdom after the temporary dependency directory was removed; restoring jsdom 24.1.3 from the local npm cache allowed the test to pass, including refreshed complaint sentiment, ID/draft retention and stale explanation removal.

### Retail vocabulary, moderate opinions and contrast detection

The owner requested three sequential inference improvements after reviewing a 30-item Jumia demo export. Complete quality assessments are normalized into equivalent Darija expressions (for example, “جودة رديئة جدا” becomes “الجودة خايبة بزاف”). Complete moderate assessments use the canonical “لا بأس به” input; both existing trained components produce the returned probabilities. The original review text remains visible. The rule is deliberately limited to complete assessments because rewriting individual sentiment words in a longer sentence can invert negation or mixed context. Contrast markers are expanded to include forms such as wlkn and ms; opposing independently classified clauses trigger the existing mixed-opinion indicator. The whole-review three-class prediction remains based on the probability blend.

Fresh CPU inference scored 914 unique normalized documents and clauses in 185.47 seconds across both 300-review Jumia samples and all 127 original benchmark rows. Stages were cumulative, and the same frozen annotations and unchanged models were used throughout. Each stage matched all 127 benchmark reference labels and retained the original accuracy (77.95%), macro F1 (72.48%), neutral recall (55.56%) and confusion matrix [[35,3,3],[2,10,6],[7,7,54]].

| Stage | Development accuracy | Development macro F1 | Development neutral recall | Fresh retail accuracy | Fresh retail macro F1 | Fresh retail neutral recall |
|---|---:|---:|---:|---:|---:|---:|
| Contextual negation (before) | 51.67% | 48.21% | 18% | 54.00% | 49.61% | 15% |
| Quality vocabulary | 51.67% | 48.21% | 18% | 55.00% | 50.49% | 15% |
| Moderate opinions | 57.00% | 55.66% | 34% | 56.67% | 53.06% | 20% |
| Expanded contrast | 57.00% | 55.66% | 34% | 56.67% | 53.06% | 20% |

Vocabulary corrected three fresh-retail predictions. Moderate assessment normalization corrected 16 development and five additional fresh-retail predictions; zero previously correct labels regressed. The expanded contrast detector increased mixed flags from 13 to 14 on development and 18 to 20 on fresh retail, while two original benchmark mixed flags remained unchanged. These are diagnostic indicators, not measured mixed-label accuracy. The 30-item demo subset increased from 9 to 14 correct (30.00% to 46.67%), with all five targeted example errors corrected. Since these examples informed rule design, the retail results now constitute observed regression/development scores rather than independent generalization estimates. Both 300-review annotation sets remain single-assistant labels.

No training took place. All twelve protected artifact checksums passed, and the local Docker and native frontend builds passed. The new active version suffix is -retail-rules-v1 and NABRA_RETAIL_RULES=off restores the contextual-negation revision. The private evaluation script and aggregate results are ../.week6-tools/evaluate_retail_rules.py and ../.week6-tools/retail_rules_results.json.

The rebuilt local Compose container became healthy. The expanded preprocessing regression passed (including the five corrected opinions, additional contrast forms, single/batch scores, CSV and explanations), the existing fifteen negation cases passed, and the browser-session regression verified migration from the previous contextual version using a previously misclassified retail review. The live Docker batch reproduced all 127 benchmark labels in 38.05 seconds, with 44 uncertain predictions and two mixed flags unchanged. The application remains available on localhost:8000.
