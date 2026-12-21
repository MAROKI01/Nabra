# Nabra Week 6 deliverables report

**Project:** Moroccan Darija customer sentiment analysis  
**Scope:** Local application integration, API, UI, testing, and deployment documentation  
**Deployment status:** Verified locally; not published or hosted

## 1. Functional NLP application

Nabra accepts Arabic-script Darija, Arabizi, and mixed-language review text. The FastAPI application initializes the selected classifier once at process startup and returns one of `negative`, `neutral`, or `positive`, with a score for each class. The default model is the preserved Week 5 ensemble. `NABRA_MODEL=baseline` keeps the earlier classical model available. Missing required ensemble artifacts cause startup failure instead of silent fallback.

The runtime also preserves the review dashboard, individual and batch analysis, score display, satisfaction index, search/filter, CSV export, CSV/XLSX import, word-removal explanations, session persistence in browser storage, audio upload, and browser voice recording. The frontend has responsive layouts and shows the model version and 60/40 blend. API parity and the active app were checked against the actual local service.

## 2. Integrated NLP pipeline

The active classifier uses the local `SI2M-Lab/DarijaBERT-mix` base at pinned revision `68e4e7b88767fa9bc6ad5ce1c602c405ab3bfff7`, the preserved V4 final transformer block and head (`models/ensemble/selected.pt`), and the preserved fitted V3 Logistic Regression pipeline (`models/ensemble/lr.joblib`). The project validates the class order `[0, 1, 2]` as negative, neutral, positive.

For a normalized review, DarijaBERT tokenizes with lowercasing disabled and truncation at 96 tokens. Its final hidden states use masked mean pooling, then the saved classification head produces logits and a softmax probability vector. The LR produces `predict_proba` on the same normalized text. For each class, Nabra computes:

```text
ensemble_probability = 0.60 × DarijaBERT_probability + 0.40 × LR_probability
```

The predicted sentiment is the class with the highest blended probability. This is a probability blend, not a majority vote. Current bounded Darija normalization runs before both components, with explicit environment switches to reproduce original Week 5 preprocessing. It does not alter the saved model weights.

The separate retail-adapted LR artifact from the later Jumia experiment is research-only and is not loaded by the application. Substituting it into the ensemble reduced the Week 5 reference score and changed four reference labels. Its artifacts and row-level data remain outside the repository.

## 3. API endpoints

The implemented routes are `GET /health`, `POST /predict`, `POST /batch`, `POST /explain`, `POST /import`, and `POST /transcribe`. Request fields, limits, response shapes, examples, and error behavior are documented in [API.md](API.md). Interactive OpenAPI documentation is served at `/docs`. The route list was inspected from the actual FastAPI application.

## 4. User interface

The compiled React UI is served by the FastAPI process. The live Docker dashboard at `http://127.0.0.1:8000/` was opened in the browser. The visible interface reported the active Week 5 version and 60% DarijaBERT / 40% Logistic Regression, and included the review editor, import and recording controls, satisfaction summary, sentiment filters, export, and saved reviews. Existing review content was already present in browser-local storage. No screenshot was added to this report; the check was a live browser inspection of the running local application.

## 5. Testing report

The checks below were rerun locally in Ubuntu WSL with the `.venv-week6` environment and separately supplied model artifacts.

| Check | Actual result |
|---|---|
| Python dependency consistency (`pip check`) | Passed; no broken requirements |
| Fresh Week 5 component and ensemble inference | Passed; BERT, LR, and ensemble each matched 127/127 saved reference labels |
| Ensemble benchmark | 99/127 correct; accuracy 77.9528%; macro F1 72.4758%; neutral recall 55.5556% (10/18) |
| Confusion matrix, true rows / predicted columns in negative-neutral-positive order | `[[35,3,3],[2,10,6],[7,7,54]]` |
| API regression | `/health`, `/predict`, `/batch`, `/explain`, `/import`, input validation, response scores, and single/batch parity passed; 127/127 labels matched in both prediction routes |
| Maximum single-versus-batch score difference | `0.0000469685`; same predicted labels |
| Darija negation and preprocessing checks | Passed; 15 negation variants plus preprocessing, mixed-opinion, original text, scores, and single/batch parity |
| Preserved baseline | Passed the legacy prediction regression and HTTP smoke checks; measured median 9.05 ms and p95 10.47 ms for the legacy baseline test's individual requests in this run |
| Frontend | Strict TypeScript check and Vite production build passed; 1,578 modules transformed |
| Docker service | Running and healthy as `nabra-week6:local`, bound to `127.0.0.1:8000` |
| Protected research/runtime artifacts | All 12 checksums in the local reorganized manifest passed |
| UI | Live local dashboard inspected in browser with active ensemble and existing review features visible |

The 127-review benchmark is exploratory because the Week 5 test set was reused during development. A separate fresh, balanced 300-review Jumia sample and a separately trained retail LR were evaluated in the later approved experiment. Its annotations were made by one assistant and were not independently adjudicated. On that holdout the original ensemble scored 54.00% accuracy, 49.61% macro F1, and 15% neutral recall; the separate LR scored 66.33%, 64.10%, and 36%. The model was not swapped into the app because it changed four Week 5 predictions and lowered Week 5 accuracy to 75.59% in a fixed 60/40 blend. These retail figures are supplemental research results, not the original benchmark or a validated production improvement. See `docs/STATUS.md` for detailed evidence and limitations.

Audio support exists, and previous documented Phase 6 tests exercised six audio formats and recording integration with the locally provisioned fihrIA assets. The current verification pass checked malformed/silent audio rejection through API regressions, but did not repeat successful speech inference. Do not infer that audio works on a fresh checkout without the separately supplied ASR models. Existing test runs emit a Starlette/httpx `TestClient` deprecation warning; checks pass, but the warning remains.

## 6. Deployment documentation

The complete local setup, asset prerequisites, native and Docker commands, ports, environment variables, offline behavior, and verification commands are in [DEPLOYMENT.md](DEPLOYMENT.md). The service is verified for local CPU deployment only. No hosted deployment, public endpoint, or publication was performed.

## Reproduction

Follow the local environment and verification commands in [DEPLOYMENT.md](DEPLOYMENT.md). Run checks from the `Nabra` application root. The model binaries, base encoder, Jumia evaluation artifacts, and checksum manifest are supplied separately and are not included in the source repository.
