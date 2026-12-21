# Nabra HTTP API

The FastAPI service is served from the same origin as the compiled React UI. OpenAPI is available at `/docs` and `/openapi.json` while the service is running. Sentiment labels are `negative`, `neutral`, and `positive`. Scores are the model's three class probabilities in that order and sum to one within floating point tolerance.

## `GET /health`

Reports that the process and its selected models initialized successfully.

Response `200`:

```json
{
  "status": "ready",
  "model": "ensemble",
  "version": "week5-darijabert-v4-lr-v3-negation-v1-preprocessing-v1",
  "weights": {"darijabert_v4": 0.6, "logistic_v3": 0.4},
  "speech_model": "fihria"
}
```

`model` can be `baseline` when `NABRA_MODEL=baseline`. A successful response means model initialization completed; it does not independently probe every optional audio model file.

## `POST /predict`

Classifies one review. JSON body: `{"text": string}`. Text must contain nonblank content and have at most 2,000 characters.

Example request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"text":"منتوج زوين بزاف"}'
```

Example response `200`:

```json
{
  "text": "منتوج زوين بزاف",
  "sentiment": "positive",
  "scores": {"negative": 0.1539602427, "neutral": 0.0712896021, "positive": 0.7747501552}
}
```

The exact numeric values depend on the active preprocessing configuration. An explicit contrast can add `"mixed_sentiment": true` when the two clauses independently predict opposing positive and negative classes. Invalid or blank input returns `422`.

## `POST /batch`

Classifies 1–500 reviews in input order. JSON body: `{"reviews": [string, ...]}`. Every review must be nonblank and no longer than 2,000 characters. The response is an array of the same prediction objects as `/predict`.

Example request:

```bash
curl -X POST http://127.0.0.1:8000/batch \
  -H 'Content-Type: application/json' \
  -d '{"reviews":["منتوج زوين بزاف","ma3jebnich"]}'
```

Example response `200`:

```json
[
  {"text":"منتوج زوين بزاف","sentiment":"positive","scores":{"negative":0.15396,"neutral":0.07129,"positive":0.77475}},
  {"text":"ma3jebnich","sentiment":"negative","scores":{"negative":0.51885,"neutral":0.15856,"positive":0.32259}}
]
```

Invalid list size or review input returns `422`.

## `POST /explain`

Returns the main word-removal impacts for one review. JSON body and text limits match `/predict`. The service removes each of at most the first 60 whitespace-separated words in turn and reports the change in the winning class score. It returns up to six entries sorted by absolute change.

Example request: `{"text":"منتوج زوين بزاف"}`.

Example response `200`:

```json
[{"word":"زوين","change":0.18},{"word":"بزاف","change":0.07}]
```

Values above zero mean removing the word reduced support for the predicted class by that amount; values below zero mean its removal raised support. Numbers are illustrative because the exact output is model- and text-dependent. Invalid text returns `422`.

## `POST /import`

Accepts one multipart upload field named `file`. Supported inputs are UTF-8 CSV (comma or semicolon delimited) and XLSX. The header must contain one of `text`, `review`, `comment`, or `avis`. The file limit is 5 MB, expanded XLSX content is limited to 25 MB, and at most 500 nonblank reviews are analyzed. The response is the same ordered prediction array as `/batch`.

Example:

```bash
curl -X POST http://127.0.0.1:8000/import \
  -F 'file=@reviews.csv;type=text/csv'
```

Malformed files, missing review columns, or too many rows return `422`; uploads above 5 MB return `413`.

## `POST /transcribe`

Accepts a multipart upload field named `file`. FFmpeg decodes audio to mono 16 kHz and the selected local ASR model returns `{"text": string}`. Audio must be at most 10 MB and 30 seconds. The browser recording flow uses MediaRecorder and the same endpoint.

Example:

```bash
curl -X POST http://127.0.0.1:8000/transcribe \
  -F 'file=@review.webm;type=audio/webm'
```

Example response `200`: `{"text":"السلام عليكم"}`. Invalid audio, silent audio, or duration above 30 seconds returns `422`; missing FFmpeg or local ASR assets returns `503`. Transcription is optional and uses local files when provisioned. Check and edit its text before sentiment analysis.

## Model calculation

The active ensemble runs DarijaBERT and the original LR on the same normalized input. DarijaBERT uses the verified base encoder plus the saved V4 final transformer block and classification head; its logits are softmaxed. The fitted V3 LR returns `predict_proba`. Both arrays use class IDs `[0, 1, 2]`, validated at startup as negative, neutral, and positive. For each review and class, the service computes `0.60 * bert_probability + 0.40 * lr_probability`; `argmax` selects the returned sentiment. The blend is not a vote and does not average labels. The saved model artifacts are loaded once per process.
