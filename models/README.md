# Runtime models

Provision the following trained artifacts from the private research archive before building or starting the application.

- baseline/advanced.joblib
- ensemble/selected.pt
- ensemble/lr.joblib

These are copies of the original files in research/experiments/legacy and research/experiments/ensemble. The base model and tokenizer are mounted separately from ../.models/darijabert-mix, or the directory selected by NABRA_BASE_MODEL. The default Darija speech recognition uses ../.models/fihria-asr-0.6b and ../.models/llama-b13572. Provision them with python3.12 scripts/download_darija_asr.py. The alternative offline recognizer uses the separate ../.models/whisper-tiny directory. Run python3.12 scripts/download_whisper.py to provision and verify its pinned files, or override the Compose mount with NABRA_WHISPER_MODEL.

All model binaries are ignored by Git. See the root README for startup and verification.
