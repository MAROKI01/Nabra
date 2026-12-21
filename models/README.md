# Runtime models

Provision the following trained artifacts from the private research archive before building or starting the application.

- baseline/advanced.joblib
- ensemble/selected.pt
- ensemble/lr.joblib

These are copies of the original files in research/experiments/legacy and research/experiments/ensemble. The base model and tokenizer are mounted separately from ../.models/darijabert-mix, or the directory selected by NABRA_BASE_MODEL.

All model binaries are ignored by Git. See the root README for startup and verification.
