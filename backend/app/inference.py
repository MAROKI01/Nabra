"""Runtime inference for the two preserved Nabra model families."""

import os
from pathlib import Path
from threading import Lock

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = ROOT / "models" / "ensemble"
BASE_REPO = "SI2M-Lab/DarijaBERT-mix"
BASE_REVISION = "68e4e7b88767fa9bc6ad5ce1c602c405ab3bfff7"
CLASS_IDS = [0, 1, 2]


def check_class_order(model):
    if list(model.classes_) != CLASS_IDS:
        raise RuntimeError("Unexpected sentiment class order in model artifact")


class Baseline:
    mode = "baseline"
    version = "advanced-mac-normalized"
    weights = {"MAC": 0.5, "normalized": 0.5}

    def __init__(self):
        self.models, self.blend_weights = joblib.load(ROOT / "models" / "baseline" / "advanced.joblib")
        for model in self.models:
            check_class_order(model)

    def probabilities(self, texts):
        return sum(
            weight * model.predict_proba(texts)
            for model, weight in zip(self.models, self.blend_weights)
        )


class Ensemble:
    mode = "ensemble"
    version = "week5-darijabert-v4-lr-v3"
    weights = {"darijabert_v4": 0.60, "logistic_v3": 0.40}

    def __init__(self):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        torch.set_num_threads(1)
        self.batch_size = int(os.getenv("INFERENCE_BATCH_SIZE", "32"))
        if not 1 <= self.batch_size <= 32:
            raise ValueError("INFERENCE_BATCH_SIZE must be between 1 and 32")

        local_base = ROOT.parent / ".models" / "darijabert-mix"
        base = os.getenv("BASE_MODEL") or (
            str(local_base) if local_base.is_dir() else BASE_REPO
        )
        options = {"revision": BASE_REVISION} if base == BASE_REPO else {}
        self.tokenizer = AutoTokenizer.from_pretrained(
            base, do_lower_case=False, **options
        )
        self.encoder = AutoModel.from_pretrained(base, **options)
        self.head = torch.nn.Linear(768, 3)
        state = torch.load(
            SNAPSHOT / "selected.pt", map_location="cpu", weights_only=True
        )
        self.encoder.encoder.layer[-1].load_state_dict(state["block"])
        self.head.load_state_dict(state["head"])
        self.encoder.eval()
        self.head.eval()

        # Both historical joblib files reference root-level features.clean.
        # The two saved features.py implementations match.
        self.lr = joblib.load(SNAPSHOT / "lr.joblib")
        check_class_order(self.lr)
        self.lock = Lock()

    def probabilities(self, texts):
        chunks = []
        # Serialize transformer calls to bound concurrent CPU and memory usage.
        with self.lock, self.torch.inference_mode():
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start:start + self.batch_size]
                tokens = self.tokenizer(
                    batch, padding=True, truncation=True, max_length=96,
                    return_tensors="pt",
                )
                mask = tokens.attention_mask.unsqueeze(-1)
                hidden = self.encoder(**tokens).last_hidden_state
                pooled = (hidden * mask).sum(1) / mask.sum(1)
                bert_scores = self.head(pooled).softmax(-1).numpy()
                lr_scores = self.lr.predict_proba(batch)
                chunks.append(0.60 * bert_scores + 0.40 * lr_scores)
        return np.vstack(chunks)


def load_predictor():
    mode = os.getenv("NABRA_MODEL", "ensemble").lower()
    if mode not in ("ensemble", "baseline"):
        raise ValueError("NABRA_MODEL must be ensemble or baseline")
    try:
        return Ensemble() if mode == "ensemble" else Baseline()
    except Exception as error:
        raise RuntimeError(f"Failed to initialize Nabra model '{mode}'") from error
