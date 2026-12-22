"""Runtime inference for the two preserved Nabra model families."""

import os
import re
from pathlib import Path
from threading import Lock

import joblib
import numpy as np

from .features import clean
from .preprocessing import normalize_darija, sentiment_vocabulary, moderate_opinion

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = ROOT / "models" / "ensemble"
BASE_REPO = "SI2M-Lab/DarijaBERT-mix"
BASE_REVISION = "68e4e7b88767fa9bc6ad5ce1c602c405ab3bfff7"
CLASS_IDS = [0, 1, 2]

# Canonical Darija equivalents for standalone complaints. Restrict the
# rewrite to complete expressions so negated criticism and mixed opinions
# retain their original context. Both classifiers receive the same text.
NEGATION_VARIANTS = {
    "ماخدامش": "ما كيخدمش",
    "مخدامش": "ما كيخدمش",
    "ماكيخدمش": "ما كيخدمش",
    "معجبنيش": "ما عجبنيش",
    "ماعجبنيش": "ما عجبنيش",
    "ماعجباتنيش": "ما عجبنيش",
    "makhdamch": "ma khdamch",
    "makhdamsh": "ma khdamch",
    "ma3jebnich": "ma 3jebnich",
    "ma3jbnich": "ma 3jebnich",
}


def normalize_negation(text):
    phrase = re.sub(r"\s+", "", clean(text).strip(".!?؟،؛… "))
    return NEGATION_VARIANTS.get(phrase, text)


CONTEXTUAL_NEGATION_VARIANTS = {
    **NEGATION_VARIANTS,
    "ماعجباتنيش": "ما عجباتنيش",
    "معجباتنيش": "ما عجباتنيش",
    "مكيخدمش": "ما كيخدمش",
    "مخدماش": "ما كتخدمش",
    "ماخدماش": "ما كتخدمش",
    "ماكاتخدمش": "ما كتخدمش",
    "مكاتخدمش": "ما كتخدمش",
    "ma3jbnish": "ma 3jebnich",
}
CONTEXTUAL_NEGATION = re.compile(
    r"(?<!\w)(?:" + "|".join(map(re.escape, CONTEXTUAL_NEGATION_VARIANTS)) + r")(?!\w)",
    re.IGNORECASE,
)


def normalize_contextual_negation(text):
    """Separate fused, known negated verbs while retaining surrounding words."""
    def replace(match):
        if re.search(r"(?<!\w)(?:ما|ma)\s+$", text[:match.start()], re.I):
            return match.group()
        return CONTEXTUAL_NEGATION_VARIANTS[match.group().lower()]

    return CONTEXTUAL_NEGATION.sub(replace, text)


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
        negation_mode = os.getenv("NABRA_NEGATION", "on").lower()
        if negation_mode not in ("on", "off"):
            raise ValueError("NABRA_NEGATION must be on or off")
        self.normalize_negations = negation_mode == "on"
        preprocessing_mode = os.getenv("NABRA_PREPROCESSING", "on").lower()
        if preprocessing_mode not in ("on", "off"):
            raise ValueError("NABRA_PREPROCESSING must be on or off")
        self.preprocessing_enabled = self.normalize_negations and preprocessing_mode == "on"
        contextual_mode = os.getenv("NABRA_CONTEXTUAL_NEGATION", "on").lower()
        if contextual_mode not in ("on", "off"):
            raise ValueError("NABRA_CONTEXTUAL_NEGATION must be on or off")
        self.contextual_negation_enabled = self.preprocessing_enabled and contextual_mode == "on"
        retail_mode = os.getenv("NABRA_RETAIL_RULES", "on").lower()
        if retail_mode not in ("on", "off"):
            raise ValueError("NABRA_RETAIL_RULES must be on or off")
        self.retail_rules_enabled = self.contextual_negation_enabled and retail_mode == "on"
        if self.normalize_negations:
            self.version += "-negation-v1"
        if self.preprocessing_enabled:
            self.version += "-preprocessing-v1"
        if self.contextual_negation_enabled:
            self.version += "-contextual-negation-v1"
        if self.retail_rules_enabled:
            self.version += "-retail-rules-v1"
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
        if self.preprocessing_enabled:
            texts = [normalize_darija(text) for text in texts]
        if self.normalize_negations:
            texts = [normalize_negation(text) for text in texts]
        if self.contextual_negation_enabled:
            texts = [normalize_contextual_negation(text) for text in texts]
        if self.retail_rules_enabled:
            texts = [moderate_opinion(sentiment_vocabulary(text)) for text in texts]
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
