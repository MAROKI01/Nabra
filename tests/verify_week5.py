"""Reproduce the saved Week 5 predictions with fresh, read-only inference."""
import json
import os
from pathlib import Path
import sys
import time
import resource

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

snapshot = Path(__file__).resolve().parents[1] / "research/experiments/ensemble"
os.chdir(snapshot)
sys.path.insert(0, str(snapshot))
start = time.perf_counter()
from bert import predict

lr = joblib.load("lr.joblib")
assert list(lr.classes_) == [0, 1, 2]
assert float(Path("weight.txt").read_text()) == 0.60
startup = time.perf_counter() - start

test = pd.read_csv("test.csv", keep_default_na=False)
reference = pd.read_csv("comparison.csv")
assert len(test) == len(reference) == 127
joined = test.merge(reference, on="row_id", validate="one_to_one", suffixes=("", "_reference"))
assert len(joined) == 127
assert np.array_equal(joined.label_id, joined.label_id_reference)
texts = joined.text.tolist()
start = time.perf_counter()
bert_scores = np.vstack([predict(texts[i:i+32]) for i in range(0, len(texts), 32)])
lr_scores = lr.predict_proba(texts)
elapsed = time.perf_counter() - start
scores = 0.60 * bert_scores + 0.40 * lr_scores
assert np.isfinite(scores).all() and np.allclose(scores.sum(axis=1), 1)
predicted = scores.argmax(axis=1)
matrix = confusion_matrix(joined.label_id, predicted, labels=[0, 1, 2])
matches = predicted == joined.Selected.to_numpy()
report = {
    "reference_matches": int(matches.sum()),
    "bert_reference_matches": int((bert_scores.argmax(1) == joined["DarijaBERT V4"]).sum()),
    "lr_reference_matches": int((lr_scores.argmax(1) == joined["LR V3"]).sum()),
    "mismatch_row_ids": joined.loc[~matches, "row_id"].tolist(),
    "correct": int((predicted == joined.label_id).sum()),
    "accuracy": float((predicted == joined.label_id).mean()),
    "macro_f1": f1_score(joined.label_id, predicted, average="macro"),
    "neutral_recall": float(matrix[1, 1] / matrix[1].sum()),
    "confusion_matrix": matrix.tolist(),
    "model_load_seconds": startup,
    "all_127_inference_seconds": elapsed,
    "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
}
print(json.dumps(report, indent=2))
assert matches.all()
assert matrix.tolist() == [[35, 3, 3], [2, 10, 6], [7, 7, 54]]
