"""Verify the running container against the saved research labels over HTTP."""
import argparse
from pathlib import Path
import re
import time

import httpx
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

parser = argparse.ArgumentParser()
parser.add_argument("--url", default="http://127.0.0.1:8000")
parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "research/experiments/ensemble")
parser.add_argument("--batch-only", action="store_true")
args = parser.parse_args()
labels = ["negative", "neutral", "positive"]
test = pd.read_csv(args.data / "test.csv", keep_default_na=False)
ref = pd.read_csv(args.data / "comparison.csv")
rows = test.merge(ref, on="row_id", validate="one_to_one", suffixes=("", "_reference"))
assert len(rows) == len(test) == len(ref) == 127
assert np.array_equal(rows.label_id, rows.label_id_reference)

with httpx.Client(base_url=args.url, timeout=180) as client:
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["model"] == "ensemble"
    assert health.json()["weights"] == {"darijabert_v4": 0.60, "logistic_v3": 0.40}
    page = client.get("/")
    assert page.status_code == 200
    assets = re.findall(r'(?:src|href)="(/assets/[^"]+)"', page.text)
    assert all(any(path.endswith(ext) for path in assets) for ext in (".css", ".js"))
    assert all(client.get(path).status_code == 200 for path in assets)
    start = time.perf_counter()
    response = client.post("/batch", json={"reviews": rows.text.tolist()})
    response.raise_for_status()
    batch = response.json()
    assert [item["text"] for item in batch] == rows.text.tolist()
    predicted = np.array([labels.index(item["sentiment"]) for item in batch])
    assert np.array_equal(predicted, rows.Selected), rows.loc[predicted != rows.Selected, "row_id"].tolist()
    print(f"Batch parity 127/127 in {time.perf_counter()-start:.2f}s", flush=True)
    print("Mixed opinions:", sum(bool(item.get("mixed_sentiment")) for item in batch),
          "Uncertain (leading score < 50%):", sum(max(item["scores"].values()) < 0.5 for item in batch), flush=True)
    if not args.batch_only:
        max_difference = 0
        for row in batch:
            response = client.post("/predict", json={"text": row["text"]})
            response.raise_for_status()
            single = response.json()
            assert single["sentiment"] == row["sentiment"]
            assert single["text"] == row["text"]
            assert single.get("mixed_sentiment") == row.get("mixed_sentiment")
            assert np.isclose(sum(single["scores"].values()), 1)
            max_difference = max(max_difference, max(abs(single["scores"][k]-row["scores"][k]) for k in labels))
        assert max_difference <= 1e-4
        print(f"Single parity 127/127, score delta {max_difference:.8f}", flush=True)
    assert client.post("/predict", json={"text": " "}).status_code == 422
    assert client.post("/explain", json={"text": "زوين"}).status_code == 200
    assert client.post("/import", files={"file": ("review.csv", "text\nمنتوج زوين بزاف".encode())}).status_code == 200
    assert client.post("/transcribe", files={"file": ("bad.wav", b"broken")}).status_code == 422

matrix = confusion_matrix(rows.label_id, predicted, labels=[0, 1, 2])
assert matrix.tolist() == [[35, 3, 3], [2, 10, 6], [7, 7, 54]]
print("Accuracy", (predicted == rows.label_id).mean())
print("Macro F1", f1_score(rows.label_id, predicted, average="macro"))
print("Neutral recall", matrix[1, 1]/matrix[1].sum())
print("Confusion matrix", matrix.tolist())
print("HTTP checks passed")
