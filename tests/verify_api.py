"""Verify the Week 6 API against the immutable Week 5 evaluation records."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.metrics import confusion_matrix, f1_score

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from backend.app.main import app
from backend.app.features import labels

snapshot = root / "research/experiments/ensemble"
test = pd.read_csv(snapshot / "test.csv", keep_default_na=False)
reference = pd.read_csv(snapshot / "comparison.csv")
rows = test.merge(reference, on="row_id", validate="one_to_one",
                  suffixes=("", "_reference"))
assert len(rows) == len(test) == len(reference) == 127
assert np.array_equal(rows.label_id, rows.label_id_reference)

with TestClient(app) as client:
    health = client.get("/health").json()
    assert health["status"] == "ready"
    assert health["model"] == "ensemble"
    assert health["weights"] == {"darijabert_v4": .60, "logistic_v3": .40}

    response = client.post("/batch", json={"reviews": rows.text.tolist()})
    assert response.status_code == 200, response.status_code
    batch = response.json()
    assert [item["text"] for item in batch] == rows.text.tolist()
    predicted = np.array([labels.index(item["sentiment"]) for item in batch])
    mismatches = rows.loc[predicted != rows.Selected, "row_id"].tolist()
    assert not mismatches, f"Batch mismatch row IDs: {mismatches}"

    score_differences = []
    for item, row in zip(batch, rows.itertuples()):
        single = client.post("/predict", json={"text": row.text})
        assert single.status_code == 200, row.row_id
        result = single.json()
        assert result["sentiment"] == item["sentiment"], row.row_id
        assert result["text"] == row.text
        assert set(result["scores"]) == set(labels)
        difference = max(abs(result["scores"][label] - item["scores"][label]) for label in labels)
        score_differences.append(difference)
        assert np.isclose(sum(result["scores"].values()), 1)

    print("Maximum single/batch probability difference:", max(score_differences), flush=True)
    assert max(score_differences) <= 1e-4
    assert client.get("/").status_code == 200
    assert client.post("/predict", json={"text": " "}).status_code == 422
    example = client.post("/explain", json={"text": "زوين"})
    assert example.status_code == 200 and len(example.json()) == 1
    csv_response = client.post("/import", files={
        "file": ("reviews.csv", "text\nمنتوج زوين بزاف".encode())
    })
    assert csv_response.status_code == 200
    single = client.post("/predict", json={"text": "منتوج زوين بزاف"})
    assert csv_response.json() == [single.json()]
    assert client.post("/transcribe", files={"file": ("bad.wav", b"broken")}).status_code == 422

matrix = confusion_matrix(rows.label_id, predicted, labels=[0, 1, 2])
assert matrix.tolist() == [[35, 3, 3], [2, 10, 6], [7, 7, 54]]
print("Batch parity: 127/127; single parity: 127/127")
print("Accuracy:", (predicted == rows.label_id).mean())
print("Macro F1:", f1_score(rows.label_id, predicted, average="macro"))
print("Neutral recall:", matrix[1, 1] / matrix[1].sum())
print("Confusion matrix:", matrix.tolist())
print("API contract smoke checks passed")
