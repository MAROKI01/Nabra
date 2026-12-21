"""Exercise the verified Darija preprocessing and mixed-opinion indicator."""

import argparse
from pathlib import Path
import sys

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.app.preprocessing import normalize_darija

parser = argparse.ArgumentParser()
parser.add_argument("--url", default="http://127.0.0.1:8000")
args = parser.parse_args()

assert normalize_darija("model XXX123") == "model XXX123"
assert normalize_darija("ماشي خايب") == "ماشي خايب"
assert normalize_darija("واعر") == "واعر"
assert normalize_darija("زوين 😡") == "زوين 😡"
assert normalize_darija("زوييييين") == "زوين"

expected = {
    "زوييييين": "positive",
    "المنتوج عيااانة": "negative",
    "مخدماش": "negative",
    "ماكاتخدمش": "negative",
    "مكيخدمش": "negative",
    "zwiiin": "positive",
    "makaykhdamch": "negative",
    "ناضي": "positive",
    "😊": "positive",
    "😡": "negative",
    "👍👍": "positive",
    "👎": "negative",
}
mixed = "منتوج زوين ولكن ماخدامش"
reviews = [*expected, mixed]
with httpx.Client(base_url=args.url, timeout=180) as client:
    assert client.get("/health").json()["version"].endswith("-preprocessing-v1")
    response = client.post("/batch", json={"reviews": reviews})
    response.raise_for_status()
    batch = response.json()
    assert [row["text"] for row in batch] == reviews
    assert all(row["sentiment"] == expected[row["text"]] for row in batch[:-1]), batch
    assert batch[-1]["mixed_sentiment"] is True
    assert all(not row.get("mixed_sentiment") for row in batch[:-1])
    for row in batch:
        single = client.post("/predict", json={"text": row["text"]})
        single.raise_for_status()
        prediction = single.json()
        assert prediction["sentiment"] == row["sentiment"]
        assert prediction.get("mixed_sentiment") == row.get("mixed_sentiment")
        assert abs(sum(prediction["scores"].values()) - 1) < 1e-5
        assert max(abs(prediction["scores"][label] - row["scores"][label]) for label in row["scores"]) < 1e-4

print("Preprocessing variants, mixed opinion, original text, scores and single/batch parity passed")
