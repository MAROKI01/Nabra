"""Exercise the verified Darija preprocessing and mixed-opinion indicator."""

import argparse
from pathlib import Path
import sys

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.app.preprocessing import normalize_darija, sentiment_vocabulary, moderate_opinion, contrast_clauses
from backend.app.inference import normalize_contextual_negation

parser = argparse.ArgumentParser()
parser.add_argument("--url", default="http://127.0.0.1:8000")
args = parser.parse_args()

assert normalize_darija("model XXX123") == "model XXX123"
assert normalize_darija("ماشي خايب") == "ماشي خايب"
assert normalize_darija("واعر") == "واعر"
assert normalize_darija("زوين 😡") == "زوين 😡"
assert normalize_darija("زوييييين") == "زوين"
assert normalize_contextual_negation("المنتج معجبنيش بزاف") == "المنتج ما عجبنيش بزاف"
assert normalize_contextual_negation("المنتج ما عجبنيش بزاف") == "المنتج ما عجبنيش بزاف"
assert normalize_contextual_negation("ما معجبنيش") == "ما معجبنيش"
assert normalize_contextual_negation("ماشي خايب") == "ماشي خايب"
assert normalize_contextual_negation("produit ma3jebnich bzaf") == "produit ma 3jebnich bzaf"
assert normalize_contextual_negation("abcma3jebnich123") == "abcma3jebnich123"
assert sentiment_vocabulary("ماشي جودة رديئة جدا") == "ماشي جودة رديئة جدا"
assert moderate_opinion("عادي ولكن خايب") == "عادي ولكن خايب"
assert contrast_clauses("منتوج زوين wlkn ماخدامش", extended=True) == ("منتوج زوين", "ماخدامش")
assert contrast_clauses("منتوج زوين ms ماخدامش", extended=True) == ("منتوج زوين", "ماخدامش")
assert contrast_clauses("منتوج زوين 10ms", extended=True) is None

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
    "المنتج معجبنيش بزاف": "negative",
    "المنتج ماعجبنيش بزاف": "negative",
    "المنتج عجبني بزاف": "positive",
    "produit ma3jebnich bzaf": "negative",
    "جودة رديئة جدا": "negative",
    "دون المستوى": "negative",
    "منتج جيد دو جودة عالية": "positive",
    "Moyen متوسط الجودة": "neutral",
    "عطر عادي جدا": "neutral",
}
mixed = "منتوج زوين ولكن ماخدامش"
mixed_reviews = [mixed, "منتوج زوين wlkn ماخدامش", "منتوج زوين ms ماخدامش"]
reviews = [*expected, *mixed_reviews]
with httpx.Client(base_url=args.url, timeout=180) as client:
    assert client.get("/health").json()["version"].endswith("-retail-rules-v1")
    response = client.post("/batch", json={"reviews": reviews})
    response.raise_for_status()
    batch = response.json()
    assert [row["text"] for row in batch] == reviews
    assert all(row["sentiment"] == expected[row["text"]] for row in batch[:len(expected)]), batch
    assert all(row.get("mixed_sentiment") for row in batch[len(expected):])
    assert all(not row.get("mixed_sentiment") for row in batch[:len(expected)])
    for row in batch:
        single = client.post("/predict", json={"text": row["text"]})
        single.raise_for_status()
        prediction = single.json()
        assert prediction["sentiment"] == row["sentiment"]
        assert prediction.get("mixed_sentiment") == row.get("mixed_sentiment")
        assert abs(sum(prediction["scores"].values()) - 1) < 1e-5
        assert max(abs(prediction["scores"][label] - row["scores"][label]) for label in row["scores"]) < 1e-4

    complaint = "المنتج معجبنيش بزاف"
    imported = client.post("/import", files={"file": ("review.csv", f"text\n{complaint}".encode())})
    imported.raise_for_status()
    assert imported.json()[0]["sentiment"] == "negative"
    explanation = client.post("/explain", json={"text": complaint})
    explanation.raise_for_status()
    assert {item["word"] for item in explanation.json()} == set(complaint.split())

print("Preprocessing variants, mixed opinion, original text, scores and single/batch parity passed")
