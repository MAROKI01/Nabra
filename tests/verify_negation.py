"""Exercise standalone negation handling through the running API."""
import argparse
import csv
import io

import httpx


parser = argparse.ArgumentParser()
parser.add_argument("--url", default="http://127.0.0.1:8000")
args = parser.parse_args()

complaints = [
    "ماخدامش", "ما خدامش", "مخدامش", "ماكيخدمش", "ما كيخدمش",
    "معجبنيش", "ما عجبنيش", "ماعجباتنيش", "ما عجباتنيش",
    "makhdamch", "ma khdamch", "makhdamsh", "ma3jebnich", "ma3jbnich",
    "ماخدامش!",
]
with httpx.Client(base_url=args.url, timeout=180) as client:
    health = client.get("/health").json()
    assert "-negation-v1" in health["version"]
    response = client.post("/batch", json={"reviews": complaints})
    response.raise_for_status()
    batch = response.json()
    assert [row["text"] for row in batch] == complaints
    assert all(row["sentiment"] == "negative" for row in batch), batch
    for row in batch:
        response = client.post("/predict", json={"text": row["text"]})
        response.raise_for_status()
        single = response.json()
        assert single["sentiment"] == row["sentiment"]
        assert abs(sum(single["scores"].values()) - 1) < 1e-5
        assert max(abs(single["scores"][key] - row["scores"][key]) for key in row["scores"]) <= 1e-4

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["text"])
    writer.writerows([[text] for text in complaints])
    response = client.post("/import", files={"file": ("reviews.csv", buf.getvalue().encode())})
    response.raise_for_status()
    assert [row["sentiment"] for row in response.json()] == ["negative"] * len(complaints)
    explanation = client.post("/explain", json={"text": complaints[0]})
    explanation.raise_for_status()
    assert explanation.json()[0]["word"] == complaints[0]

print(f"{len(complaints)} standalone negation variants passed batch, single and CSV checks; explanation passed")
