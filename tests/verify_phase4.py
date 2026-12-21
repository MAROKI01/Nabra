"""Phase 4 local HTTP integration and CPU benchmark (no research writes)."""
import concurrent.futures
import csv
import io
import json
import math
import os
import re
from pathlib import Path
import subprocess
import sys
import time
import wave

import httpx
import numpy as np
import pandas as pd
from openpyxl import Workbook
from sklearn.metrics import confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
PORT = 18764
URL = f"http://127.0.0.1:{PORT}"
LABELS = ["negative", "neutral", "positive"]
SAMPLES = ["منتوج زوين بزاف", "ma3jebnich", "service زوين mais livraison bti2a",
           "شحال الثمن", "livraison bti2a", "مزيان ولكن غالي"]
report = {"checks": [], "latency_ms": {}, "memory_mib": {}}


def check(name, condition):
    assert condition, name
    report["checks"].append(name)


def process_memory(pid):
    with open(f"/proc/{pid}/status") as file:
        return {line.split(":")[0]: round(int(line.split()[1]) / 1024, 2)
                for line in file if line.startswith(("VmRSS:", "VmHWM:"))}


def request(client, endpoint, payload=None, files=None, code=200):
    response = client.post(endpoint, json=payload, files=files)
    assert response.status_code == code, (endpoint, response.status_code, code)
    return response.json()


def audio(seconds, audible=False):
    buffer = io.BytesIO()
    samples = np.zeros(int(seconds * 16000), dtype="<i2")
    if audible:
        samples = (3000 * np.sin(2 * math.pi * 440 * np.arange(len(samples)) / 16000)).astype("<i2")
    with wave.open(buffer, "wb") as output:
        output.setparams((1, 2, 16000, 0, "NONE", ""))
        output.writeframes(samples.tobytes())
    return buffer.getvalue()


def valid_prediction(row, text):
    assert row["text"] == text
    assert set(row["scores"]) == set(LABELS)
    values = list(row["scores"].values())
    assert np.isfinite(values).all() and min(values) >= 0 and max(values) <= 1
    assert abs(sum(values) - 1) < 1e-6
    assert row["sentiment"] == max(row["scores"], key=row["scores"].get)


def timed(client, endpoint, payload):
    start = time.perf_counter()
    output = request(client, endpoint, payload)
    return output, (time.perf_counter() - start) * 1000


def main(client, pid):
    check("health reports final weights", client.get("/health").json()["weights"] ==
          {"darijabert_v4": .60, "logistic_v3": .40})
    page = client.get("/")
    assets = re.findall(r'(?:src|href)="(/assets/[^"]+)"', page.text)
    check("frontend HTML and JS/CSS assets", page.status_code == 200
          and all(any(path.endswith(ext) for path in assets) for ext in (".css", ".js"))
          and all(client.get(path).status_code == 200 for path in assets))
    check("OpenAPI and documented endpoints", set(("/health", "/predict", "/batch", "/import",
          "/explain", "/transcribe")).issubset(client.get("/openapi.json").json()["paths"]))

    batch = request(client, "/batch", {"reviews": SAMPLES})
    check("multilingual batch order", [row["text"] for row in batch] == SAMPLES)
    for text, row in zip(SAMPLES, batch):
        valid_prediction(row, text)
        single = request(client, "/predict", {"text": text})
        valid_prediction(single, text)
        assert single["sentiment"] == row["sentiment"]
    check("multilingual Arabic, Arabizi, code-switching, mixed and neutral-style inputs", True)
    report["sample_sentiments"] = [row["sentiment"] for row in batch]

    for payload in [{"text": ""}, {"text": " "}, {"text": "https://example.com"},
                    {"text": "a"*2001}, {"text": None}, {"text": 12}, {}, {"wrong": "x"}]:
        request(client, "/predict", payload, code=422)
    check("eight invalid single inputs", True)
    for payload in [{"reviews": []}, {"reviews": ["ok", " "]}, {"reviews": ["a"*2001]},
                    {"reviews": ["ok"]*501}, {"reviews": [None]}, {"reviews": "wrong"}, {}]:
        request(client, "/batch", payload, code=422)
    check("seven invalid batch inputs", True)
    longest = "زوين " * 400
    valid_prediction(request(client, "/predict", {"text": longest}), longest)
    check("2000-character boundary accepted (96-token truncation)", True)

    for delimiter in [",", ";"]:
        buffer = io.StringIO()
        writer = csv.writer(buffer, delimiter=delimiter)
        writer.writerow(["id", "review"])
        writer.writerows(enumerate(SAMPLES))
        rows = request(client, "/import", files={"file": ("reviews.csv", buffer.getvalue().encode("utf-8-sig"))})
        assert [row["text"] for row in rows] == SAMPLES
        assert [row["sentiment"] for row in rows] == report["sample_sentiments"]
    check("CSV BOM, comma and semicolon imports", True)
    book = Workbook()
    book.active.append(["review"])
    for text in SAMPLES:
        book.active.append([text])
    book.active.append([None])
    buffer = io.BytesIO()
    book.save(buffer)
    rows = request(client, "/import", files={"file": ("reviews.xlsx", buffer.getvalue())})
    check("XLSX import, empty row handling and order", [row["text"] for row in rows] == SAMPLES)
    for filename, data in [("invalid.csv", b"unknown\nreview"), ("empty.csv", b"text\n"),
                           ("invalid.csv", b"\xff\xfe"), ("invalid.xlsx", b"invalid"),
                           ("many.csv", b"text\n" + b"ok\n"*501)]:
        request(client, "/import", files={"file": (filename, data)}, code=422)
    request(client, "/import", files={"file": ("large.csv", b"x"*5000001)}, code=413)
    check("malformed/empty/over-limit imports and 5 MB limit", True)

    for text in ["زوين", SAMPLES[2], " ".join(["زوين"]*70)]:
        result, latency = timed(client, "/explain", {"text": text})
        assert len(result) == min(6, len(text.split()))
        assert all(set(row) == {"word", "change"} and math.isfinite(row["change"]) for row in result)
        assert [abs(row["change"]) for row in result] == sorted([abs(row["change"]) for row in result], reverse=True)
        report["latency_ms"][f"explain_{len(text.split())}_words"] = round(latency, 2)
    request(client, "/explain", {"text": " "}, code=422)
    check("single-word, mixed and >60-word explanations, sorted top six", True)

    for name, data, code in [("bad.wav", b"broken", 422), ("silence.wav", audio(1), 422),
                             ("long.wav", audio(31, True), 422), ("large.wav", b"x"*10000001, 413)]:
        request(client, "/transcribe", files={"file": (name, data)}, code=code)
    check("audio malformed, silence, >30 s and 10 MB limits", True)
    audible = client.post("/transcribe", files={"file": ("tone.wav", audio(1, True))})
    report["audio_optional_status"] = audible.status_code
    report["audio_optional_response"] = audible.json()
    assert audible.status_code in (200, 503)
    check("audible audio decoding and optional model availability response", True)

    # Warm up, then measure 30 sequential single-review HTTP calls.
    for text in SAMPLES:
        request(client, "/predict", {"text": text})
    report["memory_mib"]["warm"] = process_memory(pid)
    durations = []
    for i in range(30):
        _, latency = timed(client, "/predict", {"text": SAMPLES[i % len(SAMPLES)]})
        durations.append(latency)
    report["latency_ms"]["single_30"] = {key: round(float(value), 2) for key, value in
        zip(("median", "p95", "min", "max"), [np.median(durations), np.percentile(durations,95), min(durations), max(durations)])}

    for size in (1, 8, 32, 100, 500):
        texts = [SAMPLES[i % len(SAMPLES)] for i in range(size)]
        rows, latency = timed(client, "/batch", {"reviews": texts})
        assert [row["text"] for row in rows] == texts
        assert [row["sentiment"] for row in rows] == [report["sample_sentiments"][i % len(SAMPLES)] for i in range(size)]
        report["latency_ms"][f"batch_{size}"] = round(latency, 2)
        report["memory_mib"][f"after_batch_{size}"] = process_memory(pid)
        print(f"Batch {size}: {latency:.1f} ms", flush=True)
    check("all batch sizes including maximum 500, ordered and label-consistent", True)

    start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda text: request(client, "/predict", {"text": text}), SAMPLES[:4]))
    check("four concurrent requests", [row["sentiment"] for row in results] == report["sample_sentiments"][:4])
    report["latency_ms"]["concurrent_4_total"] = round((time.perf_counter() - start)*1000, 2)

    test = pd.read_csv(ROOT / "research/experiments/ensemble/test.csv", keep_default_na=False)
    ref = pd.read_csv(ROOT / "research/experiments/ensemble/comparison.csv")
    joined = test.merge(ref, on="row_id", validate="one_to_one", suffixes=("", "_reference"))
    assert len(joined) == len(test) == len(ref) == 127
    assert np.array_equal(joined.label_id, joined.label_id_reference)
    fresh, latency = timed(client, "/batch", {"reviews": joined.text.tolist()})
    predictions = np.array([LABELS.index(row["sentiment"]) for row in fresh])
    check("fresh real HTTP parity 127/127", np.array_equal(predictions, joined.Selected))
    matrix = confusion_matrix(joined.label_id, predictions, labels=[0,1,2])
    check("exact confusion matrix", matrix.tolist() == [[35,3,3],[2,10,6],[7,7,54]])
    report["benchmark"] = {"matches": 127, "accuracy": float((predictions == joined.label_id).mean()),
        "macro_f1": f1_score(joined.label_id, predictions, average="macro"), "neutral_recall": matrix[1,1]/matrix[1].sum(),
        "confusion": matrix.tolist()}
    report["latency_ms"]["benchmark_127"] = round(latency, 2)
    report["memory_mib"]["final"] = process_memory(pid)


if __name__ == "__main__":
    env = dict(os.environ, NABRA_MODEL="ensemble", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="2",
               OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    start = time.perf_counter()
    output_dir = Path(os.getenv("NABRA_PHASE4_OUTPUT_DIR", ROOT / "docs"))
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "phase4-server.log", "w") as log:
        server = subprocess.Popen([sys.executable, "-m", "uvicorn", "backend.app.main:app",
            "--host", "127.0.0.1", "--port", str(PORT), "--no-access-log"], cwd=ROOT,
            env=env, stdout=log, stderr=log)
        try:
            with httpx.Client(base_url=URL, timeout=180) as client:
                for _ in range(600):
                    if server.poll() is not None:
                        raise RuntimeError("Server exited before readiness; see phase4-server.log")
                    try:
                        if client.get("/health", timeout=1).status_code == 200:
                            break
                    except httpx.TransportError:
                        pass
                    time.sleep(.1)
                else:
                    raise RuntimeError("Server failed readiness")
                report["startup_seconds"] = round(time.perf_counter()-start, 3)
                report["memory_mib"]["ready"] = process_memory(server.pid)
                print("Server ready:", report["startup_seconds"], report["memory_mib"]["ready"], flush=True)
                main(client, server.pid)
        finally:
            server.terminate()
            server.wait(timeout=15)
            (output_dir / "phase4-results.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2))
