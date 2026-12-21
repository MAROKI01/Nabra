"""Regression test for Darija transcription via the active offline HTTP service."""
import argparse
from pathlib import Path
import re
import time
import unicodedata

import httpx


def normalized(text):
    text = unicodedata.normalize("NFKC", text)
    return " ".join("".join(c for c in text.lower()
                            if unicodedata.category(c)[0] not in {"P", "M"} and c != "ـ").split())


parser = argparse.ArgumentParser()
parser.add_argument("--url", default="http://127.0.0.1:8000")
parser.add_argument("--sample", type=Path, required=True, help="fihrIA model-card phone-screen example")
parser.add_argument("--second-sample", type=Path, help="Optional anassdabaghi/tts_darija train row 0")
args = parser.parse_args()

with httpx.Client(base_url=args.url, timeout=180) as client:
    assert client.get("/health").json()["speech_model"] == "fihria"
    samples = [(args.sample, ["ديالي", "طاح", "تهرس"], "l'écran")]
    if args.second_sample:
        samples.append((args.second_sample, ["ما بغيت دار", "ما بغيت طوموبيل", "ما بغيت فلوس"], ""))
    for path, required, code_switch in samples:
        start = time.perf_counter()
        response = client.post("/transcribe", files={"file": (path.name, path.read_bytes())})
        response.raise_for_status()
        text = response.json()["text"]
        assert all(normalized(term) in normalized(text) for term in required), text
        assert not code_switch or normalized(code_switch) in normalized(text), text
        assert not re.search(r"<\|[^|]+\|>|<asr_text>|^language\s", text), text
        print(f"{path.name}: {text} ({time.perf_counter()-start:.2f}s)", flush=True)
print("Darija transcription checks passed")
