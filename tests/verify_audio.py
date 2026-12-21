"""Exercise real speech transcription and audio validation over HTTP.

Pass a local, public-domain Arabic greeting recording as --sample.
The test creates temporary encoded formats and does not modify research data.
"""
import argparse
import io
import math
from pathlib import Path
import struct
import subprocess
import tempfile
import time
import wave

import httpx

parser = argparse.ArgumentParser()
parser.add_argument("--url", default="http://127.0.0.1:8000")
parser.add_argument("--sample", type=Path, required=True)
args = parser.parse_args()


def waveform(seconds, audible=False):
    output = io.BytesIO()
    count = int(seconds * 16000)
    samples = (b"".join(struct.pack("<h", int(3000 * math.sin(2 * math.pi * 440 * i / 16000)))
                        for i in range(count)) if audible else bytes(count * 2))
    with wave.open(output, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(samples)
    return output.getvalue()


with httpx.Client(base_url=args.url, timeout=180) as client, tempfile.TemporaryDirectory() as temp:
    def upload(filename, content, expected=200):
        start = time.perf_counter()
        response = client.post("/transcribe", files={"file": (filename, content)})
        assert response.status_code == expected, (filename, response.status_code, response.text)
        print(filename, response.status_code, round(time.perf_counter()-start, 2), "s", flush=True)
        return response.json()

    # WAV, MP3, OGG, FLAC, WebM/Opus and M4A/AAC are tested with the same speech.
    for extension, options in [
        ("wav", ["-c:a", "pcm_s16le"]),
        ("mp3", ["-c:a", "libmp3lame"]),
        ("ogg", ["-c:a", "libopus"]),
        ("flac", ["-c:a", "flac"]),
        ("webm", ["-c:a", "libopus"]),
        ("m4a", ["-c:a", "aac", "-movflags", "+faststart"]),
    ]:
        path = Path(temp) / f"greeting.{extension}"
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(args.sample), *options, str(path)], check=True)
        result = upload(path.name, path.read_bytes())
        assert "سلام" in result["text"] and "عليكم" in result["text"], result
        print("  ", result["text"], flush=True)

    for filename, content, status in [
        ("invalid.wav", b"bad", 422),
        ("empty.wav", b"", 422),
        ("silent.wav", waveform(1), 422),
        ("over-duration.wav", waveform(31, True), 422),
        ("over-size.wav", bytes(10_000_001), 413),
    ]:
        upload(filename, content, status)

    # Verify transcript can be submitted to the existing sentiment endpoint.
    response = client.post("/predict", json={"text": "السلام عليكم"})
    response.raise_for_status()
    assert response.json()["sentiment"] in ["negative", "neutral", "positive"]
    print("Audio format, boundary and transcript-to-prediction checks passed")
