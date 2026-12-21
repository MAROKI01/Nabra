"""Offline Darija speech recognition with an explicit Whisper fallback."""
from functools import lru_cache
import os
from pathlib import Path
import re
import subprocess
import tempfile
from threading import Lock
import wave

import numpy as np

from .inference import ROOT

LOCK = Lock()
LOCAL_MODELS = ROOT.parent / ".models"
FIHRIA_ID = "fihria-asr-0.6b-Q4_K_M"
PROJECTOR_ID = "mmproj-fihria-asr-0.6b-BF16"
TRANSCRIPT = re.compile(r"^language\s+([A-Za-z]+)\s*(?:<asr_text>)?\s*([^\r\n]*)", re.MULTILINE)


def active_speech_model():
    mode = os.getenv("NABRA_ASR", "fihria").lower()
    if mode not in {"fihria", "whisper"}:
        raise ValueError("NABRA_ASR must be fihria or whisper")
    return mode


def fihria_paths():
    model_dir = Path(os.getenv("FIHRIA_MODEL_DIR", LOCAL_MODELS / "fihria-asr-0.6b"))
    binary = Path(os.getenv("LLAMA_MTMD_CLI", LOCAL_MODELS / "llama-b13572" / "llama-mtmd-cli"))
    return binary, model_dir / f"{FIHRIA_ID}.gguf", model_dir / f"{PROJECTOR_ID}.gguf"


def parse_transcript(output):
    match = TRANSCRIPT.search(output)
    if not match:
        raise RuntimeError("Unexpected ASR output format")
    language, text = match.groups()
    if language.lower() in {"none", "unknown"}:
        return ""
    # Some llama.cpp releases continue generating after the first ASR line.
    return re.split(r"<\|[^|]+\|>", text, maxsplit=1)[0].strip()


def fihria_transcribe(samples):
    binary, model, projector = fihria_paths()
    if not all(path.is_file() for path in (binary, model, projector)):
        raise FileNotFoundError("Local fihrIA model or llama.cpp binary is missing")

    # The received audio is already normalized to mono 16 kHz by FFmpeg.
    # A temporary PCM file is deleted as soon as inference finishes.
    with tempfile.TemporaryDirectory(prefix="nabra-asr-") as folder:
        audio = Path(folder) / "speech.wav"
        pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
        with wave.open(str(audio), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes(pcm.tobytes())
        result = subprocess.run(
            [str(binary), "-m", str(model), "--mmproj", str(projector),
             "--audio", str(audio), "-p", " ", "--jinja", "-c", "8192",
             "-n", "256", "--temp", "0", "-t", "4", "-ngl", "0",
             "--no-mmproj-offload"],
            capture_output=True, text=True, encoding="utf-8", timeout=150, check=True,
        )
    return parse_transcript(result.stdout)


@lru_cache(maxsize=1)
def whisper():
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

    model_path = Path(os.getenv("WHISPER_MODEL", LOCAL_MODELS / "whisper-tiny"))
    if not model_path.is_dir():
        raise FileNotFoundError("Local Whisper model directory is missing")
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_path, local_files_only=True, use_safetensors=True
    )
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    model.eval()
    return pipeline(
        "automatic-speech-recognition", model=model, tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor, device=-1
    )


def transcribe_speech(samples):
    # Serialize CPU ASR calls to avoid multiple simultaneous model allocations.
    with LOCK:
        if active_speech_model() == "fihria":
            return fihria_transcribe(samples)
        result = whisper()(samples, generate_kwargs={"language": "ar", "task": "transcribe"})
        return result["text"].strip()
