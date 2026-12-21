"""Provision the pinned fihrIA Darija ASR and CPU llama.cpp release."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tarfile
from urllib.request import urlopen

REVISION = "9214202587e33a5d26772567df96ab529b5e5343"
MODEL_URL = f"https://huggingface.co/fihriaLab/fihrIA-ASR-0.6B-GGUF/resolve/{REVISION}/"
RELEASE = "b13572"
ARCHIVE = "llama-b13572-bin-ubuntu-x64.tar.gz"
ARCHIVE_SHA = "f86fafd1f059342e6fa4e390c18207a338206e1d2af9dbafbc904c6f7f7ca95b"
MODEL_FILES = {
    "fihria-asr-0.6b-Q4_K_M.gguf": "1d73087f5eb6089dd232dcd4e5678871ea1344529b462e76b9d206c1f38b2e8d",
    "mmproj-fihria-asr-0.6b-BF16.gguf": "2391de296c0ae41d578a3eb9f946e81c245ea52043d9edbb0cb1075e5095ef35",
}


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def download(url, target, expected):
    if target.is_file() and digest(target) == expected:
        print(f"Verified {target.name}")
        return
    part = target.with_suffix(target.suffix + ".part")
    print(f"Downloading {target.name}", flush=True)
    with urlopen(url, timeout=120) as response, part.open("wb") as output:
        shutil.copyfileobj(response, output)
    if digest(part) != expected:
        raise RuntimeError(f"Checksum mismatch: {target.name}")
    part.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path,
                        default=Path(__file__).resolve().parents[2] / ".models")
    root = parser.parse_args().target
    model_dir = root / "fihria-asr-0.6b"
    model_dir.mkdir(parents=True, exist_ok=True)
    for name, sha in MODEL_FILES.items():
        download(MODEL_URL + name, model_dir / name, sha)
    archive = root / ARCHIVE
    download(f"https://github.com/ggml-org/llama.cpp/releases/download/{RELEASE}/{ARCHIVE}",
             archive, ARCHIVE_SHA)
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(root, filter="data")
    assert (root / "llama-b13572" / "llama-mtmd-cli").is_file()
    print("Darija speech model and CPU inference engine ready")


if __name__ == "__main__":
    main()
