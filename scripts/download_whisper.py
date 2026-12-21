"""Provision the pinned Whisper-tiny snapshot for offline Nabra inference."""
import argparse
import hashlib
from pathlib import Path
import shutil
from urllib.request import urlopen

REVISION = "169d4a4341b33bc18d8881c4b69c2e104e1cc0af"
BASE_URL = f"https://huggingface.co/openai/whisper-tiny/resolve/{REVISION}/"
FILES = {
    "added_tokens.json": "9715fd2243b6f06a5858b5e32950d2853f73dd5bc201aafcf76f5082a2d8acd1",
    "config.json": "ffdccec4f3211f4c63310f2b7098f309fe70f3952cedc5e4d11e43f5b2379b98",
    "generation_config.json": "a5d5325911f16e74001a72fa13d6e208eee51548f994646de1f4b4cc8b35b512",
    "merges.txt": "2df2990a395e35e8dfbc7511e08c12d56018d8d04691e0133e5d63b21e154dc6",
    "model.safetensors": "7ebd0e69e78190ffe1438491fa05cc1f5c1aa3a4c4db3bc1723adbb551ea2395",
    "normalizer.json": "bf1c507dc8724ca9cf9903640dacfb69dae2f00edee4f21ceba106a7392f26dd",
    "preprocessor_config.json": "9b5cd03a36fbb8a627c64d98a5b5b126ead95a77720723944487311f0110b666",
    "special_tokens_map.json": "e67ae3a0aaa99abcd9f187138e12db1f65c16a14761c50ef10eef2c174a7a691",
    "tokenizer.json": "27fc476bfe7f17299480be2273fc0608e4d5a99aba2ab5dec5374b4482d1a566",
    "tokenizer_config.json": "2a4c4281cf9f51ac6ccc406fdc711a087afe6530f671fa7b80953edc498275ce",
    "vocab.json": "8f680bba319e01a653d2e8a5dbc17a9157179e0576e6ce74ce0c06356c6e24f9",
}


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path,
                        default=Path(__file__).resolve().parents[2] / ".models/whisper-tiny")
    args = parser.parse_args()
    args.target.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        destination = args.target / name
        if destination.is_file() and digest(destination) == expected:
            print(f"Verified {name}")
            continue
        temporary = destination.with_suffix(destination.suffix + ".part")
        print(f"Downloading {name}", flush=True)
        with urlopen(BASE_URL + name, timeout=120) as response, temporary.open("wb") as output:
            shutil.copyfileobj(response, output)
        if digest(temporary) != expected:
            raise RuntimeError(f"Checksum mismatch: {name}")
        temporary.replace(destination)
    print(f"Whisper ready at {args.target}")


if __name__ == "__main__":
    main()
