# Nabra | Moroccan Darija sentiment
Run from this extracted directory on Linux x86-64. Use docker compose up --build and open http://localhost:8000. The first build needs internet for Python packages and SI2M-Lab/DarijaBERT-mix (about 1.7 GB). The trained last two layers and classifier are included in results. For offline model loading set BASE_MODEL to an existing local model directory when running Python directly.

## Python 3.12 alternative
    python -m pip install -r requirements.txt
    python -m uvicorn api:app --port 8000

POST /predict accepts {"text":"منتوج زوين"} and returns sentiment and three softmax scores. Open /docs for an interactive request. The React bundle is included. Rebuild inside web with npm ci followed by npx vite build.

## Reproduction
Open Tahadout.ipynb in this directory, or run python compare.py followed by python evaluate.py. The notebook reads the bundled Week 4 splits, vectors and saved training history, refits the classical models and evaluates the restored checkpoint. To repeat fine-tuning separately run python train.py --splits data --output rerun. On Colab keep its GPU PyTorch installation and install the other requirements. Compare rerun/metrics.json against results/metrics.json. The supplied app specifically serves the saved epoch 2 checkpoint. Restart the server if changing weights. The validation assertion in evaluate.py is for the supplied run.

Source https://huggingface.co/datasets/ohidaoui/darija-reviews (internal partition of the published test split). Base model https://huggingface.co/SI2M-Lab/DarijaBERT-mix. Scores describe these 127 held-out examples. The API accepts up to 2000 characters and uses the first 128 tokens including special tokens.
