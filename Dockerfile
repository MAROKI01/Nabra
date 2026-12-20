FROM node:22-bookworm-slim AS frontend
WORKDIR /build
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/index.html web/main.tsx web/style.css web/postcss.config.cjs ./
COPY web/public/ public/
RUN npm run build

FROM python:3.12-slim-bookworm
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY docs/week6-environment.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r /tmp/requirements.txt \
    && pip check && rm /tmp/requirements.txt
RUN useradd --system --uid 10001 --create-home nabra && mkdir -p /models/cache && chown nabra /models/cache
COPY service.py inference.py features.py advanced.joblib ./
COPY final_model/selected.pt final_model/lr.joblib final_model/
COPY --from=frontend /build/dist web/dist
ENV OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/models/cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    BASE_MODEL=/models/darijabert-mix NABRA_MODEL=ensemble
USER nabra
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=90s --retries=3 \
    CMD python -c "import urllib.request,json; assert json.load(urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4))['status']=='ready'"
CMD ["uvicorn","service:app","--host","0.0.0.0","--port","8000","--timeout-graceful-shutdown","120"]

