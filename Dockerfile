FROM node:20.19.5-bookworm-slim AS node-runtime

FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    KORDOC_MODEL_CACHE=/opt/kordoc-models \
    KORDOC_OFFLINE=1

WORKDIR /app

COPY --from=node-runtime /usr/local/ /usr/local/

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

COPY runtime/kordoc/package.json runtime/kordoc/package-lock.json /app/runtime/kordoc/
RUN cd /app/runtime/kordoc \
    && npm ci --omit=dev \
    && mkdir -p "$KORDOC_MODEL_CACHE" \
    && KORDOC_OFFLINE=0 node node_modules/kordoc/dist/cli.js check-ocr-models

COPY . .

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
