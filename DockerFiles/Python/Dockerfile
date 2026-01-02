
FROM python:3.12-slim

WORKDIR /app

RUN pip install --upgrade pip setuptools wheel

RUN pip install \
    huggingface_hub \
    requests \
    qdrant-client


CMD ["python3"]
