FROM python:3.12-slim
WORKDIR /app
COPY rag_service/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY common ./common
COPY rag_service/main.py .
ENV PYTHONPATH=/app
# Pre-download the embedding model at build time, not on the first request -
# a cold model load (~seconds) must never masquerade as this service's
# latency in the first turn measured against it.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
