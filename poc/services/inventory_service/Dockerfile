FROM python:3.12-slim
WORKDIR /app
COPY inventory_service/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY common ./common
COPY inventory_service/main.py .
ENV PYTHONPATH=/app
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
