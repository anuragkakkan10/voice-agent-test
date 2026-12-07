# Lives at the repo root (not server/) because the app serves the browser
# client from a path one level above server/ - main.py's CLIENT_DIR
# resolves to server/../client, so both server/ and client/ need to be in
# the same build context, copied in as siblings under /app.
FROM python:3.12-slim

WORKDIR /app/server

COPY server/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY server/app ./app
COPY client /app/client

# Cloud Run injects $PORT (default 8080) and expects the container to
# listen on it - shell form so that substitution actually happens.
EXPOSE 8080
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}"]
