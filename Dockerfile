FROM python:3.11-slim

# Tesseract pour l'OCR (app/ingestion/ocr.py) + données de langue française.
# Sans ça, l'OCR échouerait silencieusement en conteneur (is_tesseract_available()
# renverrait False) alors qu'il fonctionne en local si Tesseract est installé sur la machine.
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-fra \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --timeout 180 --retries 10 -r requirements.txt

COPY app ./app

ENV PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
