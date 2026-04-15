FROM python:3.12-slim

# System Dependencies (OCR + PDF rendering)
RUN apt-get update && apt-get install -y \
    tesseract-ocr \
    tesseract-ocr-deu \
    tesseract-ocr-eng \
    poppler-utils \
    libgl1 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Working directory
WORKDIR /app

# Install Python packages
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY . .

# API start. For production-safe queued jobs, run a separate worker process:
# `python scripts/run_job_worker.py` with `JOB_WORKER_MODE=external`.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
