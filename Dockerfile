FROM python:3.11-slim

WORKDIR /app

# CPU-only PyTorch: about 5x smaller than the default build with CUDA
COPY requirements.txt .
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY app ./app

# Weights are NOT copied into the image; they are mounted at run time (see docker-compose.yml)
ENV WEIGHTS_DIR=/app/weights
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
