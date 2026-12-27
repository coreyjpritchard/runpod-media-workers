# RunPod Serverless worker for the dashboard's Video tab. The model is not in the image: it is read from the network volume.
FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY handler.py .

ENV WAN_MODEL_DIR=/runpod-volume/models/Wan2.2-TI2V-5B-Diffusers \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    PYTHONUNBUFFERED=1

CMD ["python", "-u", "handler.py"]
