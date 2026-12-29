# RunPod Serverless worker for Qwen-Image-Edit-2511 (dashboard Media -> Edit).
# Weights are not in the image: they are read offline from the network volume.
FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY handler.py .

ENV MODEL_ROOT_DIR=/runpod-volume/models \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    PYTHONUNBUFFERED=1

CMD ["python", "-u", "handler.py"]
