# RunPod Media Workers

Generic RunPod Serverless worker Dockerfiles and handlers for open-weight media generation models. Model weights are not baked into the images; they are loaded offline from a mounted RunPod network volume (`/runpod-volume/models`) with `.safetensors`-only verification.

## Images

- `ghcr.io/coreyjpritchard/runpod-media-workers/wan22-ti2v-5b:latest` (`./video`) — Text-to-video worker for `Wan-AI/Wan2.2-TI2V-5B-Diffusers`
- `ghcr.io/coreyjpritchard/runpod-media-workers/qwen-image-2512:latest` (`./image`) — Text-to-image worker for `Qwen/Qwen-Image-2512`
