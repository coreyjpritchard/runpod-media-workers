# Image worker for the RunPod models of the dashboard's Image tab

A RunPod Serverless worker that makes one picture at a time with the official, unmodified `Qwen/Qwen-Image-2512` (20B, Apache-2.0, not
gated). The dashboard (`image_tab.py`) sends it jobs and keeps the pictures. In the dashboard the model is called
`runpod:qwen-image-2512-20b-grokbot`. The tab's default stays the free model on a local GPU host, which has nothing to do with this folder.

| File | What it does |
|---|---|
| `handler.py` | the worker: input checks, model, PNG |
| `Dockerfile`, `requirements.txt` | its image, without the model |
| `populate_volume.py` | downloads the model to the network volume, once, and checks it |

Only `.safetensors` weights are used. The download takes no `.bin`, `.pt`, `.pth`, `.ckpt`, `.pkl` or `.pickle` files, and both the script
and the worker refuse a model folder that has one. The worker itself never downloads anything.

**None of the steps below has been run yet.** The image has not been built, and the worker has only been tested with a stand-in for the model.

## What it costs

- A40 / A6000 48 GB (`AMPERE_48`): $1.22/hr, $0.000339/s, only while a worker is up. With `workersMin=0` an idle endpoint has no GPU cost.
- 20 to 45 s of GPU time are about $0.01 to $0.02. That is an estimate for a worker that has the model loaded, not a measurement.
- **The first picture of every new worker costs more.** It reads 57.70 GB from the volume first, and that time is billed: at 500 MB/s it is
  about 2 minutes, or $0.04, on top. With a short `idleTimeout` nearly every picture that is made on its own is a first one.
- The tab shows RunPod's `executionTime` at $1.22/hr after each picture, with the loading in it. Start-up before the job and the idle
  seconds after it are billed too, but not in it.
- The dashboard has RunPod end a job after 10 minutes of running ($0.20). If loading alone takes longer than that on your volume, raise
  `EXECUTION_LIMIT_S` in `image_tab.py`.
- The network volume is billed every month, also when nothing runs, at $0.07 per GB:

| Volume | Holds | A month |
|---|---|---|
| 100 GB, shared with the Video tab | Wan 2.2 (34.20 GB) + Qwen-Image-2512 (57.70 GB) = 91.90 GB | $7.00 |
| 60 to 70 GB, for images only | Qwen-Image-2512 (57.70 GB) | $4.20 to $4.90 |

The dashboard's own monthly and session limits, and Stop Everything, do not cover this endpoint. Set a limit in RunPod's account settings.

## 1. Build the image

```
cd runpod/image
docker build --platform linux/amd64 -t <registry>/<name>/qwen-image-worker:1 .
docker push <registry>/<name>/qwen-image-worker:1
```

## 2. Put the model on a volume

1. Create a 100 GB network volume in a data centre that offers `AMPERE_48`, or enlarge the one of the Video tab. A volume can be made
   larger, but not smaller.
2. Start the cheapest pod there with the volume attached. **On a pod the volume is at `/workspace`**, in a worker at `/runpod-volume`.
3. Copy `populate_volume.py` to the pod and run:

   ```
   pip install huggingface_hub
   python populate_volume.py /workspace/models/Qwen-Image-2512
   ```

   It must end with `OK`: every `.safetensors` file is whole, none is missing, and nothing else is there. With `FAILED`, do not use the volume.
4. Terminate the pod.

## 3. Create the endpoint

A Serverless endpoint (queue based) of its own, next to the one for videos, from the image, with:

| Setting | Value |
|---|---|
| GPU | 48 GB, `AMPERE_48` (A40 / A6000) |
| Network volume | the one from step 2 |
| Workers | `workersMin=0`, `workersMax=1` |
| `idleTimeout` | 5 seconds; 60 if you mostly make several pictures in a row (up to $0.02 of idle time, but no new loading) |
| Container disk | 20 GB |
| `MODEL_ROOT_DIR` | only if the models are not in `/runpod-volume/models` |
| `IMAGE_MODEL_DIR` | only if Qwen-Image-2512 itself is in a folder with another name |

The parts of the model take turns on the GPU (`enable_model_cpu_offload`), as they do not fit into 48 GB together. Whatever is not on the GPU
is in the worker's main memory, which can need about 60 GB. **Check with the first job that the worker has that much:** if it is killed without an
error message, this is the likely reason.

## 4. Tell the dashboard

Set `IMAGE_RUNPOD_ENDPOINT_ID=<endpoint id>` in the dashboard's environment and restart it. Without it the model says "Unconfigured".

The key is the dashboard's RunPod key (`runpod_api_key` in `secrets.json`, or `RUNPOD_API_KEY`). It must be allowed to use this endpoint.
If `LLM_SPEND_SOCKET` is set, the dashboard holds no RunPod key by design. The spending service then sends the jobs with its own key, and
refuses new ones once the monthly RunPod cap is reached. A spending service from before it could do so leaves the model "Unconfigured".
To limit it to certain endpoints, set `VIDEO_RUNPOD_ENDPOINT_ID` and `IMAGE_RUNPOD_ENDPOINT_ID` in its environment as well (both, if both are
used). Its status only says that the service has a key: whether the endpoint answers shows with the first job.

## Input and output

```json
{"input": {"model": "runpod:qwen-image-2512-20b-grokbot", "prompt": "a red kite over the sea", "negative_prompt": "text",
           "width": 1024, "height": 1024, "steps": 30, "guidance_scale": 4.0, "seed": 1234}}
```

Only `prompt` is required. Sizes: 1024x1024, 768x1024, 1024x768. Steps: 4 to 50. Guidance: 1 to 10; it is the pipeline's `true_cfg_scale`, which is
accepted as a name, too.

```json
{"image_base64": "...", "mime_type": "image/png", "model": "runpod:qwen-image-2512-20b-grokbot", "width": 1024, "height": 1024,
 "steps": 30, "guidance_scale": 4.0, "seed": 1234, "generation_time_s": 31.5}
```

Or `{"error": "..."}`. RunPod keeps an answer for 30 minutes; the dashboard fetches it by itself, also when no page is open.

## Another model

Add it to `MODELS` in `image_tab.py`, to `MODEL_SPECS` in `handler.py`, to `MODELS` in `populate_volume.py` and to the choices in
`index.html`. The tests fail if one of them is forgotten. The endpoint and the worker can stay the same.
