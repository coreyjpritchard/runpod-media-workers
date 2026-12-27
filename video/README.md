# Video worker for the dashboard's Video tab

A RunPod Serverless worker that makes one clip at a time with the official, unmodified `Wan-AI/Wan2.2-TI2V-5B-Diffusers`. The dashboard
(`video_tab.py`) sends it jobs and keeps the clips. In the dashboard the model is called `runpod:wan2.2-ti2v-5b-grokbot`.

| File | What it does |
|---|---|
| `handler.py` | the worker: input checks, model, MP4 |
| `Dockerfile`, `requirements.txt` | its image, without the model |
| `populate_volume.py` | downloads the model to the network volume, once |

Only `.safetensors` weights are used. The download leaves out `.bin`, `.pt`, `.pth`, `.ckpt`, `.pkl` and `.pickle` files, and both the
script and the worker refuse a model folder that has one. The worker itself never downloads anything.

**None of the steps below has been run yet.** The image has not been built, and the worker has only been tested with a stand-in for the model.

## What it costs

- A40 / A6000 48 GB (`AMPERE_48`): $1.22/hr, $0.000339/s, only while a worker is up. With `workersMin=0` an idle endpoint has no GPU cost.
- The 50 GB network volume is billed every month, also when nothing runs. See RunPod's price list.
- 60 to 90 s of GPU time are about $0.02 to $0.03. That is an estimate, not a measurement. Large, long clips with many steps may take
  several times as long, and loading the model adds to the first clip of every new worker. Look at the figure that the tab shows after a
  clip: it is RunPod's `executionTime` at $1.22/hr. Start-up before the job and the idle seconds after it are billed too, but not in it.
- The dashboard has RunPod end a job after 30 minutes of running ($0.61).
- The dashboard's own monthly and session limits, and Stop Everything, do not cover this endpoint. Set a limit in RunPod's account settings.

## 1. Build the image

```
cd runpod/video
docker build --platform linux/amd64 -t <registry>/<name>/wan22-ti2v-worker:1 .
docker push <registry>/<name>/wan22-ti2v-worker:1
```

## 2. Put the model on a volume

1. Create a 50 GB network volume in a data centre that offers `AMPERE_48`. The model takes about 34 GB.
2. Start the cheapest pod there with the volume attached. **On a pod the volume is at `/workspace`**, in a worker at `/runpod-volume`.
3. Copy `populate_volume.py` to the pod and run:

   ```
   pip install huggingface_hub
   python populate_volume.py /workspace/models/Wan2.2-TI2V-5B-Diffusers
   ```

   It must end with `OK`. With `FAILED`, do not use the volume.
4. Terminate the pod.

## 3. Create the endpoint

A Serverless endpoint (queue based) from the image, with:

| Setting | Value |
|---|---|
| GPU | 48 GB, `AMPERE_48` (A40 / A6000) |
| Network volume | the one from step 2 |
| Workers | `workersMin=0`, `workersMax=1` |
| `idleTimeout` | 5 seconds |
| Container disk | 20 GB |
| `WAN_MODEL_DIR` | only if the model is not in `/runpod-volume/models/Wan2.2-TI2V-5B-Diffusers` |

## 4. Tell the dashboard

Set `VIDEO_RUNPOD_ENDPOINT_ID=<endpoint id>` in the dashboard's environment and restart it. Without it the tab says "Unconfigured".

The key is the dashboard's RunPod key (`runpod_api_key` in `secrets.json`, or `RUNPOD_API_KEY`). It must be allowed to use this endpoint.
If `LLM_SPEND_SOCKET` is set, the dashboard holds no RunPod key by design. The spending service then sends the jobs with its own key, and
refuses new ones once the monthly RunPod cap is reached. A spending service from before it could do so leaves the tab "Unconfigured".
To limit it to certain endpoints, set `VIDEO_RUNPOD_ENDPOINT_ID` and `IMAGE_RUNPOD_ENDPOINT_ID` in its environment as well (both, if both are
used). Its status only says that the service has a key: whether the endpoint answers shows with the first job.

## Input and output

```json
{"input": {"prompt": "a red kite over the sea", "negative_prompt": "text", "width": 1280, "height": 704, "num_frames": 73,
           "steps": 30, "guidance_scale": 5.0, "seed": 1234}}
```

Sizes: 1280x704, 704x1280, 832x480, 480x832. Frames: 49, 73, 97 or 121, at 24 fps. Steps: 10 to 50. Guidance: 1 to 15.

The answer has `video_base64`, `mime_type`, `model`, `width`, `height`, `num_frames`, `fps`, `seed`, `steps`, `guidance_scale` and
`generation_time_s`, or `error`. A clip of more than 7 MB is encoded again at a lower quality, so that the answer stays small enough for
RunPod. RunPod keeps an answer for 30 minutes; the dashboard fetches it by itself, also when no page is open.
