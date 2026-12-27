"""RunPod Serverless worker for the dashboard's Video tab: text to video with the official Wan2.2-TI2V-5B weights.

The model is read from the network volume (WAN_MODEL_DIR). Nothing is downloaded, only .safetensors weights are loaded, and a
model folder with a pickle file anywhere in it is refused. torch and diffusers are imported with the first job, so the input
checks can be tested without them.
"""
import base64
import os
import sys
import tempfile
import threading
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

MODEL = "runpod:wan2.2-ti2v-5b-grokbot"
MODEL_DIR = os.environ.get("WAN_MODEL_DIR") or "/runpod-volume/models/Wan2.2-TI2V-5B-Diffusers"
FORBIDDEN = (".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle")     # loading one of these can run code that is hidden in it

# Keep in step with video_tab.py. A test compares them.
MAX_PROMPT_CHARS = 2000
MAX_NEGATIVE_CHARS = 1000
MAX_SEED = 2 ** 32 - 1
SIZES = ((1280, 704), (704, 1280), (832, 480), (480, 832))
FPS = 24
FRAMES = (49, 73, 97, 121)
DEFAULT_FRAMES = 73
STEPS = (10, 50)
DEFAULT_STEPS = 30
GUIDANCE = (1.0, 15.0)
DEFAULT_GUIDANCE = 5.0

# The clip goes back inside the job's JSON answer, and base64 makes it a third larger. If the first quality gives a larger file
# than this, the next one is tried.
MAX_VIDEO_BYTES = 7 * 1024 * 1024
QUALITIES = (18, 23, 28, 33)             # x264 CRF: lower is better and larger

_pipe = None
_loading = threading.Lock()


class BadInput(ValueError):
    pass


def check_model_dir(folder):
    """Raises RuntimeError unless the folder holds a model with .safetensors weights and no pickle file at all."""
    if not os.path.isfile(os.path.join(folder, "model_index.json")):
        raise RuntimeError("the model is not on the volume: run populate_volume.py")
    good = 0
    for _base, _dirs, files in os.walk(folder):
        for name in files:
            if name.lower().endswith(FORBIDDEN):
                raise RuntimeError("the model folder has a pickle file (%s), which is refused" % name[:80])
            good += name.lower().endswith(".safetensors")
    if not good:
        raise RuntimeError("the model folder has no .safetensors files")


def _text(job, key, limit):
    v = job.get(key)
    if v is None:
        return ""
    if not isinstance(v, str):
        raise BadInput("%s must be text" % key)
    v = v.strip()
    if len(v) > limit:
        raise BadInput("%s is longer than %d characters" % (key, limit))
    return v


def _number(job, key, default, low, high, kinds=(int,)):
    v = job.get(key)
    v = default if v is None else v
    if isinstance(v, bool) or not isinstance(v, kinds):
        raise BadInput("%s must be a %s" % (key, "whole number" if kinds == (int,) else "number"))
    if not low <= v <= high:
        raise BadInput("%s must be from %s to %s" % (key, low, high))
    return v


def validate(job):
    if not isinstance(job, dict):
        raise BadInput("input must be a JSON object")
    prompt = _text(job, "prompt", MAX_PROMPT_CHARS)
    if not prompt:
        raise BadInput("prompt is missing")
    size = (job.get("width", SIZES[0][0]), job.get("height", SIZES[0][1]))
    if size not in SIZES:
        raise BadInput("width and height must be one of " + ", ".join("%dx%d" % s for s in SIZES))
    frames = _number(job, "num_frames", DEFAULT_FRAMES, 1, 10000)
    if frames not in FRAMES:
        raise BadInput("num_frames must be one of " + ", ".join(map(str, FRAMES)))
    return {"prompt": prompt, "negative_prompt": _text(job, "negative_prompt", MAX_NEGATIVE_CHARS) or None, "width": size[0], "height": size[1],
            "num_frames": frames, "seed": _number(job, "seed", int.from_bytes(os.urandom(4), "big"), 0, MAX_SEED),
            "steps": _number(job, "steps", DEFAULT_STEPS, *STEPS),
            "guidance_scale": float(_number(job, "guidance_scale", DEFAULT_GUIDANCE, *GUIDANCE, kinds=(int, float)))}


def load():
    """The pipeline. It is loaded with the first job, so a broken volume gives that job an error instead of a worker that
    restarts for ever and bills for it. The loading time is part of the job's executionTime."""
    global _pipe
    with _loading:
        if _pipe is None:
            check_model_dir(MODEL_DIR)
            import torch
            from diffusers import AutoencoderKLWan, WanPipeline
            offline = {"local_files_only": True, "use_safetensors": True}
            # As in the official example: the small VAE in float32, everything else in bfloat16.
            vae = AutoencoderKLWan.from_pretrained(MODEL_DIR, subfolder="vae", torch_dtype=torch.float32, **offline)
            _pipe = WanPipeline.from_pretrained(MODEL_DIR, vae=vae, torch_dtype=torch.bfloat16, **offline).to("cuda")
        return _pipe


def encode(frames):
    """The frames (uint8, RGB) as an H.264 MP4 that a browser can start to play and jump around in."""
    import imageio.v2 as imageio
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "clip.mp4")
        for crf in QUALITIES:
            with imageio.get_writer(path, format="FFMPEG", mode="I", fps=FPS, codec="libx264", quality=None, pixelformat="yuv420p",
                                    macro_block_size=16, output_params=["-crf", str(crf), "-movflags", "+faststart"]) as out:
                for frame in frames:
                    out.append_data(frame)
            if os.path.getsize(path) <= MAX_VIDEO_BYTES:
                with open(path, "rb") as f:
                    return f.read()
    raise RuntimeError("the video is too large to send back")


def generate(job):
    pipe = load()
    import torch
    started = time.monotonic()
    with torch.inference_mode():
        video = pipe(prompt=job["prompt"], negative_prompt=job["negative_prompt"], width=job["width"], height=job["height"],
                     num_frames=job["num_frames"], num_inference_steps=job["steps"], guidance_scale=job["guidance_scale"],
                     generator=torch.Generator("cuda").manual_seed(job["seed"]), output_type="np").frames[0]
    data = encode((video.clip(0, 1) * 255).round().astype("uint8"))
    return data, round(time.monotonic() - started, 2)


def handler(event):
    try:
        job = validate((event or {}).get("input"))
    except BadInput as e:
        return {"error": str(e)}
    try:
        data, seconds = generate(job)
    except Exception as e:
        print("video job failed: %s: %s" % (type(e).__name__, e), file=sys.stderr, flush=True)
        if "OutOfMemory" in type(e).__name__:
            return {"error": "the GPU ran out of memory", "refresh_worker": True}
        return {"error": str(e)[:200] if type(e) is RuntimeError else "generation failed (%s)" % type(e).__name__}
    return {"video_base64": base64.b64encode(data).decode("ascii"), "mime_type": "video/mp4", "model": MODEL, "width": job["width"],
            "height": job["height"], "num_frames": job["num_frames"], "fps": FPS, "seed": job["seed"], "steps": job["steps"],
            "guidance_scale": job["guidance_scale"], "generation_time_s": seconds}


if __name__ == "__main__":
    import runpod
    runpod.serverless.start({"handler": handler})
