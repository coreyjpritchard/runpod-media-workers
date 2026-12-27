"""RunPod Serverless worker for the RunPod models of the dashboard's Image tab: text to image with official weights.

MODEL_SPECS lists the models. They are read from the network volume. Nothing is downloaded, only .safetensors weights are
loaded, and a model folder with a pickle file anywhere in it is refused. torch and diffusers are imported with the first job,
so the input checks can be tested without them.
"""
import base64
import io
import os
import sys
import threading
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

FORBIDDEN = (".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle")     # loading one of these can run code that is hidden in it

# Keep in step with image_tab.py. A test compares them.
MAX_PROMPT_CHARS = 2000
MAX_NEGATIVE_CHARS = 1000
MAX_SEED = 2 ** 32 - 1
DEFAULT_MODEL = "runpod:qwen-image-2512-20b-grokbot"
MODEL_SPECS = {
    DEFAULT_MODEL: {"repo": "Qwen/Qwen-Image-2512", "folder": "Qwen-Image-2512", "pipeline": "QwenImagePipeline",
                    "sizes": ((1024, 1024), (768, 1024), (1024, 768)), "steps": (4, 50), "default_steps": 30,
                    "guidance_scale": (1.0, 10.0), "default_guidance_scale": 4.0},
}

MODEL_ROOT_DIR = os.environ.get("MODEL_ROOT_DIR") or "/runpod-volume/models"
IMAGE_MODEL_DIR = os.environ.get("IMAGE_MODEL_DIR") or ""           # the folder of the default model, if it is somewhere else

_loaded = (None, None)                   # (model id, pipeline): there is only room for one
_loading = threading.Lock()


class BadInput(ValueError):
    pass


def model_dir(model):
    if model == DEFAULT_MODEL and IMAGE_MODEL_DIR:
        return IMAGE_MODEL_DIR
    return os.path.join(MODEL_ROOT_DIR, MODEL_SPECS[model]["folder"])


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
    model = job.get("model")
    model = DEFAULT_MODEL if model is None else model
    if not isinstance(model, str) or model not in MODEL_SPECS:
        raise BadInput("model must be one of " + ", ".join(MODEL_SPECS))
    spec = MODEL_SPECS[model]
    prompt = _text(job, "prompt", MAX_PROMPT_CHARS)
    if not prompt:
        raise BadInput("prompt is missing")
    size = (job.get("width", spec["sizes"][0][0]), job.get("height", spec["sizes"][0][1]))
    if size not in spec["sizes"]:
        raise BadInput("width and height must be one of " + ", ".join("%dx%d" % s for s in spec["sizes"]))
    guidance = "guidance_scale" if job.get("guidance_scale") is not None else "true_cfg_scale"      # the pipeline's own name for it
    return {"model": model, "prompt": prompt, "negative_prompt": _text(job, "negative_prompt", MAX_NEGATIVE_CHARS) or None,
            "width": size[0], "height": size[1], "seed": _number(job, "seed", int.from_bytes(os.urandom(4), "big"), 0, MAX_SEED),
            "steps": _number(job, "steps", spec["default_steps"], *spec["steps"]),
            "guidance_scale": float(_number(job, guidance, spec["default_guidance_scale"], *spec["guidance_scale"], kinds=(int, float)))}


def load(model):
    """The model's pipeline. It is loaded with the first job, so a broken volume gives that job an error instead of a worker
    that restarts for ever and bills for it. The loading time is part of the job's executionTime."""
    global _loaded
    with _loading:
        if _loaded[0] != model:
            folder = model_dir(model)
            check_model_dir(folder)
            import torch
            import diffusers
            if _loaded[1] is not None:       # another model: its memory is needed first
                import gc
                _loaded = (None, None)
                gc.collect()
                torch.cuda.empty_cache()
            pipe = getattr(diffusers, MODEL_SPECS[model]["pipeline"]).from_pretrained(
                folder, torch_dtype=torch.bfloat16, local_files_only=True, use_safetensors=True)
            # Text encoder (17 GB) and transformer (41 GB) do not fit into 48 GB together, but one after the other they do.
            pipe.enable_model_cpu_offload()
            _loaded = (model, pipe)
        return _loaded[1]


def generate(job):
    """(PNG, seconds without the loading)"""
    pipe = load(job["model"])
    import torch
    started = time.monotonic()
    with torch.inference_mode():
        # Without a negative prompt the pipeline ignores true_cfg_scale, so a blank one stands in, as its documentation says.
        image = pipe(prompt=job["prompt"], negative_prompt=job["negative_prompt"] or " ", width=job["width"], height=job["height"],
                     num_inference_steps=job["steps"], true_cfg_scale=job["guidance_scale"],
                     generator=torch.Generator("cuda").manual_seed(job["seed"])).images[0]
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue(), round(time.monotonic() - started, 2)


def handler(event):
    try:
        job = validate((event or {}).get("input"))
    except BadInput as e:
        return {"error": str(e)}
    try:
        data, seconds = generate(job)
    except Exception as e:
        print("image job failed: %s: %s" % (type(e).__name__, e), file=sys.stderr, flush=True)
        if "OutOfMemory" in type(e).__name__:
            return {"error": "the GPU ran out of memory", "refresh_worker": True}
        return {"error": str(e)[:200] if type(e) is RuntimeError else "generation failed (%s)" % type(e).__name__}
    return {"image_base64": base64.b64encode(data).decode("ascii"), "mime_type": "image/png", "model": job["model"], "width": job["width"],
            "height": job["height"], "steps": job["steps"], "guidance_scale": job["guidance_scale"], "seed": job["seed"], "generation_time_s": seconds}


if __name__ == "__main__":
    import runpod
    runpod.serverless.start({"handler": handler})
