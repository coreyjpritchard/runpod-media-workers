"""RunPod Serverless worker for Qwen-Image-Edit-2511 (dashboard Media -> Edit).

MODEL_SPECS lists the supported models. Weights are read offline from the network volume.
Nothing is downloaded at runtime, only .safetensors weights are loaded, and any folder
containing a pickle file is refused. torch and diffusers are imported on the first job so
input validation can be tested without GPU dependencies.
"""
import base64
import binascii
import io
import os
import sys
import threading
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

FORBIDDEN = (".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle")

# Keep in step with image_edit_tab.py / image_tab.py. A test compares them.
MAX_PROMPT_CHARS = 2000
MAX_NEGATIVE_CHARS = 1000
MAX_SEED = 2 ** 32 - 1
MAX_INPUT_BYTES = 12 * 1024 * 1024
MAX_INPUT_SIDE = 1024
MIN_INPUT_SIDE = 64
ALLOWED_FORMATS = ("JPEG", "PNG", "WEBP")
DEFAULT_MODEL = "runpod:qwen-image-edit-2511-20b-grokbot"
MODEL_SPECS = {
    DEFAULT_MODEL: {
        "repo": "Qwen/Qwen-Image-Edit-2511",
        "revision": "6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9",
        "folder": "Qwen-Image-Edit-2511",
        "pipeline": "QwenImageEditPlusPipeline",
        "steps": (4, 50),
        "default_steps": 30,
        "guidance_scale": (1.0, 10.0),
        "default_guidance_scale": 4.0,
    },
}

MODEL_ROOT_DIR = os.environ.get("MODEL_ROOT_DIR") or "/runpod-volume/models"
IMAGE_EDIT_MODEL_DIR = os.environ.get("IMAGE_EDIT_MODEL_DIR") or ""

_loaded = (None, None)
_loading = threading.Lock()


class BadInput(ValueError):
    pass


def model_dir(model):
    if model == DEFAULT_MODEL and IMAGE_EDIT_MODEL_DIR:
        return IMAGE_EDIT_MODEL_DIR
    return os.path.join(MODEL_ROOT_DIR, MODEL_SPECS[model]["folder"])


def check_model_dir(folder):
    """Raises RuntimeError unless folder holds .safetensors weights and no pickle files."""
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


def decode_input_image(raw_b64):
    if not isinstance(raw_b64, str) or not raw_b64.strip():
        raise BadInput("image_base64 is missing")
    b64 = raw_b64.strip()
    if len(b64) > (MAX_INPUT_BYTES * 4 // 3) + 64:
        raise BadInput("input image is larger than 12 MB")
    try:
        data = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError):
        raise BadInput("image_base64 is not valid base64") from None
    if not data or len(data) > MAX_INPUT_BYTES:
        raise BadInput("input image is larger than 12 MB")
    from PIL import Image, ImageOps, UnidentifiedImageError
    try:
        with Image.open(io.BytesIO(data)) as im:
            fmt = (im.format or "").upper()
            if fmt not in ALLOWED_FORMATS:
                raise BadInput("input image must be JPEG, PNG or WebP")
            im = ImageOps.exif_transpose(im)
            rgb = im.convert("RGB")
    except BadInput:
        raise
    except (UnidentifiedImageError, OSError, ValueError):
        raise BadInput("input image could not be decoded") from None
    w, h = rgb.size
    if w < MIN_INPUT_SIDE or h < MIN_INPUT_SIDE:
        raise BadInput("input image is too small (minimum %dpx)" % MIN_INPUT_SIDE)
    if max(w, h) > MAX_INPUT_SIDE:
        scale = MAX_INPUT_SIDE / float(max(w, h))
        w = max(MIN_INPUT_SIDE, int(round(w * scale)))
        h = max(MIN_INPUT_SIDE, int(round(h * scale)))
    # Snap to multiple of 16 for diffusion latents
    w = max(MIN_INPUT_SIDE, (w // 16) * 16)
    h = max(MIN_INPUT_SIDE, (h // 16) * 16)
    if (w, h) != rgb.size:
        rgb = rgb.resize((w, h), Image.Resampling.LANCZOS)
    return rgb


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
    image = decode_input_image(job.get("image_base64"))
    guidance = "guidance_scale" if job.get("guidance_scale") is not None else "true_cfg_scale"
    return {
        "model": model,
        "prompt": prompt,
        "negative_prompt": _text(job, "negative_prompt", MAX_NEGATIVE_CHARS) or None,
        "image": image,
        "width": image.width,
        "height": image.height,
        "seed": _number(job, "seed", int.from_bytes(os.urandom(4), "big"), 0, MAX_SEED),
        "steps": _number(job, "steps", spec["default_steps"], *spec["steps"]),
        "guidance_scale": float(
            _number(job, guidance, spec["default_guidance_scale"], *spec["guidance_scale"], kinds=(int, float))
        ),
    }


def load(model):
    global _loaded
    with _loading:
        if _loaded[0] != model:
            folder = model_dir(model)
            check_model_dir(folder)
            import torch
            import diffusers
            if _loaded[1] is not None:
                import gc
                _loaded = (None, None)
                gc.collect()
                torch.cuda.empty_cache()
            pipe = getattr(diffusers, MODEL_SPECS[model]["pipeline"]).from_pretrained(
                folder, torch_dtype=torch.bfloat16, local_files_only=True, use_safetensors=True
            )
            # Text encoder (~16 GiB) + transformer (~38 GiB) exceed 48 GB together; sequential CPU offload fits cleanly.
            pipe.enable_model_cpu_offload()
            _loaded = (model, pipe)
        return _loaded[1]


def generate(job):
    pipe = load(job["model"])
    import torch
    started = time.monotonic()
    with torch.inference_mode():
        image = pipe(
            image=[job["image"]],
            prompt=job["prompt"],
            negative_prompt=job["negative_prompt"] or " ",
            num_inference_steps=job["steps"],
            true_cfg_scale=job["guidance_scale"],
            guidance_scale=1.0,
            num_images_per_prompt=1,
            generator=torch.Generator("cuda").manual_seed(job["seed"]),
        ).images[0]
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue(), image.width, image.height, round(time.monotonic() - started, 2)


def handler(event):
    try:
        job = validate((event or {}).get("input"))
    except BadInput as e:
        return {"error": str(e)}
    try:
        data, w, h, seconds = generate(job)
    except Exception as e:
        print("image-edit job failed: %s: %s" % (type(e).__name__, e), file=sys.stderr, flush=True)
        if "OutOfMemory" in type(e).__name__:
            return {"error": "the GPU ran out of memory", "refresh_worker": True}
        return {"error": str(e)[:200] if type(e) is RuntimeError else "edit failed (%s)" % type(e).__name__}
    return {
        "image_base64": base64.b64encode(data).decode("ascii"),
        "mime_type": "image/png",
        "model": job["model"],
        "width": w,
        "height": h,
        "steps": job["steps"],
        "guidance_scale": job["guidance_scale"],
        "seed": job["seed"],
        "generation_time_s": seconds,
    }


if __name__ == "__main__":
    import runpod
    runpod.serverless.start({"handler": handler})
