#!/usr/bin/env python3
"""Download official Qwen-Image-Edit-2511 weights (pinned revision) onto the RunPod network volume and verify them.

    python populate_volume.py [folder] [--model ID]

A pod mounts the volume at /workspace; a Serverless worker mounts it at /runpod-volume.
Only .safetensors and config/tokenizer files are downloaded; any pickle file is refused.
"""
import argparse
import json
import os
import sys

DEFAULT_ROOT = "/runpod-volume/models"
DEFAULT_MODEL = "runpod:qwen-image-edit-2511-20b-grokbot"
MODELS = {
    DEFAULT_MODEL: {
        "repo": "Qwen/Qwen-Image-Edit-2511",
        "revision": "6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9",
        "folder": "Qwen-Image-Edit-2511",
    },
}

ALLOWED = (".safetensors", ".json", ".txt", ".jinja", ".md")
FORBIDDEN = (".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle")
ALLOW_PATTERNS = ["*" + ext for ext in ALLOWED]
IGNORE_PATTERNS = ["*" + ext for ext in FORBIDDEN] + ["*" + ext.upper() for ext in FORBIDDEN]
MAX_HEADER = 100 * 1024 * 1024


def check_safetensors(path):
    name, size = os.path.basename(path), os.path.getsize(path)
    with open(path, "rb") as f:
        length = int.from_bytes(f.read(8), "little")
        if size < 10 or not 2 <= length <= min(MAX_HEADER, size - 8):
            raise RuntimeError("%s is not a .safetensors file" % name)
        raw = f.read(length)
    try:
        if raw[:1] != b"{":
            raise ValueError
        ends = [t["data_offsets"][1] for k, t in json.loads(raw.decode("utf-8")).items() if k != "__metadata__"]
        whole = bool(ends) and 8 + length + max(ends) == size
    except (ValueError, KeyError, IndexError, TypeError, AttributeError, RecursionError):
        raise RuntimeError("%s has a broken header" % name) from None
    if not whole:
        raise RuntimeError("%s is incomplete" % name)


def verify(folder):
    bad, other, good, indexes = [], [], [], []
    for base, _dirs, files in os.walk(folder):
        for name in files:
            path = os.path.join(base, name)
            shown = os.path.relpath(path, folder)
            if name.lower().endswith(FORBIDDEN):
                bad.append(shown)
            elif shown.split(os.sep)[0] == ".cache":
                continue
            elif not name.lower().endswith(ALLOWED):
                other.append(shown)
            elif name.lower().endswith(".safetensors"):
                good.append(path)
            elif name.endswith(".safetensors.index.json"):
                indexes.append(path)
    if bad:
        raise RuntimeError("forbidden pickle weight files: " + ", ".join(sorted(bad)[:10]))
    if other:
        raise RuntimeError("files of a kind that is not allowed: " + ", ".join(sorted(other)[:10]))
    if not os.path.isfile(os.path.join(folder, "model_index.json")):
        raise RuntimeError("there is no model_index.json in " + folder)
    if not good:
        raise RuntimeError("there are no .safetensors files in " + folder)
    for path in sorted(good):
        check_safetensors(path)
    for path in indexes:
        try:
            with open(path, encoding="utf-8") as f:
                parts = set(json.load(f)["weight_map"].values())
        except (ValueError, KeyError, TypeError, AttributeError):
            raise RuntimeError("%s cannot be read" % os.path.relpath(path, folder)) from None
        for part in sorted(parts):
            if os.path.join(os.path.dirname(path), part) not in good:
                raise RuntimeError("%s is missing" % part)
    return len(good)


def main(argv):
    ap = argparse.ArgumentParser(description="Download official Qwen-Image-Edit-2511 weights to the network volume.")
    ap.add_argument("folder", nargs="?", help="target folder (default: model folder in %s)" % DEFAULT_ROOT)
    ap.add_argument("--model", choices=sorted(MODELS), default=DEFAULT_MODEL)
    args = ap.parse_args(argv[1:])
    spec = MODELS[args.model]
    folder = args.folder or os.path.join(os.environ.get("MODEL_ROOT_DIR") or DEFAULT_ROOT, spec["folder"])
    volume = os.path.dirname(os.path.dirname(os.path.abspath(folder)))
    if not os.path.isdir(volume):
        print("FAILED: %s does not exist. Is the network volume attached?" % volume, file=sys.stderr)
        return 1
    from huggingface_hub import snapshot_download
    revision = spec["revision"]
    print("Downloading %s at %s to %s" % (spec["repo"], revision, folder), flush=True)
    snapshot_download(
        repo_id=spec["repo"],
        revision=revision,
        local_dir=folder,
        allow_patterns=ALLOW_PATTERNS,
        ignore_patterns=IGNORE_PATTERNS,
    )
    try:
        count = verify(folder)
    except (RuntimeError, OSError) as e:
        print("FAILED: %s" % e, file=sys.stderr)
        return 1
    print("OK: %d whole .safetensors files, no pickle files" % count)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
