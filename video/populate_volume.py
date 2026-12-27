#!/usr/bin/env python3
"""Puts the official Wan2.2-TI2V-5B-Diffusers weights on the network volume, once. See README.md.

    python populate_volume.py [folder]

A pod has the volume at /workspace, a Serverless worker at /runpod-volume, so on a pod the folder must be given.
Only Wan-AI's own repository is used, no pickle file is downloaded, and the result is checked. It exits with 1 if the check fails.
"""
import os
import sys

REPO_ID = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
DEFAULT_DIR = "/runpod-volume/models/Wan2.2-TI2V-5B-Diffusers"
FORBIDDEN = (".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle")     # loading one of these can run code that is hidden in it
IGNORE_PATTERNS = ["*" + ext for ext in FORBIDDEN] + ["*" + ext.upper() for ext in FORBIDDEN]


def verify(folder):
    """The number of .safetensors files. Raises RuntimeError if there is none or if any forbidden file is there."""
    bad, good = [], 0
    for base, _dirs, files in os.walk(folder):
        for name in files:
            if name.lower().endswith(FORBIDDEN):
                bad.append(os.path.relpath(os.path.join(base, name), folder))
            good += name.lower().endswith(".safetensors")
    if bad:
        raise RuntimeError("forbidden pickle weight files: " + ", ".join(sorted(bad)[:10]))
    if not good:
        raise RuntimeError("there are no .safetensors files in " + folder)
    return good


def main(argv):
    folder = argv[1] if len(argv) > 1 else os.environ.get("WAN_MODEL_DIR") or DEFAULT_DIR
    volume = os.path.dirname(os.path.dirname(os.path.abspath(folder)))
    if not os.path.isdir(volume):
        print("FAILED: %s does not exist. Is the network volume attached?" % volume, file=sys.stderr)
        return 1
    from huggingface_hub import HfApi, snapshot_download
    revision = HfApi().model_info(REPO_ID).sha            # one fixed state of the repository, printed for the record
    print("Downloading %s at %s to %s" % (REPO_ID, revision, folder), flush=True)
    snapshot_download(repo_id=REPO_ID, revision=revision, local_dir=folder, ignore_patterns=IGNORE_PATTERNS)
    try:
        count = verify(folder)
    except RuntimeError as e:
        print("FAILED: %s" % e, file=sys.stderr)
        return 1
    print("OK: %d .safetensors files, no pickle files" % count)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
