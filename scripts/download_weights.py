#!/usr/bin/env python3
"""
Download the pretrained baseline DeepGPS-3D weights from the Hugging Face Hub.

The baseline checkpoint (best_model.pth) is hosted at:
    https://huggingface.co/migi-null/DeepGPS-3D

Usage:
    python scripts/download_weights.py                       # -> weights/best_model.pth
    python scripts/download_weights.py --output my/path.pth
    python scripts/download_weights.py --repo-id migi-null/DeepGPS-3D --filename best_model.pth
"""
import argparse
import os
import shutil
import sys


DEFAULT_REPO_ID = "migi-null/DeepGPS-3D"
DEFAULT_FILENAME = "best_model.pth"


def parse_args():
    p = argparse.ArgumentParser(description="Download baseline DeepGPS-3D weights from Hugging Face.")
    p.add_argument("--repo-id", default=DEFAULT_REPO_ID, help="Hugging Face model repo id.")
    p.add_argument("--filename", default=DEFAULT_FILENAME, help="File to download from the repo.")
    p.add_argument("--output", default=os.path.join("weights", "best_model.pth"),
                   help="Local destination path for the checkpoint.")
    p.add_argument("--revision", default=None, help="Optional git revision/branch/tag.")
    return p.parse_args()


def main():
    args = parse_args()
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        sys.exit("huggingface_hub is required. Install it with: pip install huggingface_hub")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    # Allow mirrors via the HF_ENDPOINT environment variable.
    print(f"Downloading {args.filename} from {args.repo_id} ...")
    cached_path = hf_hub_download(
        repo_id=args.repo_id,
        filename=args.filename,
        revision=args.revision,
    )

    # Copy out of the HF cache to the requested location.
    if os.path.abspath(cached_path) != os.path.abspath(args.output):
        shutil.copyfile(cached_path, args.output)
    print(f"Saved checkpoint to: {args.output}")


if __name__ == "__main__":
    main()
