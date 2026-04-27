"""Download the configured generator model without loading it into GPU memory."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None, help="Defaults to Config.generator_model.")
    parser.add_argument("--cache-dir", default=None, help="Defaults to Config.generator_cache_dir.")
    return parser.parse_args()


def main() -> None:
    from huggingface_hub import snapshot_download

    from src.config import Config

    args = parse_args()
    config = Config()
    model_name = args.model or config.generator_model
    cache_dir = args.cache_dir or config.generator_cache_dir

    print(f"Downloading generator repository: {model_name}")
    print(f"Cache dir: {cache_dir}")
    snapshot_download(
        repo_id=model_name,
        cache_dir=cache_dir,
        resume_download=True,
    )
    print("Generator prefetch complete.")


if __name__ == "__main__":
    main()

