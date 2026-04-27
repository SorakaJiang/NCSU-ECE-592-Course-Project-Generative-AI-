"""Download data and model assets for the project."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
HF_HOME = ROOT / "models" / "huggingface"
os.environ.setdefault("HF_HOME", str(HF_HOME))
os.environ.setdefault("TRANSFORMERS_CACHE", str(HF_HOME / "transformers"))
os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", str(HF_HOME / "sentence_transformers"))


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def try_copy_crag_eval_data() -> None:
    target = Path("/tmp/CRAG")
    if not target.exists():
        print("Cloning CRAG into /tmp/CRAG...")
        subprocess.run(
            ["git", "clone", "https://github.com/HuskyInSalt/CRAG.git", str(target)],
            check=False,
        )

    if not target.exists():
        print("CRAG clone was not available; continuing with fallback dataset download.")
        return

    copied = 0
    for src in target.rglob("*.jsonl"):
        name = src.name.lower()
        if "popqa" in name:
            dst = ROOT / "data" / "popqa" / src.name
        elif "pubhealth" in name or "health" in name:
            dst = ROOT / "data" / "pubhealth" / src.name
        else:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        print(f"Copied {src} -> {dst}")
        copied += 1

    if copied == 0:
        print("No obvious PopQA/PubHealth JSONL files found inside the CRAG clone.")


def download_popqa_fallback() -> None:
    from datasets import load_dataset

    print("Downloading HuggingFace PopQA fallback...")
    ds = load_dataset("akariasai/PopQA", split="test")
    out = ROOT / "data" / "popqa" / "popqa_test.jsonl"
    count = write_jsonl(out, (dict(item) for item in ds))
    print(f"Wrote {count} PopQA examples to {out}")
    print("NOTE: This fallback may not include retrieved ctxs passages.")


def download_pubhealth_fallback() -> None:
    from datasets import load_dataset

    candidates = [
        ("health_fact", "pubhealth"),
        ("ImperialCollegeLondon/health_fact", "pubhealth"),
    ]
    for dataset_name, config_name in candidates:
        try:
            print(f"Trying PubHealth fallback: {dataset_name} / {config_name}")
            ds = load_dataset(dataset_name, config_name, split="test")
            out = ROOT / "data" / "pubhealth" / "pubhealth_test.jsonl"
            count = write_jsonl(out, (dict(item) for item in ds))
            print(f"Wrote {count} PubHealth examples to {out}")
            print("NOTE: This fallback may not include retrieved ctxs passages.")
            return
        except Exception as exc:
            print(f"Could not load {dataset_name}/{config_name}: {exc}")
    print("PubHealth fallback download failed. Use a CRAG/Self-RAG processed JSONL if available.")


def download_models() -> None:
    from sentence_transformers import CrossEncoder
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    models = ROOT / "models"
    models.mkdir(parents=True, exist_ok=True)

    print("Downloading Phi-3-mini tokenizer files...")
    AutoTokenizer.from_pretrained(
        "microsoft/Phi-3-mini-4k-instruct",
        cache_dir=str(models / "phi3"),
        trust_remote_code=True,
    )
    print("The full Phi-3 model weights will download on first experiment run if absent.")

    print("Downloading cross-encoder...")
    CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    print("Downloading NLI model...")
    AutoTokenizer.from_pretrained("facebook/bart-large-mnli", cache_dir=str(models / "nli"))
    AutoModelForSequenceClassification.from_pretrained(
        "facebook/bart-large-mnli",
        cache_dir=str(models / "nli"),
    )

    print("Model downloads complete.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-data", action="store_true")
    parser.add_argument("--skip-models", action="store_true")
    parser.add_argument("--no-crag-clone", action="store_true")
    parser.add_argument("--popqa-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.skip_data:
        if not args.no_crag_clone:
            try_copy_crag_eval_data()
        download_popqa_fallback()
        if not args.popqa_only:
            download_pubhealth_fallback()

    if not args.skip_models:
        download_models()


if __name__ == "__main__":
    main()
