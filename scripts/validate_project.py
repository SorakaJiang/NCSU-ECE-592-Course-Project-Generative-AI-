"""Lightweight project validation that avoids loading large models."""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def check(condition: bool, ok: str, bad: str) -> bool:
    if condition:
        print(f"[OK] {ok}")
        return True
    print(f"[WARN] {bad}")
    return False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-data", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(ROOT))

    print(f"Project root: {ROOT}")
    print(f"Python: {sys.version.split()[0]}")
    check(sys.version_info[:2] == (3, 11), "Python 3.11 active", "Recommended Python is 3.11")

    required_paths = [
        "src/config.py",
        "src/pipeline.py",
        "src/evidence_filter.py",
        "scripts/run_all.py",
        "scripts/generate_results.py",
        "requirements.txt",
    ]
    for rel in required_paths:
        check((ROOT / rel).exists(), f"Found {rel}", f"Missing {rel}")

    from src.config import Config
    from src.data_loader import count_examples_with_passages, load_eval_data

    config = Config()
    print(f"Configured PopQA path: {config.popqa_data_path}")
    print(f"Configured PubHealth path: {config.pubhealth_data_path}")

    if not args.skip_data:
        for label, path in [("PopQA", config.popqa_data_path), ("PubHealth", config.pubhealth_data_path)]:
            data_path = ROOT / path
            if not check(data_path.exists(), f"{label} data exists", f"{label} data missing: {data_path}"):
                continue
            raw = load_eval_data(str(data_path))
            with_passages = count_examples_with_passages(raw)
            print(f"{label}: {len(raw)} examples, {with_passages} with retrieved passages")
            check(
                with_passages > 0,
                f"{label} has retrieved passages",
                f"{label} has no retrieved passages; RAG experiments need ctxs/passages",
            )

    optional_modules = ["torch", "transformers", "sentence_transformers", "datasets", "tqdm"]
    for module in optional_modules:
        check(
            importlib.util.find_spec(module) is not None,
            f"Dependency importable: {module}",
            f"Dependency not importable yet: {module}",
        )


if __name__ == "__main__":
    main()

