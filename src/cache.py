"""Model-cache configuration shared by model wrappers and scripts."""
from __future__ import annotations

import os
from pathlib import Path


def configure_model_cache() -> Path:
    root = Path(__file__).resolve().parents[1]
    hf_home = Path(os.environ.get("HF_HOME", root / "models" / "huggingface"))
    os.environ.setdefault("HF_HOME", str(hf_home))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(hf_home / "transformers"))
    os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", str(hf_home / "sentence_transformers"))

    hf_home.mkdir(parents=True, exist_ok=True)
    Path(os.environ["TRANSFORMERS_CACHE"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["SENTENCE_TRANSFORMERS_HOME"]).mkdir(parents=True, exist_ok=True)
    return hf_home

