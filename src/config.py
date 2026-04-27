"""Central configuration for the RAG evidence-filtering experiments."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from .cache import configure_model_cache


configure_model_cache()


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _first_existing(candidates: List[str]) -> str:
    for candidate in candidates:
        if Path(candidate).exists():
            return candidate
    return candidates[0]


@dataclass
class Config:
    # Paths
    output_dir: str = field(default_factory=lambda: _env("RESULTS_DIR", "results"))
    popqa_data_path: str = field(
        default_factory=lambda: _env(
            "POPQA_DATA_PATH",
            _first_existing(
                [
                    "data/popqa/popqa_longtail_w_gs.jsonl",
                    "data/popqa/popqa_test.jsonl",
                    "data/popqa/test.jsonl",
                ]
            ),
        )
    )
    pubhealth_data_path: str = field(
        default_factory=lambda: _env(
            "PUBHEALTH_DATA_PATH",
            _first_existing(
                [
                    "data/pubhealth/health_claims_processed.jsonl",
                    "data/pubhealth/pubhealth_test.jsonl",
                    "data/pubhealth/test.jsonl",
                ]
            ),
        )
    )

    # Generator
    generator_model: str = field(
        default_factory=lambda: _env("GENERATOR_MODEL", "microsoft/Phi-3-mini-4k-instruct")
    )
    generator_cache_dir: Optional[str] = field(
        default_factory=lambda: os.environ.get("GENERATOR_CACHE_DIR", "models/phi3")
    )
    generator_max_new_tokens: int = int(os.environ.get("GENERATOR_MAX_NEW_TOKENS", "100"))
    generator_temperature: float = float(os.environ.get("GENERATOR_TEMPERATURE", "0.0"))
    generator_max_input_tokens: int = int(os.environ.get("GENERATOR_MAX_INPUT_TOKENS", "2048"))

    # Retrieval
    top_k: int = int(os.environ.get("TOP_K", "10"))

    # Cross-encoder evidence filter
    cross_encoder_model: str = field(
        default_factory=lambda: _env(
            "CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )
    )
    filter_threshold_tau: float = float(os.environ.get("FILTER_TAU", "0.5"))
    abstention_threshold_gamma: float = float(os.environ.get("ABSTENTION_GAMMA", "0.3"))
    normalize_cross_encoder_scores: bool = (
        os.environ.get("NORMALIZE_CE_SCORES", "1").lower() not in {"0", "false", "no"}
    )

    # CRAG baseline
    crag_evaluator_path: str = field(
        default_factory=lambda: _env("CRAG_EVALUATOR_PATH", "models/crag_evaluator")
    )
    crag_upper_threshold: float = float(os.environ.get("CRAG_TAU", "0.592"))

    # NLI filter variant
    nli_model: str = field(default_factory=lambda: _env("NLI_MODEL", "facebook/bart-large-mnli"))
    nli_cache_dir: str = field(default_factory=lambda: _env("NLI_CACHE_DIR", "models/nli"))
    nli_threshold: float = float(os.environ.get("NLI_TAU", "0.5"))

    # Ablations
    tau_values: List[float] = field(default_factory=lambda: [0.1, 0.3, 0.5, 0.7, 0.9])
    gamma_values: List[float] = field(default_factory=lambda: [0.1, 0.2, 0.3, 0.4, 0.5])
    topk_values: List[int] = field(default_factory=lambda: [1, 3, 5, 10, 20])

    # Hardware/runtime
    device: str = field(default_factory=lambda: _env("DEVICE", "cuda"))
    batch_size: int = int(os.environ.get("BATCH_SIZE", "16"))
