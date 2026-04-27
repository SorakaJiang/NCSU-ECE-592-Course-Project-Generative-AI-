"""Unified interface for evidence filtering strategies."""
from __future__ import annotations

from enum import Enum
from typing import Dict, List, Tuple


class FilterMethod(Enum):
    NONE = "none"
    CROSS_ENCODER = "cross_encoder"
    NLI = "nli"
    CRAG_T5 = "crag_t5"


class EvidenceFilter:
    def __init__(self, method: FilterMethod, device: str = "cuda", **kwargs):
        self.method = method

        if method == FilterMethod.NONE:
            self.filter = None
        elif method == FilterMethod.CROSS_ENCODER:
            from .cross_encoder_filter import CrossEncoderFilter

            self.filter = CrossEncoderFilter(
                model_name=kwargs.get("model_name", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
                device=device,
                batch_size=kwargs.get("batch_size", 16),
                normalize_scores=kwargs.get("normalize_scores", True),
            )
        elif method == FilterMethod.NLI:
            from .nli_filter import NLIFilter

            self.filter = NLIFilter(
                model_name=kwargs.get("model_name", "facebook/bart-large-mnli"),
                device=device,
                cache_dir=kwargs.get("cache_dir"),
            )
        elif method == FilterMethod.CRAG_T5:
            from .retrieval_evaluator import CRAGEvaluator

            self.filter = CRAGEvaluator(
                model_path=kwargs.get("model_path", "models/crag_evaluator"),
                device=device,
            )
        else:
            raise ValueError(f"Unknown filter method: {method}")

    def apply(
        self,
        question: str,
        passages: List[Dict],
        tau: float = 0.5,
        gamma: float = 0.3,
        enable_abstention: bool = True,
    ) -> Tuple[List[Dict], List[float], bool]:
        if self.method == FilterMethod.NONE:
            return passages, [1.0] * len(passages), False

        filtered, scores, should_abstain = self.filter.filter_passages(
            question, passages, tau=tau, gamma=gamma
        )
        if not enable_abstention:
            should_abstain = False
        return filtered, scores, should_abstain
