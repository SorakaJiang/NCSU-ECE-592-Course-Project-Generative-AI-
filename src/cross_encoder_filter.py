"""Evidence filtering with an off-the-shelf sentence-transformers CrossEncoder."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np


class CrossEncoderFilter:
    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str = "cuda",
        batch_size: int = 16,
        normalize_scores: bool = True,
    ):
        from .cache import configure_model_cache

        configure_model_cache()
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, device=device)
        self.batch_size = batch_size
        self.normalize_scores = normalize_scores

    def _normalize(self, scores: np.ndarray) -> np.ndarray:
        if not self.normalize_scores or scores.size == 0:
            return scores
        if scores.min() >= 0.0 and scores.max() <= 1.0:
            return scores
        return 1.0 / (1.0 + np.exp(-scores))

    def score_passages(self, question: str, passages: List[Dict]) -> List[float]:
        if not passages:
            return []
        pairs = [(question, p.get("text") or p.get("content") or "") for p in passages]
        scores = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        scores_array = self._normalize(np.asarray(scores, dtype=float))
        return [float(s) for s in scores_array.tolist()]

    def filter_passages(
        self,
        question: str,
        passages: List[Dict],
        tau: float = 0.5,
        gamma: float = 0.3,
    ) -> Tuple[List[Dict], List[float], bool]:
        scores = self.score_passages(question, passages)
        if not scores:
            return [], [], True

        max_score = max(scores)
        should_abstain = max_score < gamma
        filtered = [
            {**passage, "_relevance_score": float(score)}
            for passage, score in zip(passages, scores)
            if score >= tau
        ]

        if not filtered and not should_abstain:
            best_idx = scores.index(max_score)
            filtered = [{**passages[best_idx], "_relevance_score": float(max_score)}]

        filtered.sort(key=lambda x: x.get("_relevance_score", 0.0), reverse=True)
        return filtered, scores, should_abstain
