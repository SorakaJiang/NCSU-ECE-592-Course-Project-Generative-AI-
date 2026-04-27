"""Evidence filtering with an NLI model."""
from __future__ import annotations

from typing import Dict, List, Tuple


class NLIFilter:
    def __init__(
        self,
        model_name: str = "facebook/bart-large-mnli",
        device: str = "cuda",
        cache_dir: str | None = None,
    ):
        from .cache import configure_model_cache

        configure_model_cache()
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name, cache_dir=cache_dir).to(device)
        self.model.eval()
        self.device = device

    def score_passages(self, question: str, passages: List[Dict]) -> List[float]:
        scores: List[float] = []
        hypothesis = f"This passage answers the question: {question}"

        for passage in passages:
            premise = passage.get("text") or passage.get("content") or ""
            inputs = self.tokenizer(
                premise,
                hypothesis,
                return_tensors="pt",
                truncation=True,
                max_length=512,
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with self.torch.inference_mode():
                logits = self.model(**inputs).logits
                probs = self.torch.softmax(logits, dim=-1)
                scores.append(float(probs[0, 2].item()))
        return scores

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
