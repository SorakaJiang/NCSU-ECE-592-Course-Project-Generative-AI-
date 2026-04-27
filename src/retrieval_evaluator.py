"""CRAG-style retrieval evaluator wrapper with a deterministic fallback."""
from __future__ import annotations

import os
import re
from typing import Dict, List, Tuple


class CRAGEvaluator:
    def __init__(self, model_path: str, device: str = "cuda"):
        self.device = device
        self.use_model = False
        self.tokenizer = None
        self.model = None

        if os.path.exists(model_path):
            try:
                from .cache import configure_model_cache

                configure_model_cache()
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                self.tokenizer = AutoTokenizer.from_pretrained(model_path)
                self.model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)
                self.model.eval()
                self.use_model = True
            except Exception as exc:
                print(f"WARNING: Could not load CRAG evaluator from {model_path}: {exc}")
                print("Falling back to keyword-overlap scoring.")
        else:
            print(f"WARNING: CRAG evaluator weights not found at {model_path}.")
            print("Falling back to keyword-overlap scoring.")

    def score_passages(self, question: str, passages: List[Dict]) -> List[float]:
        if self.use_model:
            return self._score_with_model(question, passages)
        return self._score_with_overlap(question, passages)

    def _score_with_model(self, question: str, passages: List[Dict]) -> List[float]:
        import torch

        assert self.tokenizer is not None
        assert self.model is not None

        scores: List[float] = []
        for passage in passages:
            text = passage.get("text") or passage.get("content") or ""
            input_text = f"Query: {question} Document: {text} Relevant:"
            inputs = self.tokenizer(input_text, return_tensors="pt", truncation=True, max_length=512)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.inference_mode():
                logits = self.model(**inputs).logits
                if logits.shape[-1] > 1:
                    score = torch.softmax(logits, dim=-1)[0, -1].item()
                else:
                    score = torch.sigmoid(logits[0, 0]).item()
            scores.append(float(score))
        return scores

    def _score_with_overlap(self, question: str, passages: List[Dict]) -> List[float]:
        q_tokens = set(re.findall(r"[a-z0-9]+", question.lower()))
        if not q_tokens:
            return [0.0 for _ in passages]

        scores: List[float] = []
        for passage in passages:
            text = passage.get("text") or passage.get("content") or ""
            p_tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
            scores.append(float(len(q_tokens & p_tokens) / len(q_tokens)))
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
