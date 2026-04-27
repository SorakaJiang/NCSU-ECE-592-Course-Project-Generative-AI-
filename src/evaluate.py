"""Evaluation metrics for answer accuracy, hallucination rate, and abstention."""
from __future__ import annotations

import re
import string
from collections import Counter
from typing import Dict, List


def normalize_answer(s: str) -> str:
    s = str(s).lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = s.translate(str.maketrans("", "", string.punctuation))
    return " ".join(s.split()).strip()


def is_abstention_text(prediction: str) -> bool:
    return normalize_answer(prediction) in {"i dont know", "unknown", "cannot answer", ""}


def exact_match(prediction: str, gold_answers: List[str]) -> bool:
    pred_normalized = normalize_answer(prediction)
    if not pred_normalized:
        return False
    for gold in gold_answers:
        gold_normalized = normalize_answer(gold)
        if gold_normalized and (gold_normalized in pred_normalized or pred_normalized in gold_normalized):
            return True
    return False


def token_f1(prediction: str, gold_answers: List[str]) -> float:
    pred_tokens = normalize_answer(prediction).split()
    if not pred_tokens:
        return 0.0

    best_f1 = 0.0
    for gold in gold_answers:
        gold_tokens = normalize_answer(gold).split()
        if not gold_tokens:
            continue

        common = Counter(pred_tokens) & Counter(gold_tokens)
        num_common = sum(common.values())
        if num_common == 0:
            continue

        precision = num_common / len(pred_tokens)
        recall = num_common / len(gold_tokens)
        best_f1 = max(best_f1, 2 * precision * recall / (precision + recall))
    return best_f1


def compute_metrics(predictions: List[Dict]) -> Dict:
    n = len(predictions)
    if n == 0:
        return {
            "accuracy": 0.0,
            "f1": 0.0,
            "hallucination_rate": 0.0,
            "abstention_rate": 0.0,
            "precision_no_abstain": 0.0,
            "num_answered": 0,
            "num_abstained": 0,
            "num_hallucinated": 0,
            "num_correct": 0,
        }

    em_scores: List[int] = []
    f1_scores: List[float] = []
    em_no_abstain: List[int] = []
    abstentions = 0
    hallucinations = 0

    for pred in predictions:
        answer = str(pred.get("predicted_answer", ""))
        gold = [str(g) for g in pred.get("gold_answers", [])]
        is_abstain = bool(pred.get("is_abstention", False)) or is_abstention_text(answer)

        if is_abstain:
            abstentions += 1
            em_scores.append(0)
            f1_scores.append(0.0)
            continue

        em = exact_match(answer, gold)
        f1 = token_f1(answer, gold)
        em_scores.append(int(em))
        f1_scores.append(f1)
        em_no_abstain.append(int(em))
        if not em:
            hallucinations += 1

    answered = n - abstentions
    return {
        "accuracy": sum(em_scores) / n,
        "f1": sum(f1_scores) / n,
        "hallucination_rate": hallucinations / n,
        "abstention_rate": abstentions / n,
        "precision_no_abstain": (sum(em_no_abstain) / answered) if answered else 0.0,
        "num_answered": answered,
        "num_abstained": abstentions,
        "num_hallucinated": hallucinations,
        "num_correct": sum(em_scores),
    }

