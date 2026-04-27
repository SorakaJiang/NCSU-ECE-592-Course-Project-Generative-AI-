"""End-to-end experiment pipeline."""
from __future__ import annotations

import json
import os
import time
from typing import Dict, Optional

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, desc=None):
        return iterable

from .config import Config
from .data_loader import count_examples_with_passages, format_for_pipeline, load_eval_data
from .evaluate import compute_metrics
from .evidence_filter import EvidenceFilter, FilterMethod
from .generator import Generator


class ExperimentPipeline:
    def __init__(self, config: Config):
        self.config = config
        self.generator = None

    def _get_generator(self):
        if self.generator is None:
            print("Loading generator model...")
            self.generator = Generator(
                model_name=self.config.generator_model,
                cache_dir=self.config.generator_cache_dir,
                max_input_tokens=self.config.generator_max_input_tokens,
            )
        return self.generator

    def run_experiment(
        self,
        data_path: str,
        filter_method: FilterMethod,
        tau: float = 0.5,
        gamma: float = 0.3,
        top_k: int = 10,
        enable_abstention: bool = True,
        experiment_name: str = "experiment",
        save_predictions: bool = True,
        limit: Optional[int] = None,
        **filter_kwargs,
    ) -> Dict:
        print("\n" + "=" * 60)
        print(f"Running: {experiment_name}")
        print(f"Data: {data_path}")
        print(f"Filter: {filter_method.value}, tau={tau}, gamma={gamma}, top_k={top_k}")
        print(f"Abstention: {enable_abstention}")
        if limit:
            print(f"Limit: first {limit} examples")
        print("=" * 60)

        raw_data = load_eval_data(data_path)
        examples_with_passages = count_examples_with_passages(raw_data)
        data = format_for_pipeline(raw_data, top_k=top_k, limit=limit)
        print(f"Loaded {len(data)} examples ({examples_with_passages} with retrieved passages).")
        if examples_with_passages == 0:
            print(
                "WARNING: No retrieved passages found. Results will not represent RAG. "
                "Use CRAG/Self-RAG preprocessed JSONL with a ctxs field."
            )

        evidence_filter = EvidenceFilter(
            method=filter_method,
            device=self.config.device,
            batch_size=self.config.batch_size,
            model_name=filter_kwargs.pop("model_name", None) or self._default_filter_model(filter_method),
            normalize_scores=self.config.normalize_cross_encoder_scores,
            **filter_kwargs,
        )
        generator = self._get_generator()

        predictions = []
        start_time = time.time()

        for item in tqdm(data, desc=experiment_name):
            question = item["question"]
            passages = item["passages"]
            gold_answers = item["gold_answers"]

            filtered_passages, scores, should_abstain = evidence_filter.apply(
                question,
                passages,
                tau=tau,
                gamma=gamma,
                enable_abstention=enable_abstention,
            )

            if should_abstain:
                predicted_answer = generator.generate_abstention()
                is_abstention = True
            else:
                predicted_answer = generator.generate_answer(
                    question,
                    filtered_passages,
                    max_new_tokens=self.config.generator_max_new_tokens,
                    temperature=self.config.generator_temperature,
                )
                is_abstention = False

            predictions.append(
                {
                    "question": question,
                    "gold_answers": gold_answers,
                    "predicted_answer": predicted_answer,
                    "is_abstention": is_abstention,
                    "num_passages_before_filter": len(passages),
                    "num_passages_after_filter": len(filtered_passages),
                    "passage_scores": [float(s) for s in scores],
                    "max_score": float(max(scores)) if scores else 0.0,
                }
            )

        elapsed = time.time() - start_time
        per_example = elapsed / len(data) if data else 0.0
        print(f"Inference time: {elapsed:.1f}s ({per_example:.2f}s/example)")

        metrics = compute_metrics(predictions)
        metrics.update(
            {
                "inference_time_seconds": elapsed,
                "experiment_name": experiment_name,
                "filter_method": filter_method.value,
                "tau": tau,
                "gamma": gamma,
                "top_k": top_k,
                "enable_abstention": enable_abstention,
                "num_examples": len(data),
                "examples_with_passages": examples_with_passages,
            }
        )

        if save_predictions:
            os.makedirs(self.config.output_dir, exist_ok=True)
            output_path = os.path.join(self.config.output_dir, f"{experiment_name}.json")
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump({"metrics": metrics, "predictions": predictions}, f, indent=2)
            print(f"Saved to {output_path}")

        print(f"\n--- Results: {experiment_name} ---")
        print(f"Accuracy:           {metrics['accuracy']:.4f}")
        print(f"F1:                 {metrics['f1']:.4f}")
        print(f"Hallucination Rate: {metrics['hallucination_rate']:.4f}")
        print(f"Abstention Rate:    {metrics['abstention_rate']:.4f}")
        print(f"Precision no abst.: {metrics.get('precision_no_abstain', 0.0):.4f}")
        return metrics

    def _default_filter_model(self, filter_method: FilterMethod) -> str:
        if filter_method == FilterMethod.CROSS_ENCODER:
            return self.config.cross_encoder_model
        if filter_method == FilterMethod.NLI:
            return self.config.nli_model
        return self.config.crag_evaluator_path
