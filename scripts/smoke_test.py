"""Fast end-to-end smoke test with a dummy generator and tiny local data."""
from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class DummyGenerator:
    def generate_answer(self, question, passages, max_new_tokens=100, temperature=0.0):
        if "capital" in question.lower():
            return "Paris"
        return "I don't know."

    def generate_abstention(self):
        return "I don't know."


def main() -> None:
    from src.config import Config
    from src.evidence_filter import FilterMethod
    from src.pipeline import ExperimentPipeline

    smoke_path = ROOT / "data" / "smoke" / "smoke_eval.jsonl"
    smoke_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "question": "What is the capital of France?",
            "answers": ["Paris"],
            "ctxs": [{"title": "France", "text": "Paris is the capital of France."}],
        },
        {
            "question": "What is the capital of Spain?",
            "answers": ["Madrid"],
            "ctxs": [{"title": "Spain", "text": "Madrid is the capital of Spain."}],
        },
    ]
    with smoke_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    config = Config()
    config.output_dir = "results"
    config.device = "cpu"
    pipeline = ExperimentPipeline(config)
    pipeline.generator = DummyGenerator()
    metrics = pipeline.run_experiment(
        data_path=str(smoke_path),
        filter_method=FilterMethod.NONE,
        top_k=2,
        enable_abstention=False,
        experiment_name="smoke_dummy",
        limit=2,
    )

    assert metrics["num_examples"] == 2
    assert metrics["accuracy"] == 0.5
    print("Smoke test passed.")


if __name__ == "__main__":
    main()

