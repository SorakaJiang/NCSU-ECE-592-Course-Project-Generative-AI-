"""Run the experiment matrix.

Examples:
    python -m scripts.run_all --server B --dataset popqa --gpu 0 --limit 5
    python -m scripts.run_all --server A --dataset popqa --gpu 0 --skip-existing
    python -m scripts.run_all --job-group main --dataset popqa --gpu 0 --skip-existing
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", choices=["A", "B", "all"], default="all")
    parser.add_argument(
        "--job-group",
        choices=["auto", "all", "main", "tau", "topk", "gamma", "nli"],
        default="auto",
        help="Split the experiment matrix for multi-GPU launches. 'auto' preserves --server behavior.",
    )
    parser.add_argument("--dataset", choices=["popqa", "pubhealth", "both"], default="popqa")
    parser.add_argument("--gpu", type=int, default=None, help="Physical GPU id for CUDA_VISIBLE_DEVICES.")
    parser.add_argument("--device", default=None, help="Override Config.device, e.g. cuda or cpu.")
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N examples.")
    parser.add_argument("--skip-existing", action="store_true", help="Reuse existing result JSON files.")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--no-summary",
        action="store_true",
        help="Do not write all_results_summary.json. Useful for parallel multi-GPU launches.",
    )
    return parser.parse_args()


def load_existing_metrics(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    return payload["metrics"] if "metrics" in payload else payload


def print_summary(all_results: Dict[str, Dict]) -> None:
    if not all_results:
        print("No experiments were run.")
        return

    print("\n" + "=" * 100)
    print(f"{'Experiment':<45} {'Acc':>8} {'F1':>8} {'Hallu%':>8} {'Abst%':>8} {'Prec':>8}")
    print("=" * 100)
    for name, result in all_results.items():
        print(
            f"{name:<45} {result['accuracy']:>8.4f} {result['f1']:>8.4f} "
            f"{result['hallucination_rate']:>8.4f} {result['abstention_rate']:>8.4f} "
            f"{result.get('precision_no_abstain', 0.0):>8.4f}"
        )


def job_group_for_args(server: str, job_group: str) -> str:
    if job_group != "auto":
        return job_group
    if server == "all":
        return "all"
    return server


def main() -> None:
    args = parse_args()
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    from src.config import Config
    from src.evidence_filter import FilterMethod
    from src.pipeline import ExperimentPipeline

    config = Config()
    if args.device:
        config.device = args.device
    if args.output_dir:
        config.output_dir = args.output_dir

    active_group = job_group_for_args(args.server, args.job_group)
    pipeline = ExperimentPipeline(config)

    datasets: List[Tuple[str, str]] = []
    if args.dataset in {"popqa", "both"}:
        datasets.append(("popqa", config.popqa_data_path))
    if args.dataset in {"pubhealth", "both"}:
        datasets.append(("pubhealth", config.pubhealth_data_path))

    all_results: Dict[str, Dict] = {}

    for dataset_name, data_path in datasets:
        if not Path(data_path).exists():
            print(f"WARNING: Skipping {dataset_name}; data file not found: {data_path}")
            continue

        print("\n" + "#" * 60)
        print(f"# Dataset: {dataset_name}")
        print("#" * 60)

        jobs = []
        if active_group in {"A", "all", "main"}:
            jobs.extend(
                [
                    (
                        f"{dataset_name}_vanilla_rag",
                        dict(
                            data_path=data_path,
                            filter_method=FilterMethod.NONE,
                            top_k=10,
                            enable_abstention=False,
                        ),
                    ),
                    (
                        f"{dataset_name}_crag_t5",
                        dict(
                            data_path=data_path,
                            filter_method=FilterMethod.CRAG_T5,
                            tau=config.crag_upper_threshold,
                            gamma=0.3,
                            top_k=10,
                            enable_abstention=False,
                            model_path=config.crag_evaluator_path,
                        ),
                    ),
                ]
            )

        if active_group in {"B", "all", "main"}:
            jobs.extend(
                [
                    (
                        f"{dataset_name}_cross_encoder_no_abstain",
                        dict(
                            data_path=data_path,
                            filter_method=FilterMethod.CROSS_ENCODER,
                            tau=0.5,
                            gamma=0.3,
                            top_k=10,
                            enable_abstention=False,
                            model_name=config.cross_encoder_model,
                        ),
                    ),
                    (
                        f"{dataset_name}_cross_encoder_with_abstain",
                        dict(
                            data_path=data_path,
                            filter_method=FilterMethod.CROSS_ENCODER,
                            tau=0.5,
                            gamma=0.3,
                            top_k=10,
                            enable_abstention=True,
                            model_name=config.cross_encoder_model,
                        ),
                    ),
                ]
            )

        if active_group in {"A", "all", "topk"}:
            for top_k in config.topk_values:
                jobs.append(
                    (
                        f"{dataset_name}_ablation_topk_{top_k}",
                        dict(
                            data_path=data_path,
                            filter_method=FilterMethod.CROSS_ENCODER,
                            tau=0.5,
                            gamma=0.3,
                            top_k=top_k,
                            enable_abstention=True,
                            model_name=config.cross_encoder_model,
                        ),
                    )
                )

        if active_group in {"A", "all", "gamma"}:
            for gamma in config.gamma_values:
                jobs.append(
                    (
                        f"{dataset_name}_ablation_gamma_{gamma}",
                        dict(
                            data_path=data_path,
                            filter_method=FilterMethod.CROSS_ENCODER,
                            tau=0.5,
                            gamma=gamma,
                            top_k=10,
                            enable_abstention=True,
                            model_name=config.cross_encoder_model,
                        ),
                    )
                )

        if active_group in {"B", "all", "nli"}:
            jobs.extend(
                [
                    (
                        f"{dataset_name}_nli_filter",
                        dict(
                            data_path=data_path,
                            filter_method=FilterMethod.NLI,
                            tau=config.nli_threshold,
                            gamma=0.3,
                            top_k=10,
                            enable_abstention=True,
                            model_name=config.nli_model,
                            cache_dir=config.nli_cache_dir,
                        ),
                    ),
                ]
            )

        if active_group in {"B", "all", "tau"}:
            for tau in config.tau_values:
                jobs.append(
                    (
                        f"{dataset_name}_ablation_tau_{tau}",
                        dict(
                            data_path=data_path,
                            filter_method=FilterMethod.CROSS_ENCODER,
                            tau=tau,
                            gamma=0.3,
                            top_k=10,
                            enable_abstention=True,
                            model_name=config.cross_encoder_model,
                        ),
                    )
                )

        for experiment_name, kwargs in jobs:
            result_path = Path(config.output_dir) / f"{experiment_name}.json"
            if args.skip_existing and result_path.exists():
                print(f"Skipping existing result: {result_path}")
                all_results[experiment_name] = load_existing_metrics(result_path)
                continue

            result = pipeline.run_experiment(
                experiment_name=experiment_name,
                limit=args.limit,
                **kwargs,
            )
            all_results[experiment_name] = result

    Path(config.output_dir).mkdir(parents=True, exist_ok=True)
    if args.no_summary:
        print_summary(all_results)
    else:
        summary_path = Path(config.output_dir) / "all_results_summary.json"
        if summary_path.exists():
            try:
                with summary_path.open("r", encoding="utf-8") as f:
                    merged_results = json.load(f)
            except json.JSONDecodeError:
                merged_results = {}
        else:
            merged_results = {}
        merged_results.update(all_results)
        with summary_path.open("w", encoding="utf-8") as f:
            json.dump(merged_results, f, indent=2)
        print(f"\nAll results summary saved to {summary_path}")
        print_summary(merged_results)


if __name__ == "__main__":
    main()
