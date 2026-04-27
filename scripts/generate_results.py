"""Generate LaTeX tables and plots from experiment result JSON files."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_all_results(results_dir: str = "results") -> Dict:
    results_path = Path(results_dir)
    summary_path = results_path / "all_results_summary.json"
    results: Dict = {}
    if summary_path.exists():
        with summary_path.open("r", encoding="utf-8") as f:
            results.update(json.load(f))

    for path in results_path.glob("*.json"):
        if path.name == "all_results_summary.json":
            continue
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        if "metrics" in payload:
            results[path.stem] = payload["metrics"]
    return results


def generate_main_table(results: Dict, output_dir: str = "results/tables") -> None:
    os.makedirs(output_dir, exist_ok=True)
    experiments = [
        ("popqa_vanilla_rag", "Vanilla RAG"),
        ("popqa_crag_t5", "CRAG-style"),
        ("popqa_cross_encoder_no_abstain", "Ours (CE filter)"),
        ("popqa_cross_encoder_with_abstain", "Ours (CE + Abstain)"),
        ("popqa_nli_filter", "Ours (NLI + Abstain)"),
    ]

    latex = [
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{Main results on PopQA. CE = Cross-Encoder.}",
        r"\label{tab:main}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Method & Accuracy $\uparrow$ & F1 $\uparrow$ & Halluc. Rate $\downarrow$ & Abstention \% \\",
        r"\midrule",
    ]

    for key, label in experiments:
        if key not in results:
            continue
        r = results[key]
        latex.append(
            f"{label} & {r['accuracy']:.3f} & {r['f1']:.3f} & "
            f"{r['hallucination_rate']:.3f} & {r['abstention_rate']:.3f} \\\\"
        )

    latex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    out = Path(output_dir) / "main_table.tex"
    out.write_text("\n".join(latex), encoding="utf-8")
    print(f"Saved {out}")


def generate_ablation_table(results: Dict, output_dir: str = "results/tables") -> None:
    os.makedirs(output_dir, exist_ok=True)
    latex = [
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{Ablation study: effect of filtering threshold $\tau$ on PopQA.}",
        r"\label{tab:ablation_tau}",
        r"\begin{tabular}{ccccc}",
        r"\toprule",
        r"$\tau$ & Accuracy & Hallu. Rate & Abstain \% & Precision (ans.) \\",
        r"\midrule",
    ]

    for tau in [0.1, 0.3, 0.5, 0.7, 0.9]:
        key = f"popqa_ablation_tau_{tau}"
        if key in results:
            r = results[key]
            latex.append(
                f"{tau} & {r['accuracy']:.3f} & {r['hallucination_rate']:.3f} & "
                f"{r['abstention_rate']:.3f} & {r.get('precision_no_abstain', 0.0):.3f} \\\\"
            )

    latex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    out = Path(output_dir) / "ablation_tau_table.tex"
    out.write_text("\n".join(latex), encoding="utf-8")
    print(f"Saved {out}")


def generate_ablation_plots(results: Dict, output_dir: str = "results/figures") -> None:
    os.makedirs(output_dir, exist_ok=True)

    tau_values = [0.1, 0.3, 0.5, 0.7, 0.9]
    acc = [results[f"popqa_ablation_tau_{t}"]["accuracy"] for t in tau_values if f"popqa_ablation_tau_{t}" in results]
    hallu = [
        results[f"popqa_ablation_tau_{t}"]["hallucination_rate"]
        for t in tau_values
        if f"popqa_ablation_tau_{t}" in results
    ]
    abst = [
        results[f"popqa_ablation_tau_{t}"]["abstention_rate"]
        for t in tau_values
        if f"popqa_ablation_tau_{t}" in results
    ]
    used_tau = tau_values[: len(acc)]
    if acc:
        fig, ax1 = plt.subplots(figsize=(8, 5))
        ax2 = ax1.twinx()
        ax1.plot(used_tau, acc, "b-o", label="Accuracy", linewidth=2)
        ax1.plot(used_tau, hallu, "r-s", label="Hallucination Rate", linewidth=2)
        ax2.plot(used_tau, abst, "g--^", label="Abstention Rate", linewidth=2)
        ax1.set_xlabel("Filtering Threshold tau")
        ax1.set_ylabel("Accuracy / Hallucination Rate")
        ax2.set_ylabel("Abstention Rate")
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right")
        plt.title("Effect of Filtering Threshold on PopQA")
        plt.tight_layout()
        plt.savefig(Path(output_dir) / "ablation_tau.pdf", dpi=300)
        plt.savefig(Path(output_dir) / "ablation_tau.png", dpi=300)
        plt.close(fig)
        print("Saved ablation_tau.pdf/png")

    topk_values = [1, 3, 5, 10, 20]
    acc_k = [results[f"popqa_ablation_topk_{k}"]["accuracy"] for k in topk_values if f"popqa_ablation_topk_{k}" in results]
    hallu_k = [
        results[f"popqa_ablation_topk_{k}"]["hallucination_rate"]
        for k in topk_values
        if f"popqa_ablation_topk_{k}" in results
    ]
    used_k = topk_values[: len(acc_k)]
    if acc_k:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(used_k, acc_k, "b-o", label="Accuracy", linewidth=2)
        ax.plot(used_k, hallu_k, "r-s", label="Hallucination Rate", linewidth=2)
        ax.set_xlabel("Number of Retrieved Passages (top-k)")
        ax.set_ylabel("Score")
        ax.legend()
        plt.title("Effect of Top-k on PopQA")
        plt.tight_layout()
        plt.savefig(Path(output_dir) / "ablation_topk.pdf", dpi=300)
        plt.savefig(Path(output_dir) / "ablation_topk.png", dpi=300)
        plt.close(fig)
        print("Saved ablation_topk.pdf/png")


def main() -> None:
    results = load_all_results()
    if not results:
        raise SystemExit("No result JSON files found. Run experiments first.")
    generate_main_table(results)
    generate_ablation_table(results)
    generate_ablation_plots(results)
    print("All tables and figures generated.")


if __name__ == "__main__":
    main()
