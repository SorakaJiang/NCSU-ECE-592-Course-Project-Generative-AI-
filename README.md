# Evidence Filtering for RAG Hallucination Reduction

This repository contains the code and experiment artifacts for the NCSU ECE 592
course project **Evidence Filtering for Retrieval-Augmented Generation
Hallucination Reduction**.

The project evaluates whether filtering retrieved evidence before generation can
improve answer accuracy and reduce hallucination on PopQA. It compares vanilla
RAG, a CRAG-style evaluator baseline, cross-encoder evidence filtering, NLI-based
filtering, and several threshold/top-k ablations.

Repository link:
<https://github.com/SorakaJiang/NCSU-ECE-592-Course-Project-Generative-AI->

## Code Organization

```text
.
├── src/                         # Core implementation
│   ├── config.py                # Runtime configuration and environment variables
│   ├── data_loader.py           # JSONL input loading and schema normalization
│   ├── generator.py             # Phi-3 generator wrapper
│   ├── evidence_filter.py       # Unified filtering interface
│   ├── cross_encoder_filter.py  # Cross-encoder evidence relevance scorer
│   ├── nli_filter.py            # NLI entailment filter
│   ├── pipeline.py              # End-to-end experiment pipeline
│   ├── evaluate.py              # Accuracy, F1, hallucination, abstention metrics
│   └── retrieval_evaluator.py   # CRAG-style retrieval evaluator fallback
├── scripts/                     # Setup, preprocessing, running, and reporting scripts
│   ├── 00_setup.sh              # Create conda env and install dependencies
│   ├── 01_download_data.sh      # Download/prepare data and model assets
│   ├── convert_crag_data.py     # Convert CRAG PopQA text data into JSONL with ctxs
│   ├── prefetch_generator.py    # Download generator weights before parallel runs
│   ├── run_all.py               # Main experiment matrix runner
│   ├── run_4xa6000.sh           # Four-GPU launch script used for final experiments
│   ├── run_server_A.sh          # Legacy split-run script for server A
│   ├── run_server_B.sh          # Legacy split-run script for server B
│   ├── generate_results.py      # Generate LaTeX tables and plots from JSON results
│   ├── smoke_test.py            # Fast dummy-generator sanity check
│   └── validate_project.py      # Validate files, imports, and data availability
├── data/
│   ├── popqa/                   # PopQA JSONL files used by the final run
│   └── smoke/                   # Tiny smoke-test dataset
├── results/                     # Final experiment outputs
│   ├── *.json                   # Metrics plus per-example predictions
│   ├── tables/                  # Generated LaTeX tables
│   └── figures/                 # Generated ablation plots
├── analysis_artifacts/          # Compact summaries for report writing
│   ├── metrics_summary.csv      # One-row-per-experiment metric table
│   ├── metrics_summary.json     # JSON version of the compact summary
│   └── README_FOR_ANALYSIS.md   # Notes for downstream report analysis
├── IMPLEMENTATION_GUIDE.md      # Detailed implementation notes
├── requirements.txt             # Python package dependencies
└── ECE592_Final_Report_Jingxia_Jiang.pdf
```

Large model caches are intentionally excluded from git. They are downloaded under
`models/` when the setup and run scripts are executed.

## Required Software

The final experiments were run on a Linux machine with four NVIDIA A6000-class
GPUs. The scripts also support smaller smoke tests on CPU/GPU.

Required:

- Conda or Miniconda
- Python 3.11
- CUDA-capable PyTorch
- Git

The tested Blackwell-compatible setup uses PyTorch CUDA 13.0 wheels:

```bash
python -m pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 \
  --index-url https://download.pytorch.org/whl/cu130
```

All other Python dependencies are listed in `requirements.txt`.

## Installation

From the repository root:

```bash
bash scripts/00_setup.sh
conda activate rag-filter
```

This creates the `rag-filter` conda environment, installs PyTorch, installs
`requirements.txt`, and runs a lightweight validation step.

## Data Preparation

The final reported PopQA run uses:

```text
data/popqa/popqa_longtail_w_gs.jsonl
```

That file is included in this repository to make the exact final experiment
reproducible. To download fallback data and model assets from scratch:

```bash
bash scripts/01_download_data.sh --popqa-only
```

If using CRAG-formatted PopQA text files, convert them with:

```bash
python scripts/convert_crag_data.py \
  --input /tmp/CRAG/data/popqa/test_popqa.txt \
  --source-list /tmp/CRAG/data/popqa/sources \
  --hf-popqa data/popqa/popqa_test.jsonl \
  --output data/popqa/popqa_longtail_w_gs.jsonl
```

Validate the project and active data file:

```bash
python scripts/validate_project.py
```

## Input Format

Experiment inputs are JSONL files: one JSON object per example. The loader accepts
several common field names, then normalizes them internally.

Minimum useful schema:

```json
{
  "question": "What is Henry Feilden's occupation?",
  "answers": ["politician", "political leader"],
  "ctxs": [
    {
      "title": "",
      "text": "Henry Master Feilden ... was an English Conservative Party politician.",
      "score": 1.0
    }
  ]
}
```

Accepted question fields include `question`, `claim`, or `query`. Accepted answer
fields include `answers`, `gold_answers`, `possible_answers`, `answer`, `label`,
or `obj`. Accepted passage fields include `ctxs`, `contexts`, `passages`,
`retrieved_passages`, `docs`, or `documents`.

## Running Instructions

### 1. Quick Smoke Test

Use this before running large models:

```bash
python scripts/smoke_test.py
```

Expected output:

- Console metrics for a tiny dummy run
- `results/smoke_dummy.json`

The smoke result is only a sanity check and is not used in the final report.

### 2. Prefetch the Generator

Before launching parallel GPU jobs, download the generator once:

```bash
python scripts/prefetch_generator.py
```

Default generator:

```text
microsoft/Phi-3-mini-4k-instruct
```

To use a different generator:

```bash
GENERATOR_MODEL=microsoft/Phi-3-medium-4k-instruct \
GENERATOR_CACHE_DIR=models/phi3-medium \
python scripts/prefetch_generator.py
```

### 3. Full Four-GPU Experiment

The final project results were produced with:

```bash
bash scripts/run_4xa6000.sh
```

This script uses GPUs `0,1,2,3` and splits the experiment matrix into:

- GPU 0: main baselines and cross-encoder methods
- GPU 1: tau threshold ablation
- GPU 2: top-k ablation
- GPU 3: gamma ablation and NLI filter

For a short real-model trial:

```bash
bash scripts/run_4xa6000.sh --limit 5
```

### 4. Run Individual Experiment Groups

The main runner can also be called directly:

```bash
python -m scripts.run_all --job-group main --dataset popqa --gpu 0
python -m scripts.run_all --job-group tau --dataset popqa --gpu 1
python -m scripts.run_all --job-group topk --dataset popqa --gpu 2
python -m scripts.run_all --job-group gamma --dataset popqa --gpu 3
python -m scripts.run_all --job-group nli --dataset popqa --gpu 3
```

Useful flags:

- `--limit N`: run only the first `N` examples.
- `--skip-existing`: reuse existing result JSON files.
- `--output-dir PATH`: write outputs to a different directory.
- `--device cpu`: force CPU execution for debugging.

### 5. Generate Tables and Figures

After experiments finish:

```bash
python scripts/generate_results.py
```

Expected outputs:

```text
results/tables/main_table.tex
results/tables/ablation_tau_table.tex
results/figures/ablation_tau.png
results/figures/ablation_tau.pdf
results/figures/ablation_topk.png
results/figures/ablation_topk.pdf
```

## Output Format

Each experiment writes a JSON file under `results/`.

Example:

```text
results/popqa_cross_encoder_with_abstain.json
```

Top-level structure:

```json
{
  "metrics": {
    "accuracy": 0.5868,
    "f1": 0.2818,
    "hallucination_rate": 0.3188,
    "abstention_rate": 0.0944,
    "precision_no_abstain": 0.6480,
    "num_examples": 1399
  },
  "predictions": [
    {
      "question": "...",
      "gold_answers": ["..."],
      "predicted_answer": "...",
      "is_abstention": false,
      "num_passages_before_filter": 10,
      "num_passages_after_filter": 8,
      "passage_scores": [0.99, 0.87],
      "max_score": 0.99
    }
  ]
}
```

For quick analysis without opening every JSON file, use:

```text
analysis_artifacts/metrics_summary.csv
```

## Final Results Snapshot

The final PopQA main results using `microsoft/Phi-3-mini-4k-instruct` were:

| Method | Accuracy | F1 | Hallucination Rate | Abstention Rate |
| --- | ---: | ---: | ---: | ---: |
| Vanilla RAG | 0.529 | 0.247 | 0.418 | 0.053 |
| CRAG-style | 0.441 | 0.217 | 0.335 | 0.224 |
| Ours (CE filter) | 0.587 | 0.282 | 0.319 | 0.094 |
| Ours (CE + Abstain) | 0.587 | 0.282 | 0.319 | 0.094 |
| Ours (NLI + Abstain) | 0.076 | 0.035 | 0.069 | 0.854 |

The cross-encoder filter improves accuracy over vanilla RAG while reducing the
hallucination rate, which is the main empirical finding used in the final report.

## Reproducing the Submitted Results

To reproduce the final result artifacts from a fresh clone:

```bash
git clone https://github.com/SorakaJiang/NCSU-ECE-592-Course-Project-Generative-AI-.git
cd NCSU-ECE-592-Course-Project-Generative-AI-
bash scripts/00_setup.sh
conda activate rag-filter
python scripts/validate_project.py
python scripts/prefetch_generator.py
bash scripts/run_4xa6000.sh
python scripts/generate_results.py
```

For machines with fewer GPUs, run the `scripts.run_all` groups one at a time and
adjust `--gpu` or `--device` accordingly.
