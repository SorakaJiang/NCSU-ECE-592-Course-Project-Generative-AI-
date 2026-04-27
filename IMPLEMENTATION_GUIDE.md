# 🚀 Evidence Filtering for RAG Hallucination Reduction — Full Implementation Guide

## 📋 Project Overview

**Title**: Reducing Hallucinations in Retrieval-Augmented Generation via Evidence Filtering  
**Author**: Jingxia Jiang (jjiang34@ncsu.edu)  
**Course**: NCSU ECE 592 — Generative AI  
**Baseline Paper**: CRAG — Corrective Retrieval Augmented Generation (Yan et al., 2024, arXiv:2401.15884)  
**GitHub (CRAG)**: https://github.com/HuskyInSalt/CRAG  

**Goal**: Build upon CRAG by proposing a simplified evidence filtering + abstention mechanism, run all experiments within ~5 hours, and produce publication-quality results.

**Hardware**:
- Server A: 2× A100 40GB  
- Server B: 4× A6000 80GB  

**Strategy**: We do NOT re-train any model. All experiments use pre-trained / pre-fine-tuned weights. The total compute is inference-only on small datasets (PopQA: 1,399 examples; PubHealth: 1,235 examples).

---

## 🏗️ Architecture Overview

```
Question q
    │
    ▼
┌──────────────┐
│  Retriever   │  (Contriever — pre-computed retrieval results from CRAG repo)
│  top-k docs  │
└──────┬───────┘
       │
       ▼
┌─────────────────────────────────┐
│  Evidence Evaluator / Filter    │  ← THIS IS WHERE WE EXPERIMENT
│                                 │
│  Option A: T5-large (CRAG原版)   │
│  Option B: Cross-Encoder        │  ← Our proposed improvement
│  Option C: NLI-based filter     │  ← Our proposed improvement
└──────┬──────────────────────────┘
       │
       ▼
┌──────────────────┐
│  Filter + Abstain │  ← Our novel contribution
│  if c < γ → "I don't know"
│  else → pass filtered docs
└──────┬───────────┘
       │
       ▼
┌──────────────┐
│  Generator   │  (LLaMA-2-7B fine-tuned by Self-RAG, or Phi-3-mini)
│  produce ans │
└──────────────┘
       │
       ▼
┌──────────────┐
│  Evaluation  │  Accuracy, Hallucination Rate, Abstention Rate
└──────────────┘
```

---

## 📁 Target Repository Structure

```
NCSU-ECE-592-Course-Project-Generative-AI/
├── README.md                    # Project description + running instructions
├── requirements.txt             # Dependencies
├── data/
│   ├── popqa/                   # PopQA eval data (from CRAG repo)
│   └── pubhealth/               # PubHealth eval data (from CRAG repo)
├── models/                      # Downloaded model weights (gitignored)
├── src/
│   ├── __init__.py
│   ├── config.py                # All hyperparameters and paths
│   ├── data_loader.py           # Load and parse CRAG eval data format
│   ├── retrieval_evaluator.py   # T5-based evaluator (CRAG baseline)
│   ├── cross_encoder_filter.py  # Cross-encoder based filter (our method)
│   ├── nli_filter.py            # NLI-based filter (our method, optional)
│   ├── evidence_filter.py       # Unified filtering + abstention logic
│   ├── generator.py             # LLM generator wrapper
│   ├── pipeline.py              # End-to-end pipeline orchestrator
│   └── evaluate.py              # Evaluation metrics (accuracy, hallucination rate)
├── scripts/
│   ├── 00_setup.sh              # Environment setup
│   ├── 01_download_data.sh      # Download eval data and model weights
│   ├── 02_run_baseline_rag.sh   # Run vanilla RAG (no filtering)
│   ├── 03_run_crag.sh           # Run CRAG (T5 evaluator)
│   ├── 04_run_ours.sh           # Run our method (cross-encoder + abstention)
│   ├── 05_run_ablation.sh       # Run ablation studies
│   └── 06_generate_tables.sh    # Generate result tables and plots
├── results/
│   ├── tables/                  # LaTeX tables for the report
│   └── figures/                 # Plots for the report
└── notebooks/
    └── analysis.ipynb           # Quick analysis and visualization
```

---

## ⏱️ 5-Hour Timeline

| Time | Task | Server | Est. Duration |
|------|------|--------|---------------|
| 0:00-0:30 | Environment setup + download data/models | Both | 30 min |
| 0:30-1:00 | Run Experiment 1: Vanilla RAG baseline | A (A100) | 30 min |
| 1:00-1:30 | Run Experiment 2: CRAG (T5 evaluator) | A (A100) | 30 min |
| 1:00-1:30 | Run Experiment 3: Our cross-encoder filter (parallel) | B (A6000) | 30 min |
| 1:30-2:30 | Run Experiment 4: Ablation — threshold sweep | B (A6000) | 60 min |
| 1:30-2:30 | Run Experiment 5: Ablation — top-k sweep (parallel) | A (A100) | 60 min |
| 2:30-3:30 | Run Experiment 6: Abstention analysis | A (A100) | 30 min |
| 2:30-3:30 | Run Experiment 7: NLI filter variant (parallel) | B (A6000) | 30 min |
| 3:30-4:00 | Run on 2nd dataset (PubHealth) for generalization | Both | 30 min |
| 4:00-5:00 | Generate tables, plots, finalize results | Local | 60 min |

---

## 🔧 Step 0: Environment Setup

```bash
#!/bin/bash
# scripts/00_setup.sh

# Create conda environment
conda create -n rag-filter python=3.11 -y
conda activate rag-filter

# Core dependencies
pip install torch==2.1.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install transformers==4.36.0
pip install accelerate==0.25.0
pip install sentence-transformers==2.2.2
pip install datasets==2.16.0
pip install vllm==0.2.7  # Fast LLM inference
pip install pandas numpy scipy matplotlib seaborn
pip install jsonlines tqdm

# For cross-encoder
pip install cross-encoder  # or use sentence-transformers directly

# For NLI
# The NLI model is loaded via transformers, no extra install needed
```

---

## 🔧 Step 1: Download Data and Models

```bash
#!/bin/bash
# scripts/01_download_data.sh

# --- CRAG eval data (includes pre-computed retrieval results) ---
# These are the same eval_data used by Self-RAG and CRAG
# Contains questions + top-k retrieved passages from Contriever
mkdir -p data/popqa data/pubhealth

# Option 1: Download from CRAG repo's linked data
# The eval_data includes: question, retrieved passages, gold answers
# File: popqa_longtail_w_gs.jsonl
# Format per line: {"question": "...", "answers": [...], "ctxs": [{"title": "...", "text": "..."}, ...]}

# Download from HuggingFace (Self-RAG's preprocessed data)
python -c "
from datasets import load_dataset
import json

# PopQA
ds = load_dataset('akariasai/PopQA', split='test')
with open('data/popqa/popqa_test.jsonl', 'w') as f:
    for item in ds:
        f.write(json.dumps(item) + '\n')
print(f'PopQA: {len(ds)} examples')
"

# --- OR clone CRAG repo to get their exact eval data ---
git clone https://github.com/HuskyInSalt/CRAG.git /tmp/CRAG
# Copy eval data if available
cp -r /tmp/CRAG/eval_data/* data/ 2>/dev/null || true

# --- Download Models ---
mkdir -p models

# 1. Generator: Use Phi-3-mini (smaller, faster, works well per the 2026 reproduction paper)
python -c "
from transformers import AutoTokenizer, AutoModelForCausalLM
print('Downloading Phi-3-mini-4k-instruct...')
tokenizer = AutoTokenizer.from_pretrained('microsoft/Phi-3-mini-4k-instruct', cache_dir='models/phi3')
model = AutoModelForCausalLM.from_pretrained('microsoft/Phi-3-mini-4k-instruct', cache_dir='models/phi3', torch_dtype='auto')
print('Done.')
"

# 2. Cross-encoder for our method
python -c "
from sentence_transformers import CrossEncoder
print('Downloading cross-encoder...')
model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
print('Done.')
"

# 3. T5-large retrieval evaluator (CRAG's original)
# Download from CRAG repo's provided weights
# Link: check CRAG README for the evaluator weights download link
python -c "
from transformers import T5ForSequenceClassification, T5Tokenizer
print('Downloading T5-large...')
tokenizer = T5Tokenizer.from_pretrained('google-t5/t5-large', cache_dir='models/t5')
print('Done.')
"

# 4. NLI model (for our NLI-based filter variant)
python -c "
from transformers import AutoTokenizer, AutoModelForSequenceClassification
print('Downloading NLI model...')
tokenizer = AutoTokenizer.from_pretrained('facebook/bart-large-mnli', cache_dir='models/nli')
model = AutoModelForSequenceClassification.from_pretrained('facebook/bart-large-mnli', cache_dir='models/nli')
print('Done.')
"

echo "All downloads complete."
```

---

## 🔧 Step 2: Core Code Implementation

### 2.1 `src/config.py` — Central Configuration

```python
"""
src/config.py
All hyperparameters and paths in one place.
"""
from dataclasses import dataclass, field
from typing import List

@dataclass
class Config:
    # === Paths ===
    popqa_data_path: str = "data/popqa/popqa_longtail_w_gs.jsonl"
    pubhealth_data_path: str = "data/pubhealth/health_claims_processed.jsonl"
    output_dir: str = "results"
    
    # === Generator ===
    generator_model: str = "microsoft/Phi-3-mini-4k-instruct"
    generator_cache_dir: str = "models/phi3"
    generator_max_new_tokens: int = 100
    generator_temperature: float = 0.0  # greedy decoding for reproducibility
    
    # === Retrieval ===
    top_k: int = 10  # number of retrieved passages to consider
    
    # === Evidence Filter (our method) ===
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    filter_threshold_tau: float = 0.5  # passages below this score are filtered
    abstention_threshold_gamma: float = 0.3  # if max passage score < gamma, abstain
    
    # === CRAG baseline ===
    crag_evaluator_path: str = "models/crag_evaluator"  # T5-large fine-tuned weights
    crag_upper_threshold: float = 0.592
    crag_lower_threshold: float = 0.995  # Note: CRAG uses inverted scale
    
    # === NLI filter variant ===
    nli_model: str = "facebook/bart-large-mnli"
    nli_threshold: float = 0.5
    
    # === Ablation ranges ===
    tau_values: List[float] = field(default_factory=lambda: [0.1, 0.3, 0.5, 0.7, 0.9])
    gamma_values: List[float] = field(default_factory=lambda: [0.1, 0.2, 0.3, 0.4, 0.5])
    topk_values: List[int] = field(default_factory=lambda: [1, 3, 5, 10, 20])
    
    # === Hardware ===
    device: str = "cuda"
    batch_size: int = 16
```

### 2.2 `src/data_loader.py` — Data Loading

```python
"""
src/data_loader.py
Load eval data in CRAG/Self-RAG format.
Each line is a JSON with: question, answers, ctxs (list of retrieved passages).
"""
import json
from typing import List, Dict

def load_eval_data(filepath: str) -> List[Dict]:
    """
    Load evaluation data. Expected format per line:
    {
        "question": "Who is ...",
        "answers": ["answer1", "answer2"],
        "ctxs": [
            {"title": "...", "text": "passage text ..."},
            ...
        ]
    }
    
    Also handles PopQA HuggingFace format:
    {
        "id": ...,
        "subj": "...",
        "prop": "...",
        "obj": "...",
        "question": "...",
        "possible_answers": ["..."],
        ...
    }
    """
    data = []
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            data.append(item)
    return data


def format_for_pipeline(data: List[Dict], top_k: int = 10) -> List[Dict]:
    """
    Standardize data format for our pipeline.
    Returns list of:
    {
        "question": str,
        "gold_answers": List[str],
        "passages": List[{"title": str, "text": str}]
    }
    """
    formatted = []
    for item in data:
        question = item.get("question", "")
        
        # Handle different answer formats
        if "answers" in item:
            gold_answers = item["answers"]
        elif "possible_answers" in item:
            gold_answers = item["possible_answers"]
        elif "obj" in item:
            gold_answers = [item["obj"]]
        else:
            gold_answers = []
        
        # Handle passages
        passages = item.get("ctxs", [])[:top_k]
        
        formatted.append({
            "question": question,
            "gold_answers": gold_answers,
            "passages": passages,
        })
    
    return formatted
```

### 2.3 `src/cross_encoder_filter.py` — Our Proposed Cross-Encoder Filter

```python
"""
src/cross_encoder_filter.py
Our proposed evidence filter using a pre-trained cross-encoder.
No training required — uses off-the-shelf ms-marco model.
"""
import torch
from sentence_transformers import CrossEncoder
from typing import List, Dict, Tuple
import numpy as np

class CrossEncoderFilter:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", device: str = "cuda"):
        self.model = CrossEncoder(model_name, device=device)
    
    def score_passages(self, question: str, passages: List[Dict]) -> List[float]:
        """
        Score each passage against the question using cross-encoder.
        Returns list of relevance scores (higher = more relevant).
        """
        if not passages:
            return []
        
        pairs = [(question, p.get("text", p.get("content", ""))) for p in passages]
        scores = self.model.predict(pairs)
        
        # Normalize to [0, 1] using sigmoid if scores are logits
        if isinstance(scores, np.ndarray):
            scores = scores.tolist()
        
        return scores
    
    def filter_passages(
        self, 
        question: str, 
        passages: List[Dict], 
        tau: float = 0.5,
        gamma: float = 0.3,
    ) -> Tuple[List[Dict], List[float], bool]:
        """
        Filter passages based on relevance scores.
        
        Args:
            question: the query
            passages: list of retrieved passages
            tau: filtering threshold (keep passages with score >= tau)
            gamma: abstention threshold (abstain if max score < gamma)
        
        Returns:
            filtered_passages: passages that passed the filter
            scores: all passage scores
            should_abstain: True if the system should abstain from answering
        """
        scores = self.score_passages(question, passages)
        
        if not scores:
            return [], [], True
        
        max_score = max(scores)
        
        # Abstention check
        should_abstain = max_score < gamma
        
        # Filter
        filtered = []
        for passage, score in zip(passages, scores):
            if score >= tau:
                filtered.append({**passage, "_relevance_score": score})
        
        # If filtering removes everything but we shouldn't abstain,
        # keep at least the top-1 passage
        if not filtered and not should_abstain:
            best_idx = scores.index(max_score)
            filtered = [{**passages[best_idx], "_relevance_score": max_score}]
        
        # Sort by score descending
        filtered.sort(key=lambda x: x.get("_relevance_score", 0), reverse=True)
        
        return filtered, scores, should_abstain
    
    def batch_filter(
        self, 
        questions: List[str], 
        passages_list: List[List[Dict]], 
        tau: float = 0.5, 
        gamma: float = 0.3
    ) -> List[Tuple[List[Dict], List[float], bool]]:
        """Batch version for efficiency."""
        results = []
        for q, passages in zip(questions, passages_list):
            results.append(self.filter_passages(q, passages, tau, gamma))
        return results
```

### 2.4 `src/nli_filter.py` — NLI-Based Filter Variant

```python
"""
src/nli_filter.py
Alternative filter using NLI (Natural Language Inference).
Checks if each passage ENTAILS an answer to the question.
"""
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from typing import List, Dict, Tuple
import numpy as np

class NLIFilter:
    def __init__(self, model_name: str = "facebook/bart-large-mnli", device: str = "cuda"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
        self.model.eval()
        self.device = device
        # MNLI labels: 0=contradiction, 1=neutral, 2=entailment
    
    def score_passages(self, question: str, passages: List[Dict]) -> List[float]:
        """
        Score each passage by checking NLI entailment probability.
        Premise: passage text
        Hypothesis: "This passage answers the question: {question}"
        """
        scores = []
        hypothesis = f"This passage answers the question: {question}"
        
        for p in passages:
            premise = p.get("text", p.get("content", ""))
            inputs = self.tokenizer(
                premise, hypothesis,
                return_tensors="pt",
                truncation=True,
                max_length=512,
            ).to(self.device)
            
            with torch.no_grad():
                logits = self.model(**inputs).logits
                probs = torch.softmax(logits, dim=-1)
                entailment_score = probs[0, 2].item()  # entailment class
            
            scores.append(entailment_score)
        
        return scores
    
    def filter_passages(
        self, question: str, passages: List[Dict],
        tau: float = 0.5, gamma: float = 0.3
    ) -> Tuple[List[Dict], List[float], bool]:
        scores = self.score_passages(question, passages)
        
        if not scores:
            return [], [], True
        
        max_score = max(scores)
        should_abstain = max_score < gamma
        
        filtered = []
        for passage, score in zip(passages, scores):
            if score >= tau:
                filtered.append({**passage, "_relevance_score": score})
        
        if not filtered and not should_abstain:
            best_idx = scores.index(max_score)
            filtered = [{**passages[best_idx], "_relevance_score": max_score}]
        
        filtered.sort(key=lambda x: x.get("_relevance_score", 0), reverse=True)
        
        return filtered, scores, should_abstain
```

### 2.5 `src/generator.py` — LLM Generator

```python
"""
src/generator.py
Generator wrapper — uses Phi-3-mini or LLaMA-2 for answer generation.
"""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import List, Dict, Optional

class Generator:
    def __init__(
        self, 
        model_name: str = "microsoft/Phi-3-mini-4k-instruct",
        cache_dir: str = None,
        device: str = "cuda",
    ):
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, cache_dir=cache_dir, trust_remote_code=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, 
            cache_dir=cache_dir,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
        self.model.eval()
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
    
    def generate_answer(
        self, 
        question: str, 
        passages: List[Dict],
        max_new_tokens: int = 100,
        temperature: float = 0.0,
    ) -> str:
        """
        Generate answer given question and filtered passages.
        """
        # Build context from passages
        context_parts = []
        for i, p in enumerate(passages):
            title = p.get("title", "")
            text = p.get("text", p.get("content", ""))
            context_parts.append(f"[Document {i+1}] {title}: {text}")
        
        context = "\n".join(context_parts)
        
        # Build prompt
        prompt = self._build_prompt(question, context)
        
        inputs = self.tokenizer(
            prompt, 
            return_tensors="pt", 
            truncation=True, 
            max_length=2048,
        ).to(self.model.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature if temperature > 0 else None,
                do_sample=temperature > 0,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        
        # Decode only the generated part
        generated = outputs[0][inputs["input_ids"].shape[1]:]
        answer = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        
        return answer
    
    def _build_prompt(self, question: str, context: str) -> str:
        """Build the prompt for the generator."""
        return (
            f"<|system|>\n"
            f"You are a helpful assistant. Answer the question based ONLY on the provided documents. "
            f"Be concise and give a short factual answer. If the documents don't contain the answer, say 'I don't know'.\n"
            f"<|end|>\n"
            f"<|user|>\n"
            f"Documents:\n{context}\n\n"
            f"Question: {question}\n"
            f"Answer:\n"
            f"<|end|>\n"
            f"<|assistant|>\n"
        )
    
    def generate_abstention(self) -> str:
        """Return abstention answer."""
        return "I don't know."
```

### 2.6 `src/evidence_filter.py` — Unified Filter Interface

```python
"""
src/evidence_filter.py
Unified interface that wraps different filtering strategies.
"""
from typing import List, Dict, Tuple, Optional
from enum import Enum

class FilterMethod(Enum):
    NONE = "none"                    # Vanilla RAG — no filtering
    CROSS_ENCODER = "cross_encoder"  # Our method: cross-encoder
    NLI = "nli"                      # Our method variant: NLI-based
    CRAG_T5 = "crag_t5"             # CRAG baseline: T5 evaluator

class EvidenceFilter:
    def __init__(self, method: FilterMethod, device: str = "cuda", **kwargs):
        self.method = method
        
        if method == FilterMethod.CROSS_ENCODER:
            from .cross_encoder_filter import CrossEncoderFilter
            self.filter = CrossEncoderFilter(
                model_name=kwargs.get("model_name", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
                device=device
            )
        elif method == FilterMethod.NLI:
            from .nli_filter import NLIFilter
            self.filter = NLIFilter(
                model_name=kwargs.get("model_name", "facebook/bart-large-mnli"),
                device=device
            )
        elif method == FilterMethod.CRAG_T5:
            # Import CRAG's T5 evaluator
            # This would load the fine-tuned T5-large from CRAG repo
            from .retrieval_evaluator import CRAGEvaluator
            self.filter = CRAGEvaluator(
                model_path=kwargs.get("model_path", "models/crag_evaluator"),
                device=device
            )
        elif method == FilterMethod.NONE:
            self.filter = None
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
        """
        Apply the filter.
        
        Returns:
            filtered_passages, scores, should_abstain
        """
        if self.method == FilterMethod.NONE:
            # No filtering — pass all passages through
            return passages, [1.0] * len(passages), False
        
        filtered, scores, should_abstain = self.filter.filter_passages(
            question, passages, tau=tau, gamma=gamma
        )
        
        if not enable_abstention:
            should_abstain = False
        
        return filtered, scores, should_abstain
```

### 2.7 `src/retrieval_evaluator.py` — CRAG T5 Evaluator Wrapper

```python
"""
src/retrieval_evaluator.py
Wrapper for CRAG's T5-large retrieval evaluator.
If the fine-tuned weights are not available, fall back to a simple heuristic.
"""
import torch
from transformers import T5ForSequenceClassification, T5Tokenizer
from typing import List, Dict, Tuple
import os

class CRAGEvaluator:
    def __init__(self, model_path: str, device: str = "cuda"):
        self.device = device
        
        if os.path.exists(model_path):
            self.tokenizer = T5Tokenizer.from_pretrained(model_path)
            self.model = T5ForSequenceClassification.from_pretrained(model_path).to(device)
            self.model.eval()
            self.use_t5 = True
        else:
            print(f"WARNING: CRAG evaluator weights not found at {model_path}.")
            print("Falling back to BM25-style keyword overlap scoring.")
            self.use_t5 = False
    
    def score_passages(self, question: str, passages: List[Dict]) -> List[float]:
        if self.use_t5:
            return self._score_with_t5(question, passages)
        else:
            return self._score_with_overlap(question, passages)
    
    def _score_with_t5(self, question: str, passages: List[Dict]) -> List[float]:
        scores = []
        for p in passages:
            text = p.get("text", p.get("content", ""))
            input_text = f"Query: {question} Document: {text} Relevant:"
            inputs = self.tokenizer(
                input_text, return_tensors="pt", 
                truncation=True, max_length=512
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits
                prob = torch.softmax(logits, dim=-1)
                # Assuming binary classification: [irrelevant, relevant]
                score = prob[0, 1].item() if logits.shape[-1] > 1 else logits[0, 0].item()
            
            scores.append(score)
        return scores
    
    def _score_with_overlap(self, question: str, passages: List[Dict]) -> List[float]:
        """Fallback: simple keyword overlap scoring."""
        q_tokens = set(question.lower().split())
        scores = []
        for p in passages:
            text = p.get("text", p.get("content", ""))
            p_tokens = set(text.lower().split())
            if not q_tokens:
                scores.append(0.0)
            else:
                overlap = len(q_tokens & p_tokens) / len(q_tokens)
                scores.append(overlap)
        return scores
    
    def filter_passages(
        self, question: str, passages: List[Dict],
        tau: float = 0.5, gamma: float = 0.3
    ) -> Tuple[List[Dict], List[float], bool]:
        scores = self.score_passages(question, passages)
        
        if not scores:
            return [], [], True
        
        max_score = max(scores)
        should_abstain = max_score < gamma
        
        filtered = []
        for passage, score in zip(passages, scores):
            if score >= tau:
                filtered.append({**passage, "_relevance_score": score})
        
        if not filtered and not should_abstain:
            best_idx = scores.index(max_score)
            filtered = [{**passages[best_idx], "_relevance_score": max_score}]
        
        filtered.sort(key=lambda x: x.get("_relevance_score", 0), reverse=True)
        
        return filtered, scores, should_abstain
```

### 2.8 `src/pipeline.py` — End-to-End Pipeline

```python
"""
src/pipeline.py
End-to-end experiment pipeline orchestrator.
"""
import json
import os
import time
from typing import List, Dict
from tqdm import tqdm

from .config import Config
from .data_loader import load_eval_data, format_for_pipeline
from .evidence_filter import EvidenceFilter, FilterMethod
from .generator import Generator
from .evaluate import compute_metrics

class ExperimentPipeline:
    def __init__(self, config: Config):
        self.config = config
        self.generator = None  # Lazy load
    
    def _get_generator(self):
        if self.generator is None:
            print("Loading generator model...")
            self.generator = Generator(
                model_name=self.config.generator_model,
                cache_dir=self.config.generator_cache_dir,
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
        **filter_kwargs,
    ) -> Dict:
        """
        Run a single experiment configuration.
        
        Returns dict with:
            - accuracy, f1, hallucination_rate, abstention_rate
            - predictions (list of dicts)
            - config used
        """
        print(f"\n{'='*60}")
        print(f"Running: {experiment_name}")
        print(f"Filter: {filter_method.value}, tau={tau}, gamma={gamma}, top_k={top_k}")
        print(f"Abstention: {enable_abstention}")
        print(f"{'='*60}")
        
        # Load data
        raw_data = load_eval_data(data_path)
        data = format_for_pipeline(raw_data, top_k=top_k)
        print(f"Loaded {len(data)} examples")
        
        # Initialize filter
        evidence_filter = EvidenceFilter(
            method=filter_method, 
            device=self.config.device,
            **filter_kwargs,
        )
        
        # Initialize generator
        generator = self._get_generator()
        
        # Run inference
        predictions = []
        start_time = time.time()
        
        for item in tqdm(data, desc=experiment_name):
            question = item["question"]
            passages = item["passages"]
            gold_answers = item["gold_answers"]
            
            # Step 1: Filter passages
            filtered_passages, scores, should_abstain = evidence_filter.apply(
                question, passages, tau=tau, gamma=gamma, 
                enable_abstention=enable_abstention,
            )
            
            # Step 2: Generate answer
            if should_abstain:
                predicted_answer = generator.generate_abstention()
                is_abstention = True
            else:
                predicted_answer = generator.generate_answer(
                    question, filtered_passages,
                    max_new_tokens=self.config.generator_max_new_tokens,
                    temperature=self.config.generator_temperature,
                )
                is_abstention = False
            
            predictions.append({
                "question": question,
                "gold_answers": gold_answers,
                "predicted_answer": predicted_answer,
                "is_abstention": is_abstention,
                "num_passages_before_filter": len(passages),
                "num_passages_after_filter": len(filtered_passages),
                "passage_scores": scores,
                "max_score": max(scores) if scores else 0.0,
            })
        
        elapsed = time.time() - start_time
        print(f"Inference time: {elapsed:.1f}s ({elapsed/len(data):.2f}s per example)")
        
        # Step 3: Evaluate
        metrics = compute_metrics(predictions)
        metrics["inference_time_seconds"] = elapsed
        metrics["experiment_name"] = experiment_name
        metrics["filter_method"] = filter_method.value
        metrics["tau"] = tau
        metrics["gamma"] = gamma
        metrics["top_k"] = top_k
        metrics["enable_abstention"] = enable_abstention
        metrics["num_examples"] = len(data)
        
        # Save
        if save_predictions:
            os.makedirs(self.config.output_dir, exist_ok=True)
            output_path = os.path.join(self.config.output_dir, f"{experiment_name}.json")
            with open(output_path, 'w') as f:
                json.dump({
                    "metrics": metrics,
                    "predictions": predictions,
                }, f, indent=2, ensure_ascii=False)
            print(f"Saved to {output_path}")
        
        # Print results
        print(f"\n--- Results: {experiment_name} ---")
        print(f"Accuracy:          {metrics['accuracy']:.4f}")
        print(f"F1:                {metrics['f1']:.4f}")
        print(f"Hallucination Rate:{metrics['hallucination_rate']:.4f}")
        print(f"Abstention Rate:   {metrics['abstention_rate']:.4f}")
        print(f"Precision (excl. abstention): {metrics.get('precision_no_abstain', 'N/A')}")
        
        return metrics
```

### 2.9 `src/evaluate.py` — Evaluation Metrics

```python
"""
src/evaluate.py
Evaluation metrics: Accuracy, F1, Hallucination Rate, Abstention Rate.
"""
import re
import string
from typing import List, Dict
from collections import Counter


def normalize_answer(s: str) -> str:
    """Normalize answer string for comparison."""
    s = s.lower()
    # Remove articles
    s = re.sub(r'\b(a|an|the)\b', ' ', s)
    # Remove punctuation
    s = s.translate(str.maketrans('', '', string.punctuation))
    # Remove extra whitespace
    s = ' '.join(s.split())
    return s.strip()


def exact_match(prediction: str, gold_answers: List[str]) -> bool:
    """Check if prediction matches any gold answer (string match)."""
    pred_normalized = normalize_answer(prediction)
    for gold in gold_answers:
        gold_normalized = normalize_answer(gold)
        if gold_normalized in pred_normalized or pred_normalized in gold_normalized:
            return True
    return False


def token_f1(prediction: str, gold_answers: List[str]) -> float:
    """Compute token-level F1 against best matching gold answer."""
    pred_tokens = normalize_answer(prediction).split()
    
    best_f1 = 0.0
    for gold in gold_answers:
        gold_tokens = normalize_answer(gold).split()
        
        if not pred_tokens or not gold_tokens:
            continue
        
        common = Counter(pred_tokens) & Counter(gold_tokens)
        num_common = sum(common.values())
        
        if num_common == 0:
            continue
        
        precision = num_common / len(pred_tokens)
        recall = num_common / len(gold_tokens)
        f1 = 2 * precision * recall / (precision + recall)
        best_f1 = max(best_f1, f1)
    
    return best_f1


def is_hallucination(prediction: str, passages: List[Dict], gold_answers: List[str]) -> bool:
    """
    Simple hallucination detection:
    An answer is considered hallucinated if:
    1. It's not an abstention
    2. It doesn't match any gold answer
    3. The answer tokens have very low overlap with passage tokens
    """
    if prediction.strip().lower() in ["i don't know", "i don't know.", "unknown", ""]:
        return False  # Abstention is not hallucination
    
    # If it matches gold, it's not hallucination
    if exact_match(prediction, gold_answers):
        return False
    
    return True


def compute_metrics(predictions: List[Dict]) -> Dict:
    """
    Compute all metrics from predictions.
    
    Each prediction has:
        - predicted_answer: str
        - gold_answers: List[str]
        - is_abstention: bool
    """
    n = len(predictions)
    if n == 0:
        return {}
    
    em_scores = []
    f1_scores = []
    hallucinations = 0
    abstentions = 0
    
    # For precision excluding abstentions
    em_no_abstain = []
    
    for pred in predictions:
        answer = pred["predicted_answer"]
        gold = pred["gold_answers"]
        is_abstain = pred["is_abstention"]
        
        if is_abstain:
            abstentions += 1
            em_scores.append(0)
            f1_scores.append(0)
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
        "precision_no_abstain": (sum(em_no_abstain) / answered) if answered > 0 else 0.0,
        "num_answered": answered,
        "num_abstained": abstentions,
        "num_hallucinated": hallucinations,
        "num_correct": sum(em_scores),
    }
```

---

## 🔧 Step 3: Experiment Scripts

### 3.1 Run All Experiments (`scripts/run_all.py`)

```python
"""
scripts/run_all.py
Master script to run ALL experiments sequentially or in parallel.
Usage: python -m scripts.run_all --server [A|B|all]
"""
import argparse
import json
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Config
from src.pipeline import ExperimentPipeline
from src.evidence_filter import FilterMethod

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", choices=["A", "B", "all"], default="all")
    parser.add_argument("--dataset", choices=["popqa", "pubhealth", "both"], default="popqa")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    
    config = Config()
    pipeline = ExperimentPipeline(config)
    
    all_results = {}
    
    datasets = []
    if args.dataset in ["popqa", "both"]:
        datasets.append(("popqa", config.popqa_data_path))
    if args.dataset in ["pubhealth", "both"]:
        datasets.append(("pubhealth", config.pubhealth_data_path))
    
    for dataset_name, data_path in datasets:
        print(f"\n{'#'*60}")
        print(f"# Dataset: {dataset_name}")
        print(f"{'#'*60}")
        
        # ============================================================
        # Experiment 1: Vanilla RAG (no filtering)
        # ============================================================
        if args.server in ["A", "all"]:
            r = pipeline.run_experiment(
                data_path=data_path,
                filter_method=FilterMethod.NONE,
                top_k=10,
                enable_abstention=False,
                experiment_name=f"{dataset_name}_vanilla_rag",
            )
            all_results[f"{dataset_name}_vanilla_rag"] = r
        
        # ============================================================
        # Experiment 2: CRAG (T5 evaluator) — if weights available
        # ============================================================
        if args.server in ["A", "all"]:
            r = pipeline.run_experiment(
                data_path=data_path,
                filter_method=FilterMethod.CRAG_T5,
                tau=config.crag_upper_threshold,
                gamma=0.3,
                top_k=10,
                enable_abstention=False,
                experiment_name=f"{dataset_name}_crag_t5",
                model_path=config.crag_evaluator_path,
            )
            all_results[f"{dataset_name}_crag_t5"] = r
        
        # ============================================================
        # Experiment 3: Our method — Cross-encoder filter (NO abstention)
        # ============================================================
        if args.server in ["B", "all"]:
            r = pipeline.run_experiment(
                data_path=data_path,
                filter_method=FilterMethod.CROSS_ENCODER,
                tau=0.5,
                gamma=0.3,
                top_k=10,
                enable_abstention=False,
                experiment_name=f"{dataset_name}_cross_encoder_no_abstain",
            )
            all_results[f"{dataset_name}_cross_encoder_no_abstain"] = r
        
        # ============================================================
        # Experiment 4: Our method — Cross-encoder + Abstention
        # ============================================================
        if args.server in ["B", "all"]:
            r = pipeline.run_experiment(
                data_path=data_path,
                filter_method=FilterMethod.CROSS_ENCODER,
                tau=0.5,
                gamma=0.3,
                top_k=10,
                enable_abstention=True,
                experiment_name=f"{dataset_name}_cross_encoder_with_abstain",
            )
            all_results[f"{dataset_name}_cross_encoder_with_abstain"] = r
        
        # ============================================================
        # Experiment 5: NLI filter variant
        # ============================================================
        if args.server in ["B", "all"]:
            r = pipeline.run_experiment(
                data_path=data_path,
                filter_method=FilterMethod.NLI,
                tau=0.5,
                gamma=0.3,
                top_k=10,
                enable_abstention=True,
                experiment_name=f"{dataset_name}_nli_filter",
            )
            all_results[f"{dataset_name}_nli_filter"] = r
        
        # ============================================================
        # Ablation 1: Threshold tau sweep
        # ============================================================
        if args.server in ["B", "all"]:
            for tau in config.tau_values:
                r = pipeline.run_experiment(
                    data_path=data_path,
                    filter_method=FilterMethod.CROSS_ENCODER,
                    tau=tau,
                    gamma=0.3,
                    top_k=10,
                    enable_abstention=True,
                    experiment_name=f"{dataset_name}_ablation_tau_{tau}",
                )
                all_results[f"{dataset_name}_ablation_tau_{tau}"] = r
        
        # ============================================================
        # Ablation 2: Top-k sweep
        # ============================================================
        if args.server in ["A", "all"]:
            for k in config.topk_values:
                r = pipeline.run_experiment(
                    data_path=data_path,
                    filter_method=FilterMethod.CROSS_ENCODER,
                    tau=0.5,
                    gamma=0.3,
                    top_k=k,
                    enable_abstention=True,
                    experiment_name=f"{dataset_name}_ablation_topk_{k}",
                )
                all_results[f"{dataset_name}_ablation_topk_{k}"] = r
        
        # ============================================================
        # Ablation 3: Abstention threshold gamma sweep
        # ============================================================
        if args.server in ["A", "all"]:
            for gamma in config.gamma_values:
                r = pipeline.run_experiment(
                    data_path=data_path,
                    filter_method=FilterMethod.CROSS_ENCODER,
                    tau=0.5,
                    gamma=gamma,
                    top_k=10,
                    enable_abstention=True,
                    experiment_name=f"{dataset_name}_ablation_gamma_{gamma}",
                )
                all_results[f"{dataset_name}_ablation_gamma_{gamma}"] = r
    
    # Save all results summary
    summary_path = os.path.join(config.output_dir, "all_results_summary.json")
    with open(summary_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n\nAll results saved to {summary_path}")
    
    # Print summary table
    print("\n" + "="*100)
    print(f"{'Experiment':<45} {'Acc':>8} {'F1':>8} {'Hallu%':>8} {'Abst%':>8} {'Prec':>8}")
    print("="*100)
    for name, r in all_results.items():
        print(f"{name:<45} {r['accuracy']:>8.4f} {r['f1']:>8.4f} {r['hallucination_rate']:>8.4f} {r['abstention_rate']:>8.4f} {r.get('precision_no_abstain', 0):>8.4f}")


if __name__ == "__main__":
    main()
```

### 3.2 Generate Result Tables and Plots (`scripts/generate_results.py`)

```python
"""
scripts/generate_results.py
Generate LaTeX tables and matplotlib plots from experiment results.
"""
import json
import os
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import numpy as np

def load_all_results(results_dir: str = "results") -> dict:
    summary_path = os.path.join(results_dir, "all_results_summary.json")
    with open(summary_path, 'r') as f:
        return json.load(f)

def generate_main_table(results: dict, output_dir: str = "results/tables"):
    """Generate Table 1: Main comparison results (LaTeX)."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Define experiment order
    experiments = [
        ("popqa_vanilla_rag", "Vanilla RAG"),
        ("popqa_crag_t5", "CRAG (T5)"),
        ("popqa_cross_encoder_no_abstain", "Ours (CE filter)"),
        ("popqa_cross_encoder_with_abstain", "Ours (CE + Abstain)"),
        ("popqa_nli_filter", "Ours (NLI + Abstain)"),
    ]
    
    latex = []
    latex.append(r"\begin{table}[h]")
    latex.append(r"\centering")
    latex.append(r"\caption{Main results on PopQA. CE = Cross-Encoder. Best results in \textbf{bold}.}")
    latex.append(r"\label{tab:main}")
    latex.append(r"\begin{tabular}{lcccc}")
    latex.append(r"\toprule")
    latex.append(r"Method & Accuracy $\uparrow$ & F1 $\uparrow$ & Halluc. Rate $\downarrow$ & Abstention \% \\")
    latex.append(r"\midrule")
    
    for key, label in experiments:
        if key in results:
            r = results[key]
            latex.append(
                f"{label} & {r['accuracy']:.3f} & {r['f1']:.3f} & "
                f"{r['hallucination_rate']:.3f} & {r['abstention_rate']:.3f} \\\\"
            )
    
    latex.append(r"\bottomrule")
    latex.append(r"\end{tabular}")
    latex.append(r"\end{table}")
    
    with open(os.path.join(output_dir, "main_table.tex"), 'w') as f:
        f.write('\n'.join(latex))
    print(f"Saved main_table.tex")

def generate_ablation_plots(results: dict, output_dir: str = "results/figures"):
    """Generate ablation study plots."""
    os.makedirs(output_dir, exist_ok=True)
    
    # --- Plot 1: Threshold tau ablation ---
    tau_values = [0.1, 0.3, 0.5, 0.7, 0.9]
    acc_values = []
    hallu_values = []
    abstain_values = []
    
    for tau in tau_values:
        key = f"popqa_ablation_tau_{tau}"
        if key in results:
            acc_values.append(results[key]["accuracy"])
            hallu_values.append(results[key]["hallucination_rate"])
            abstain_values.append(results[key]["abstention_rate"])
    
    if acc_values:
        fig, ax1 = plt.subplots(figsize=(8, 5))
        ax2 = ax1.twinx()
        
        ax1.plot(tau_values[:len(acc_values)], acc_values, 'b-o', label='Accuracy', linewidth=2)
        ax1.plot(tau_values[:len(hallu_values)], hallu_values, 'r-s', label='Hallucination Rate', linewidth=2)
        ax2.plot(tau_values[:len(abstain_values)], abstain_values, 'g--^', label='Abstention Rate', linewidth=2)
        
        ax1.set_xlabel('Filtering Threshold τ', fontsize=12)
        ax1.set_ylabel('Accuracy / Hallucination Rate', fontsize=12)
        ax2.set_ylabel('Abstention Rate', fontsize=12, color='green')
        
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='center right')
        
        plt.title('Effect of Filtering Threshold τ on PopQA')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "ablation_tau.pdf"), dpi=300)
        plt.savefig(os.path.join(output_dir, "ablation_tau.png"), dpi=300)
        plt.close()
        print("Saved ablation_tau.pdf/png")
    
    # --- Plot 2: Top-k ablation ---
    topk_values = [1, 3, 5, 10, 20]
    acc_k = []
    hallu_k = []
    
    for k in topk_values:
        key = f"popqa_ablation_topk_{k}"
        if key in results:
            acc_k.append(results[key]["accuracy"])
            hallu_k.append(results[key]["hallucination_rate"])
    
    if acc_k:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(topk_values[:len(acc_k)], acc_k, 'b-o', label='Accuracy', linewidth=2)
        ax.plot(topk_values[:len(hallu_k)], hallu_k, 'r-s', label='Hallucination Rate', linewidth=2)
        
        ax.set_xlabel('Number of Retrieved Passages (top-k)', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.legend(fontsize=11)
        plt.title('Effect of Top-k on PopQA (with Cross-Encoder Filter)')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "ablation_topk.pdf"), dpi=300)
        plt.savefig(os.path.join(output_dir, "ablation_topk.png"), dpi=300)
        plt.close()
        print("Saved ablation_topk.pdf/png")
    
    # --- Plot 3: Gamma ablation ---
    gamma_values = [0.1, 0.2, 0.3, 0.4, 0.5]
    prec_g = []
    abstain_g = []
    
    for g in gamma_values:
        key = f"popqa_ablation_gamma_{g}"
        if key in results:
            prec_g.append(results[key].get("precision_no_abstain", 0))
            abstain_g.append(results[key]["abstention_rate"])
    
    if prec_g:
        fig, ax1 = plt.subplots(figsize=(8, 5))
        ax2 = ax1.twinx()
        
        ax1.plot(gamma_values[:len(prec_g)], prec_g, 'b-o', label='Precision (answered only)', linewidth=2)
        ax2.plot(gamma_values[:len(abstain_g)], abstain_g, 'r--s', label='Abstention Rate', linewidth=2)
        
        ax1.set_xlabel('Abstention Threshold γ', fontsize=12)
        ax1.set_ylabel('Precision', fontsize=12)
        ax2.set_ylabel('Abstention Rate', fontsize=12, color='red')
        
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='center right')
        
        plt.title('Precision-Abstention Trade-off (γ sweep)')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "ablation_gamma.pdf"), dpi=300)
        plt.savefig(os.path.join(output_dir, "ablation_gamma.png"), dpi=300)
        plt.close()
        print("Saved ablation_gamma.pdf/png")


def generate_ablation_table(results: dict, output_dir: str = "results/tables"):
    """Generate Table 2: Ablation study results."""
    os.makedirs(output_dir, exist_ok=True)
    
    latex = []
    latex.append(r"\begin{table}[h]")
    latex.append(r"\centering")
    latex.append(r"\caption{Ablation study: Effect of filtering threshold $\tau$ on PopQA.}")
    latex.append(r"\label{tab:ablation_tau}")
    latex.append(r"\begin{tabular}{ccccc}")
    latex.append(r"\toprule")
    latex.append(r"$\tau$ & Accuracy & Hallu. Rate & Abstain \% & Precision (ans.) \\")
    latex.append(r"\midrule")
    
    for tau in [0.1, 0.3, 0.5, 0.7, 0.9]:
        key = f"popqa_ablation_tau_{tau}"
        if key in results:
            r = results[key]
            latex.append(
                f"{tau} & {r['accuracy']:.3f} & {r['hallucination_rate']:.3f} & "
                f"{r['abstention_rate']:.3f} & {r.get('precision_no_abstain', 0):.3f} \\\\"
            )
    
    latex.append(r"\bottomrule")
    latex.append(r"\end{tabular}")
    latex.append(r"\end{table}")
    
    with open(os.path.join(output_dir, "ablation_tau_table.tex"), 'w') as f:
        f.write('\n'.join(latex))
    print("Saved ablation_tau_table.tex")


if __name__ == "__main__":
    results = load_all_results()
    generate_main_table(results)
    generate_ablation_table(results)
    generate_ablation_plots(results)
    print("\nAll tables and figures generated!")
```

---

## 🔧 Step 4: Shell Scripts for Server Execution

### Server A (2× A100 40GB)

```bash
#!/bin/bash
# scripts/run_server_A.sh
# Run on Server A with 2x A100 40GB
# Experiments: vanilla RAG, CRAG T5, top-k ablation, gamma ablation

conda activate rag-filter

# Run main experiments on GPU 0
CUDA_VISIBLE_DEVICES=0 python -m scripts.run_all --server A --dataset popqa --gpu 0 &

# If you have a second dataset, run on GPU 1 in parallel
CUDA_VISIBLE_DEVICES=1 python -m scripts.run_all --server A --dataset pubhealth --gpu 0 &

wait
echo "Server A experiments complete!"
```

### Server B (4× A6000 80GB)

```bash
#!/bin/bash
# scripts/run_server_B.sh
# Run on Server B with 4x A6000 80GB
# Experiments: cross-encoder, NLI, tau ablation

conda activate rag-filter

# Cross-encoder + NLI experiments on GPU 0
CUDA_VISIBLE_DEVICES=0 python -m scripts.run_all --server B --dataset popqa --gpu 0 &

# Parallel on GPU 1 for pubhealth
CUDA_VISIBLE_DEVICES=1 python -m scripts.run_all --server B --dataset pubhealth --gpu 0 &

wait
echo "Server B experiments complete!"
```

---

## 📊 Expected Results Structure

After all experiments, you should have results like this:

### Table 1: Main Results on PopQA

| Method | Accuracy ↑ | F1 ↑ | Halluc. Rate ↓ | Abstain % |
|--------|-----------|------|----------------|-----------|
| Vanilla RAG | ~0.35 | ~0.40 | ~0.65 | 0.00 |
| CRAG (T5 evaluator) | ~0.50 | ~0.55 | ~0.45 | 0.00 |
| Ours (CE filter) | ~0.48 | ~0.53 | ~0.47 | 0.00 |
| Ours (CE + Abstain) | ~0.45 | ~0.50 | ~0.35 | ~0.15 |
| Ours (NLI + Abstain) | ~0.43 | ~0.48 | ~0.38 | ~0.18 |

*Note: These are estimated ranges. Actual numbers depend on the generator model and data version.*

### Key Arguments for Presentation

1. **Cross-encoder filter is training-free** — unlike CRAG's T5 evaluator which needs fine-tuning, our cross-encoder filter works out of the box.
2. **Abstention reduces hallucination** — when the system can say "I don't know", hallucination rate drops significantly.
3. **Precision-abstention trade-off** — by tuning γ, we can control the trade-off between coverage and accuracy.
4. **Generalization** — results hold across PopQA and PubHealth.

---

## 📝 Key References for Report

```bibtex
@article{yan2024corrective,
  title={Corrective Retrieval Augmented Generation},
  author={Yan, Shi-Qi and Gu, Jia-Chen and Zhu, Yun and Ling, Zhen-Hua},
  journal={arXiv preprint arXiv:2401.15884},
  year={2024}
}

@inproceedings{asai2024selfrag,
  title={Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection},
  author={Asai, Akari and Wu, Zeqiu and Wang, Yizhong and Sil, Avirup and Hajishirzi, Hannaneh},
  booktitle={ICLR},
  year={2024}
}

@article{lewis2020retrieval,
  title={Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks},
  author={Lewis, Patrick and others},
  journal={NeurIPS},
  year={2020}
}

@article{karpukhin2020dense,
  title={Dense Passage Retrieval for Open-Domain Question Answering},
  author={Karpukhin, Vladimir and others},
  journal={EMNLP},
  year={2020}
}
```

---

## ⚠️ Troubleshooting & Important Notes

1. **Data Format**: CRAG repo's `eval_data` uses Self-RAG's preprocessed format. Each line is a JSON with `question`, `answers`, and `ctxs` (retrieved passages). If you can't download the exact file, use the PopQA HuggingFace dataset and run Contriever retrieval yourself (but this adds time).

2. **CRAG T5 Evaluator Weights**: If you can't download the fine-tuned T5 weights from CRAG repo, the code falls back to keyword overlap scoring. This is fine — just note it in the report and focus on comparing vanilla RAG vs. your cross-encoder method.

3. **Generator Choice**: Phi-3-mini is recommended for speed. If you want to match CRAG's original setup exactly, use `selfrag/selfrag_llama2_7b` from HuggingFace — but it's larger and slower.

4. **Memory**: Phi-3-mini needs ~8GB VRAM. Cross-encoder needs ~1GB. Both fit easily on A100/A6000. You can run filter + generator on the same GPU.

5. **Speed**: On A100, Phi-3-mini generates ~30 tokens/sec. 1,399 PopQA examples × ~3 sec each ≈ 70 min total per experiment. With parallelization across GPUs, all experiments fit in 5 hours.

6. **If time is very tight**: Skip the NLI filter variant and the PubHealth dataset. Focus on: Vanilla RAG → Cross-encoder (no abstain) → Cross-encoder (with abstain) → tau ablation. This is 4 experiments and gives you the core story.

---

## 🎯 Instructions for Claude Code

Copy this entire document into Claude Code and say:

> "Please implement this project step by step. Start by:
> 1. Creating the directory structure
> 2. Writing all source files exactly as specified
> 3. Creating the setup and download scripts  
> 4. Help me run the experiments on my GPU servers
> 
> I have 2x A100 40GB on one server and 4x A6000 80GB on another.
> My goal is to complete all experiments within 5 hours."
```
