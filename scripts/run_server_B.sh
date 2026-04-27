#!/usr/bin/env bash
set -euo pipefail

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_NAME:-rag-filter}"
export HF_HOME="${HF_HOME:-$(pwd)/models/huggingface}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}"
export SENTENCE_TRANSFORMERS_HOME="${SENTENCE_TRANSFORMERS_HOME:-${HF_HOME}/sentence_transformers}"
mkdir -p "${HF_HOME}" "${TRANSFORMERS_CACHE}" "${SENTENCE_TRANSFORMERS_HOME}"

python -m scripts.run_all --server B --dataset popqa --gpu 0 --skip-existing &
PID1=$!

if [ -f "data/pubhealth/health_claims_processed.jsonl" ] || [ -f "data/pubhealth/pubhealth_test.jsonl" ] || [ -f "data/pubhealth/test.jsonl" ]; then
  python -m scripts.run_all --server B --dataset pubhealth --gpu 1 --skip-existing &
  PID2=$!
  wait "${PID1}" "${PID2}"
else
  wait "${PID1}"
fi

echo "Server B experiments complete."
