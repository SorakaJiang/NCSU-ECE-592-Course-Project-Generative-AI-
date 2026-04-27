#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${ENV_NAME:-rag-filter}"
export HF_HOME="${HF_HOME:-$(pwd)/models/huggingface}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}"
export SENTENCE_TRANSFORMERS_HOME="${SENTENCE_TRANSFORMERS_HOME:-${HF_HOME}/sentence_transformers}"
mkdir -p "${HF_HOME}" "${TRANSFORMERS_CACHE}" "${SENTENCE_TRANSFORMERS_HOME}"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda was not found on PATH. Load Anaconda/Miniconda first."
  exit 1
fi

source "$(conda info --base)/etc/profile.d/conda.sh"

if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  conda create -n "${ENV_NAME}" python=3.11 -y
fi

conda activate "${ENV_NAME}"
python -m pip install --upgrade pip
python -m pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt

python scripts/validate_project.py --skip-data
echo "Environment '${ENV_NAME}' is ready."
