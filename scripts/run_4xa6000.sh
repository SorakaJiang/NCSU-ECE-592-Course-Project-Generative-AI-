#!/usr/bin/env bash
set -euo pipefail

# Launch the PopQA experiment matrix across exactly four local GPUs: 0, 1, 2, 3.
# Extra args are forwarded to each run_all invocation, e.g.:
#   bash scripts/run_4xa6000.sh --limit 5

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_NAME:-rag-filter}"

export HF_HOME="${HF_HOME:-$(pwd)/models/huggingface}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}"
export SENTENCE_TRANSFORMERS_HOME="${SENTENCE_TRANSFORMERS_HOME:-${HF_HOME}/sentence_transformers}"
export BATCH_SIZE="${BATCH_SIZE:-64}"
export PYTHONUNBUFFERED=1

mkdir -p "${HF_HOME}" "${TRANSFORMERS_CACHE}" "${SENTENCE_TRANSFORMERS_HOME}" logs results

DATASET="${DATASET:-popqa}"
COMMON_ARGS=(--dataset "${DATASET}" --skip-existing --no-summary "$@")

if command -v nvidia-smi >/dev/null 2>&1; then
  echo "Visible GPUs:"
  nvidia-smi -L || true
fi

python scripts/check_gpu.py

echo "Launching 4xA6000 schedule on dataset=${DATASET}"
echo "Generator: ${GENERATOR_MODEL:-microsoft/Phi-3-mini-4k-instruct}"
echo "Batch size: ${BATCH_SIZE}"
echo "NLI concurrent with gamma on GPU3: ${NLI_CONCURRENT:-1}"

python -m scripts.run_all --job-group main  --gpu 0 "${COMMON_ARGS[@]}" > logs/gpu0_main.log 2>&1 &
PID_MAIN=$!

python -m scripts.run_all --job-group tau   --gpu 1 "${COMMON_ARGS[@]}" > logs/gpu1_tau.log 2>&1 &
PID_TAU=$!

python -m scripts.run_all --job-group topk  --gpu 2 "${COMMON_ARGS[@]}" > logs/gpu2_topk.log 2>&1 &
PID_TOPK=$!

python -m scripts.run_all --job-group gamma --gpu 3 "${COMMON_ARGS[@]}" > logs/gpu3_gamma.log 2>&1 &
PID_GAMMA=$!

PID_NLI=""
if [ "${NLI_CONCURRENT:-1}" = "1" ]; then
  # NLI is a separate process on GPU 3. A6000 80GB has plenty of headroom for
  # this alongside the gamma sweep when using the default Phi-3-mini generator.
  python -m scripts.run_all --job-group nli --gpu 3 "${COMMON_ARGS[@]}" > logs/gpu3_nli.log 2>&1 &
  PID_NLI=$!
fi

echo "PIDs:"
echo "  GPU0 main : ${PID_MAIN}  logs/gpu0_main.log"
echo "  GPU1 tau  : ${PID_TAU}   logs/gpu1_tau.log"
echo "  GPU2 topk : ${PID_TOPK}  logs/gpu2_topk.log"
echo "  GPU3 gamma: ${PID_GAMMA} logs/gpu3_gamma.log"
if [ -n "${PID_NLI}" ]; then
  echo "  GPU3 nli  : ${PID_NLI}   logs/gpu3_nli.log"
else
  echo "  GPU3 nli  : queued after gamma"
fi

STATUS=0

wait_one() {
  local pid="$1"
  local name="$2"
  local log="$3"
  if wait "${pid}"; then
    echo "[OK] ${name} finished"
  else
    local code=$?
    echo "[FAIL] ${name} exited with code ${code}. Last log lines from ${log}:"
    tail -80 "${log}" || true
    STATUS=1
  fi
}

wait_one "${PID_MAIN}" "GPU0 main" "logs/gpu0_main.log"
wait_one "${PID_TAU}" "GPU1 tau" "logs/gpu1_tau.log"
wait_one "${PID_TOPK}" "GPU2 topk" "logs/gpu2_topk.log"

if [ -n "${PID_NLI}" ]; then
  wait_one "${PID_GAMMA}" "GPU3 gamma" "logs/gpu3_gamma.log"
  wait_one "${PID_NLI}" "GPU3 nli" "logs/gpu3_nli.log"
else
  wait_one "${PID_GAMMA}" "GPU3 gamma" "logs/gpu3_gamma.log"
  if [ "${STATUS}" = "0" ]; then
    if python -m scripts.run_all --job-group nli --gpu 3 "${COMMON_ARGS[@]}" > logs/gpu3_nli.log 2>&1; then
      echo "[OK] GPU3 nli finished"
    else
      echo "[FAIL] GPU3 nli failed. Last log lines from logs/gpu3_nli.log:"
      tail -80 logs/gpu3_nli.log || true
      STATUS=1
    fi
  fi
fi

if [ "${STATUS}" != "0" ]; then
  echo "One or more experiment groups failed. Fix the error above, then rerun this script; --skip-existing will reuse completed results."
  exit "${STATUS}"
fi

python scripts/generate_results.py
echo "4xA6000 experiment schedule complete."
