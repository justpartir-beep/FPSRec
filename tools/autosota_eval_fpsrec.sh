#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_DIR="${REPO_DIR}/src"
mkdir -p "${REPO_DIR}/results/logs" "${REPO_DIR}/ckpts"

if command -v conda >/dev/null 2>&1; then
  CONDA_BASE="$(conda info --base 2>/dev/null || true)"
  if [ -n "${CONDA_BASE}" ] && [ -f "${CONDA_BASE}/etc/profile.d/conda.sh" ]; then
    # shellcheck disable=SC1090
    source "${CONDA_BASE}/etc/profile.d/conda.sh"
  fi
elif [ -f "/base/mambaforge/etc/profile.d/conda.sh" ]; then
  # shellcheck disable=SC1091
  source "/base/mambaforge/etc/profile.d/conda.sh"
elif [ -f "/root/miniconda3/etc/profile.d/conda.sh" ]; then
  # shellcheck disable=SC1091
  source "/root/miniconda3/etc/profile.d/conda.sh"
fi

if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: conda is required; expected env hdsr-orig" >&2
  exit 2
fi

set +u
conda activate hdsr-orig
set -u

SEED="${AUTOSOTA_SEED:-2024}"
DEVICE="${AUTOSOTA_DEVICE:-cuda:0}"
EPOCHS="${AUTOSOTA_EPOCHS:-20}"
PATIENCE="${AUTOSOTA_PATIENCE:-20}"
TAG="${AUTOSOTA_RUN_TAG:-autosota_eval}"
SAVE_PATH="${AUTOSOTA_SAVE_PATH:-../ckpts/autosota_eval_${TAG}_seed${SEED}_e${EPOCHS}.pt}"
EXTRA_ARGS="${AUTOSOTA_EXTRA_ARGS:-}"

TMP_LOG="$(mktemp)"
cd "${SRC_DIR}"

if [ "${AUTOSOTA_WRAPPER_DRY_RUN:-0}" = "1" ]; then
  echo "AUTOSOTA wrapper dry-run"
  echo "repo_dir = ${REPO_DIR}"
  echo "src_dir = ${SRC_DIR}"
  echo "seed = ${SEED}"
  echo "device = ${DEVICE}"
  echo "epochs = ${EPOCHS}"
  echo "patience = ${PATIENCE}"
  echo "save_path = ${SAVE_PATH}"
  python run_fpsrec_hdsr_backbone.py --help >/dev/null
  rm -f "${TMP_LOG}"
  exit 0
fi

python run_fpsrec_hdsr_backbone.py \
  --dataset Epinions \
  --seed "${SEED}" \
  --device "${DEVICE}" \
  --epochs "${EPOCHS}" \
  --patience "${PATIENCE}" \
  --warmup-epochs 5 \
  --llm-top-k-items 2 \
  --llm-top-k-users 1 \
  --boundary-ratio 0.02 \
  --augment-mode batch_only \
  --aug-main-strategy merge \
  --aug-sample-init 0.01 \
  --aug-sample-max 0.05 \
  --aug-ramp-epochs 15 \
  --aug-sampling-scheme mixed \
  --aug-sampling-llm-alpha 0.7 \
  --batch-log-interval 180 \
  --best-score-metric balanced \
  --run-tag "${TAG}" \
  --save-path "${SAVE_PATH}" \
  ${EXTRA_ARGS} 2>&1 | tee "${TMP_LOG}"

python - "${TMP_LOG}" <<'PY'
import ast
import json
import re
import sys

text = open(sys.argv[1], encoding="utf-8").read()
score_matches = re.findall(
    r"final_test_scores tail=([0-9.]+) front=([0-9.]+) front_weighted=([0-9.]+) balanced=([0-9.]+)",
    text,
)
metric_matches = re.findall(r"final_test=(\{[^\n]+\})", text)
if not score_matches or not metric_matches:
    print("ERROR: could not parse final_test metrics from runner output", file=sys.stderr)
    sys.exit(3)

tail, front, front_weighted, balanced = [float(x) for x in score_matches[-1]]
raw_metrics = ast.literal_eval(metric_matches[-1])
metrics = {k.replace("@", "_at_"): float(v) for k, v in raw_metrics.items()}
metrics.update(
    {
        "balanced_score": balanced,
        "front_weighted_score": front_weighted,
        "front_score": front,
        "tail_score": tail,
    }
)

print("AUTOSOTA_METRICS_BEGIN")
for key in sorted(metrics):
    print(f"{key} = {metrics[key]:.6f}")
print("metrics_json = " + json.dumps(metrics, sort_keys=True))
print("AUTOSOTA_METRICS_END")
PY

rm -f "${TMP_LOG}"
