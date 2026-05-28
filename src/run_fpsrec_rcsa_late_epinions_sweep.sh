#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

DEVICE="${DEVICE:-cuda:0}"
SEED="${SEED:-2024}"
EPOCHS="${EPOCHS:-35}"
PATIENCE="${PATIENCE:-12}"

run_exp() {
  local tag="$1"
  local cache_version="$2"
  shift 2
  python run_fpsrec_hdsr_backbone.py \
    --dataset Epinions \
    --seed "${SEED}" \
    --device "${DEVICE}" \
    --epochs "${EPOCHS}" \
    --patience "${PATIENCE}" \
    --warmup-epochs 5 \
    --best-score-metric balanced \
    --batch-log-interval 180 \
    --run-tag "${tag}" \
    --augment-cache-version "${cache_version}" \
    --aug-reliability-mode rcsa \
    --augment-mode batch_only \
    --aug-main-strategy aux_only \
    --aug-sampling-scheme rcsa \
    --aug-sample-init 0.20 \
    --aug-sample-max 0.80 \
    --aug-ramp-epochs 12 \
    --aug-extra-loss-weight 0.02 \
    --aug-extra-repeat-factor 1 \
    --aug-extra-start-epoch 6 \
    --aug-extra-batch-size 128 \
    --rcsa-refresh-epoch 6 \
    --rcsa-refresh-min-score 0.34 \
    --rcsa-teacher-negatives 64 \
    --rcsa-weight-min 0.05 \
    --rcsa-weight-max 0.40 \
    --save-path "../ckpts/fpsrec_hdsr_backbone_epinions_seed${SEED}_${tag}.pt" \
    "$@"
}

run_exp D1_A2_late_rcsa_aux v3_rcsa_late_A2 \
  --llm-top-k-items 3 \
  --llm-top-k-users 2 \
  --boundary-ratio 0.02 \
  --boundary-user-ratio 0.05 \
  --boundary-item-ratio 0.05 \
  --time-match-mode low_boundary_high_any \
  --aug-popularity-mode balanced \
  --rcsa-min-confidence 0.25 \
  --rcsa-top-frac 0.40 \
  --rcsa-min-retain-frac 0.12

run_exp D2_A2_late_stronger v3_rcsa_late_A2 \
  --llm-top-k-items 3 \
  --llm-top-k-users 2 \
  --boundary-ratio 0.02 \
  --boundary-user-ratio 0.05 \
  --boundary-item-ratio 0.05 \
  --time-match-mode low_boundary_high_any \
  --aug-popularity-mode balanced \
  --rcsa-min-confidence 0.25 \
  --rcsa-top-frac 0.40 \
  --rcsa-min-retain-frac 0.12 \
  --aug-extra-loss-weight 0.03 \
  --aug-extra-repeat-factor 2

run_exp D3_A3_late_rcsa_aux v3_rcsa_late_A3 \
  --llm-top-k-items 3 \
  --llm-top-k-users 2 \
  --boundary-ratio 0.02 \
  --boundary-user-ratio 0.10 \
  --boundary-item-ratio 0.05 \
  --time-match-mode low_boundary_high_any \
  --aug-popularity-mode balanced \
  --rcsa-min-confidence 0.25 \
  --rcsa-top-frac 0.25 \
  --rcsa-min-retain-frac 0.10

run_exp D4_A3_late_threshold_only v3_rcsa_late_A3 \
  --llm-top-k-items 3 \
  --llm-top-k-users 2 \
  --boundary-ratio 0.02 \
  --boundary-user-ratio 0.10 \
  --boundary-item-ratio 0.05 \
  --time-match-mode low_boundary_high_any \
  --aug-popularity-mode balanced \
  --rcsa-min-confidence 0.22 \
  --rcsa-top-frac 0.25 \
  --rcsa-min-retain-frac 0.00

