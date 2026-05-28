#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

DEVICE="${DEVICE:-cuda:0}"
SEED="${SEED:-2024}"
EPOCHS="${EPOCHS:-35}"
PATIENCE="${PATIENCE:-12}"

run_exp() {
  local tag="$1"
  shift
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
    --augment-cache-version "v3_${tag}" \
    --save-path "../ckpts/fpsrec_hdsr_backbone_epinions_seed${SEED}_${tag}.pt" \
    "$@"
}

run_exp A0_repro_old \
  --llm-top-k-items 2 \
  --llm-top-k-users 1 \
  --boundary-ratio 0.02 \
  --augment-mode batch_only \
  --aug-main-strategy merge \
  --aug-sample-init 0.01 \
  --aug-sample-max 0.05 \
  --aug-ramp-epochs 15 \
  --aug-sampling-scheme mixed \
  --aug-sampling-llm-alpha 0.7

run_exp A1_weighted_old \
  --llm-top-k-items 2 \
  --llm-top-k-users 1 \
  --boundary-ratio 0.02 \
  --augment-mode batch_only \
  --aug-main-strategy weighted_merge \
  --aug-sample-init 0.01 \
  --aug-sample-max 0.15 \
  --aug-ramp-epochs 15 \
  --aug-sampling-scheme mixed \
  --aug-sampling-llm-alpha 0.7 \
  --aug-main-weight-min 0.15 \
  --aug-main-weight-max 0.65

run_exp A2_v3_coverage \
  --llm-top-k-items 3 \
  --llm-top-k-users 2 \
  --boundary-ratio 0.02 \
  --boundary-user-ratio 0.05 \
  --boundary-item-ratio 0.05 \
  --time-match-mode low_boundary_high_any \
  --aug-popularity-mode balanced \
  --augment-mode batch_only \
  --aug-main-strategy weighted_merge \
  --aug-sample-init 0.01 \
  --aug-sample-max 0.15 \
  --aug-ramp-epochs 15 \
  --aug-sampling-scheme mixed \
  --aug-sampling-llm-alpha 0.7 \
  --aug-main-weight-min 0.15 \
  --aug-main-weight-max 0.65

run_exp A3_v3_more_users \
  --llm-top-k-items 3 \
  --llm-top-k-users 2 \
  --boundary-ratio 0.02 \
  --boundary-user-ratio 0.10 \
  --boundary-item-ratio 0.05 \
  --time-match-mode low_boundary_high_any \
  --aug-popularity-mode balanced \
  --augment-mode batch_only \
  --aug-main-strategy weighted_merge \
  --aug-sample-init 0.01 \
  --aug-sample-max 0.15 \
  --aug-ramp-epochs 15 \
  --aug-sampling-scheme mixed \
  --aug-sampling-llm-alpha 0.7 \
  --aug-main-weight-min 0.15 \
  --aug-main-weight-max 0.65

run_exp A4_v3_more_items \
  --llm-top-k-items 5 \
  --llm-top-k-users 2 \
  --boundary-ratio 0.02 \
  --boundary-user-ratio 0.05 \
  --boundary-item-ratio 0.05 \
  --time-match-mode low_boundary_high_any \
  --aug-popularity-mode balanced \
  --augment-mode batch_only \
  --aug-main-strategy weighted_merge \
  --aug-sample-init 0.01 \
  --aug-sample-max 0.20 \
  --aug-ramp-epochs 15 \
  --aug-sampling-scheme mixed \
  --aug-sampling-llm-alpha 0.7 \
  --aug-main-weight-min 0.15 \
  --aug-main-weight-max 0.65

run_exp A5_v3_usercover \
  --llm-top-k-items 3 \
  --llm-top-k-users 2 \
  --boundary-ratio 0.02 \
  --boundary-user-ratio 0.05 \
  --boundary-item-ratio 0.05 \
  --time-match-mode low_boundary_high_any \
  --aug-popularity-mode balanced \
  --augment-mode batch_only \
  --aug-main-strategy weighted_merge \
  --aug-sample-init 0.01 \
  --aug-sample-max 0.25 \
  --aug-ramp-epochs 15 \
  --aug-sampling-scheme mixed_usercover \
  --aug-sampling-llm-alpha 0.7 \
  --aug-main-weight-min 0.15 \
  --aug-main-weight-max 0.65

run_exp A6_v3_topk \
  --llm-top-k-items 3 \
  --llm-top-k-users 2 \
  --boundary-ratio 0.02 \
  --boundary-user-ratio 0.05 \
  --boundary-item-ratio 0.05 \
  --time-match-mode low_boundary_high_any \
  --aug-popularity-mode balanced \
  --augment-mode batch_only \
  --aug-main-strategy weighted_merge \
  --aug-sample-init 0.01 \
  --aug-sample-max 0.15 \
  --aug-ramp-epochs 15 \
  --aug-sampling-scheme mixed_topk \
  --aug-sampling-llm-alpha 0.7 \
  --aug-main-weight-min 0.15 \
  --aug-main-weight-max 0.65

run_exp A7_v3_extra_loss \
  --llm-top-k-items 3 \
  --llm-top-k-users 2 \
  --boundary-ratio 0.02 \
  --boundary-user-ratio 0.05 \
  --boundary-item-ratio 0.05 \
  --time-match-mode low_boundary_high_any \
  --aug-popularity-mode balanced \
  --augment-mode batch_only \
  --aug-main-strategy weighted_merge \
  --aug-sample-init 0.01 \
  --aug-sample-max 0.25 \
  --aug-ramp-epochs 15 \
  --aug-sampling-scheme mixed_usercover \
  --aug-sampling-llm-alpha 0.7 \
  --aug-main-weight-min 0.15 \
  --aug-main-weight-max 0.65 \
  --aug-extra-loss-weight 0.03 \
  --aug-extra-repeat-factor 2 \
  --aug-extra-start-epoch 8 \
  --aug-extra-top-frac 0.5
