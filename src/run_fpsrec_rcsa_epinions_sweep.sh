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
    --aug-sample-init 0.25 \
    --aug-sample-max 1.00 \
    --aug-ramp-epochs 10 \
    --aug-extra-loss-weight 0.02 \
    --aug-extra-repeat-factor 1 \
    --aug-extra-start-epoch 6 \
    --aug-extra-batch-size 128 \
    --rcsa-refresh-epoch 6 \
    --rcsa-teacher-negatives 64 \
    --rcsa-weight-min 0.05 \
    --rcsa-weight-max 0.40 \
    --save-path "../ckpts/fpsrec_hdsr_backbone_epinions_seed${SEED}_${tag}.pt" \
    "$@"
}

run_exp R1_A2_rcsa_aux v3_rcsa_A2 \
  --llm-top-k-items 3 \
  --llm-top-k-users 2 \
  --boundary-ratio 0.02 \
  --boundary-user-ratio 0.05 \
  --boundary-item-ratio 0.05 \
  --time-match-mode low_boundary_high_any \
  --aug-popularity-mode balanced \
  --rcsa-min-confidence 0.25 \
  --rcsa-top-frac 0.40

run_exp R2_A3_rcsa_aux v3_rcsa_A3 \
  --llm-top-k-items 3 \
  --llm-top-k-users 2 \
  --boundary-ratio 0.02 \
  --boundary-user-ratio 0.10 \
  --boundary-item-ratio 0.05 \
  --time-match-mode low_boundary_high_any \
  --aug-popularity-mode balanced \
  --rcsa-min-confidence 0.25 \
  --rcsa-top-frac 0.25

run_exp R3_A3_rcsa_usercover v3_rcsa_A3 \
  --llm-top-k-items 3 \
  --llm-top-k-users 2 \
  --boundary-ratio 0.02 \
  --boundary-user-ratio 0.10 \
  --boundary-item-ratio 0.05 \
  --time-match-mode low_boundary_high_any \
  --aug-popularity-mode balanced \
  --aug-sampling-scheme rcsa_usercover \
  --rcsa-min-confidence 0.40 \
  --rcsa-top-frac 0.25

run_exp R4_no_teacher_ablation v3_rcsa_A3 \
  --llm-top-k-items 3 \
  --llm-top-k-users 2 \
  --boundary-ratio 0.02 \
  --boundary-user-ratio 0.10 \
  --boundary-item-ratio 0.05 \
  --time-match-mode low_boundary_high_any \
  --aug-popularity-mode balanced \
  --rcsa-min-confidence 0.25 \
  --rcsa-top-frac 0.25 \
  --rcsa-teacher-weight 0.0

run_exp R5_no_social_ablation v3_rcsa_A3 \
  --llm-top-k-items 3 \
  --llm-top-k-users 2 \
  --boundary-ratio 0.02 \
  --boundary-user-ratio 0.10 \
  --boundary-item-ratio 0.05 \
  --time-match-mode low_boundary_high_any \
  --aug-popularity-mode balanced \
  --rcsa-min-confidence 0.25 \
  --rcsa-top-frac 0.25 \
  --rcsa-social-weight 0.0
