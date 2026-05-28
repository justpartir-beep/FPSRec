#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

DEVICE="${DEVICE:-cuda:0}"
SEED="${SEED:-2024}"
EPOCHS="${EPOCHS:-35}"
PATIENCE="${PATIENCE:-8}"
RETAINED_CKPT="../ckpts/fpsrec_hdsr_backbone_epinions_seed2024_front_weighted_merge_e20.pt"
RETAINED_BALANCED_SCORE="${RETAINED_BALANCED_SCORE:-0.453393}"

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
    --resume-ckpt "${RETAINED_CKPT}" \
    --resume-epoch 18 \
    --resume-best-score "${RETAINED_BALANCED_SCORE}" \
    --resume-best-epoch 18 \
    --run-tag "${tag}" \
    --augment-cache-version "${cache_version}" \
    --aug-reliability-mode rcsa \
    --augment-mode batch_only \
    --aug-main-strategy aux_only \
    --aug-sampling-scheme rcsa_topk \
    --aug-sample-init 0.02 \
    --aug-sample-max 0.15 \
    --aug-ramp-epochs 8 \
    --aug-extra-loss-weight 0.006 \
    --aug-extra-repeat-factor 1 \
    --aug-extra-start-epoch 6 \
    --aug-extra-batch-size 128 \
    --rcsa-refresh-epoch 6 \
    --rcsa-refresh-min-score 0.440 \
    --rcsa-teacher-negatives 64 \
    --rcsa-weight-min 0.02 \
    --rcsa-weight-max 0.15 \
    --rcsa-pop-target 0.35 \
    --rcsa-teacher-mode hybrid \
    --rcsa-teacher-temperature 1.0 \
    --rcsa-max-edges-per-user 1 \
    --save-path "../ckpts/fpsrec_hdsr_backbone_epinions_seed${SEED}_${tag}.pt" \
    "$@"
}

run_exp F1_retained_A2_rcsa_light v3_rcsa_late_A2 \
  --llm-top-k-items 3 \
  --llm-top-k-users 2 \
  --boundary-ratio 0.02 \
  --boundary-user-ratio 0.05 \
  --boundary-item-ratio 0.05 \
  --time-match-mode low_boundary_high_any \
  --aug-popularity-mode balanced \
  --rcsa-min-confidence 0.32 \
  --rcsa-top-frac 0.20 \
  --rcsa-min-retain-frac 0.00

run_exp F2_retained_A0_rcsa_light v3_rcsa_resume_A0 \
  --llm-top-k-items 2 \
  --llm-top-k-users 1 \
  --boundary-ratio 0.02 \
  --time-match-mode boundary \
  --aug-popularity-mode inverse \
  --rcsa-min-confidence 0.30 \
  --rcsa-top-frac 0.35 \
  --rcsa-min-retain-frac 0.00 \
  --aug-sample-max 0.10 \
  --aug-extra-loss-weight 0.004 \
  --rcsa-weight-max 0.12 \
  --rcsa-max-edges-per-user 2

