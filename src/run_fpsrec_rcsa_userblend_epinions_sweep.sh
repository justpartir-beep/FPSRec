#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

DEVICE="${DEVICE:-cuda:0}"
SEED="${SEED:-2024}"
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
    --epochs 19 \
    --patience 1 \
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
    --aug-sample-init 0.0 \
    --aug-sample-max 0.0 \
    --aug-ramp-epochs 1 \
    --aug-extra-loss-weight 0.0 \
    --aug-extra-repeat-factor 0 \
    --rcsa-refresh-epoch 6 \
    --rcsa-refresh-min-score 0.440 \
    --rcsa-teacher-negatives 64 \
    --rcsa-weight-min 0.02 \
    --rcsa-weight-max 0.15 \
    --rcsa-pop-target 0.35 \
    --rcsa-teacher-mode hybrid \
    --rcsa-teacher-temperature 1.0 \
    --rcsa-eval-boost-weight 0.0 \
    --save-path "../ckpts/fpsrec_hdsr_backbone_epinions_seed${SEED}_${tag}.pt" \
    "$@"
}

run_exp H1_userblend_A0_w005 v3_rcsa_resume_A0 \
  --llm-top-k-items 2 \
  --llm-top-k-users 1 \
  --boundary-ratio 0.02 \
  --time-match-mode boundary \
  --aug-popularity-mode inverse \
  --rcsa-min-confidence 0.30 \
  --rcsa-top-frac 0.35 \
  --rcsa-min-retain-frac 0.00 \
  --rcsa-max-edges-per-user 2 \
  --rcsa-user-blend-weight 0.05 \
  --rcsa-user-blend-top-users 5 \
  --rcsa-user-blend-column rcsa_weight

run_exp H2_userblend_A0_w020 v3_rcsa_resume_A0 \
  --llm-top-k-items 2 \
  --llm-top-k-users 1 \
  --boundary-ratio 0.02 \
  --time-match-mode boundary \
  --aug-popularity-mode inverse \
  --rcsa-min-confidence 0.30 \
  --rcsa-top-frac 0.35 \
  --rcsa-min-retain-frac 0.00 \
  --rcsa-max-edges-per-user 2 \
  --rcsa-user-blend-weight 0.20 \
  --rcsa-user-blend-top-users 5 \
  --rcsa-user-blend-column rcsa_weight

run_exp H3_userblend_A2_w010 v3_rcsa_late_A2 \
  --llm-top-k-items 3 \
  --llm-top-k-users 2 \
  --boundary-ratio 0.02 \
  --boundary-user-ratio 0.05 \
  --boundary-item-ratio 0.05 \
  --time-match-mode low_boundary_high_any \
  --aug-popularity-mode balanced \
  --rcsa-min-confidence 0.32 \
  --rcsa-top-frac 0.20 \
  --rcsa-min-retain-frac 0.00 \
  --rcsa-max-edges-per-user 1 \
  --rcsa-user-blend-weight 0.10 \
  --rcsa-user-blend-top-users 5 \
  --rcsa-user-blend-column rcsa_weight

