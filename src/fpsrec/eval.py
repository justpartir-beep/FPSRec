from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import torch


KS = (20, 50, 100)


def _dcg_at_k(binary_relevance: np.ndarray, k: int) -> float:
    scores = binary_relevance[:k].astype(np.float64)
    if scores.size == 0:
        return 0.0
    return float(np.sum(scores / np.log2(np.arange(2, scores.size + 2))))


def _ndcg_at_k(binary_relevance: np.ndarray, k: int, ground_truth_size: int) -> float:
    ideal_hits = np.ones(min(k, ground_truth_size), dtype=np.float64)
    if ideal_hits.size < k:
        ideal_hits = np.pad(ideal_hits, (0, k - ideal_hits.size))
    denom = _dcg_at_k(ideal_hits, k)
    if denom <= 0:
        return 0.0
    return _dcg_at_k(binary_relevance, k) / denom


def _precision_at_k(binary_relevance: np.ndarray, k: int) -> float:
    return float(binary_relevance[:k].mean()) if k > 0 else 0.0


def _recall_at_k(binary_relevance: np.ndarray, k: int, ground_truth_size: int) -> float:
    if ground_truth_size <= 0:
        return 0.0
    return float(binary_relevance[:k].sum() / ground_truth_size)


def _hit_at_k(binary_relevance: np.ndarray, k: int) -> float:
    return float(binary_relevance[:k].sum() > 0)


def evaluate_ranking(
    user_repr: torch.Tensor,
    item_repr: torch.Tensor,
    ground_truth: dict[int, list[int]],
    train_history: dict[int, set[int]],
    batch_size: int,
    device: str,
    ks: Iterable[int] = KS,
) -> dict[str, list[float]]:
    ks = tuple(sorted(ks))
    max_k = max(ks)
    metrics = {name: np.zeros(len(ks), dtype=np.float64) for name in ["recall", "ndcg", "precision", "hit_ratio"]}
    item_repr = item_repr.to(device)
    user_ids = sorted(ground_truth.keys())
    if not user_ids:
        return {key: values.tolist() for key, values in metrics.items()}

    for start in range(0, len(user_ids), batch_size):
        batch_users = user_ids[start : start + batch_size]
        batch_tensor = torch.tensor(batch_users, dtype=torch.long, device=device)
        scores = torch.matmul(user_repr[batch_tensor], item_repr.t())
        scores = scores.detach().cpu()

        for row_idx, user_id in enumerate(batch_users):
            if user_id in train_history:
                seen_items = list(train_history[user_id])
                if seen_items:
                    scores[row_idx, seen_items] = -1e9
            topk = torch.topk(scores[row_idx], k=min(max_k, scores.size(1)), dim=-1).indices.numpy()
            gt_items = set(ground_truth[user_id])
            binary = np.array([1.0 if item in gt_items else 0.0 for item in topk], dtype=np.float64)
            for metric_idx, k in enumerate(ks):
                metrics["precision"][metric_idx] += _precision_at_k(binary, k)
                metrics["recall"][metric_idx] += _recall_at_k(binary, k, len(gt_items))
                metrics["ndcg"][metric_idx] += _ndcg_at_k(binary, k, len(gt_items))
                metrics["hit_ratio"][metric_idx] += _hit_at_k(binary, k)

    user_count = float(len(user_ids))
    return {key: (values / user_count).tolist() for key, values in metrics.items()}


def selection_score(metrics: dict[str, list[float]]) -> float:
    recall = metrics["recall"]
    ndcg = metrics["ndcg"]
    if len(recall) < 3 or len(ndcg) < 3:
        return float(sum(recall) + sum(ndcg))
    return float(recall[1] + ndcg[1] + recall[2] + ndcg[2])


def format_metric_table(metrics: dict[str, list[float]]) -> dict[str, str]:
    output = {}
    for metric_name, values in metrics.items():
        for k, value in zip(KS, values):
            output[f"{metric_name}@{k}"] = f"{value:.6f}"
    return output

