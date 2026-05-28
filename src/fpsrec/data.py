from __future__ import annotations

import math
import logging
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from .utils import ensure_dir, infer_device, load_json


def _progress(iterable, desc: str):
    return tqdm(iterable, desc=desc, leave=False, disable=not sys.stderr.isatty())


@dataclass
class DerivedFeatures:
    users: np.ndarray
    items: np.ndarray
    ratings: np.ndarray
    rating_ids: np.ndarray
    struct_weights: np.ndarray
    llm_weights: np.ndarray
    is_augmented: np.ndarray
    prop_users: np.ndarray
    prop_items: np.ndarray
    prop_ratings: np.ndarray
    prop_rating_ids: np.ndarray
    prop_struct_weights: np.ndarray
    prop_llm_weights: np.ndarray
    aug_prop_users: np.ndarray
    aug_prop_items: np.ndarray
    aug_prop_ratings: np.ndarray
    aug_prop_rating_ids: np.ndarray
    aug_prop_struct_weights: np.ndarray
    aug_prop_llm_weights: np.ndarray
    social_src: np.ndarray
    social_dst: np.ndarray
    social_prop_src: np.ndarray
    social_prop_dst: np.ndarray
    social_prop_keep_probs: np.ndarray
    sim_u: np.ndarray
    sim_v: np.ndarray
    sim_w: np.ndarray
    align_social_u: np.ndarray
    align_social_v: np.ndarray
    align_inter_u: np.ndarray
    align_inter_v: np.ndarray


class FPSRecDataBundle:
    def __init__(self, data_root: Path, dataset: str, seed: int):
        self.data_root = Path(data_root)
        self.dataset = dataset
        self.seed = seed
        self.seed_dir = self.data_root / dataset / f"seed_{seed}"
        processed_dir = self.seed_dir
        canonical_dir = self.data_root / dataset
        direct_dir = self.data_root

        if processed_dir.exists():
            self.source_format = "processed_seed"
            self.source_dir = processed_dir
            self.train = pd.read_csv(processed_dir / "train.tsv", sep="\t", header=None, names=["user_id", "item_id", "rating"])
            self.valid = pd.read_csv(processed_dir / "valid.tsv", sep="\t", header=None, names=["user_id", "item_id", "rating"])
            self.test = pd.read_csv(processed_dir / "test.tsv", sep="\t", header=None, names=["user_id", "item_id", "rating"])
            self.social = pd.read_csv(processed_dir / "social.tsv", sep="\t", header=None, names=["trustor_id", "trustee_id"])
            self.metadata = load_json(processed_dir / "metadata.json")
        elif self._is_canonical_split_dir(canonical_dir):
            self.source_format = "canonical_hdsr_split"
            self.source_dir = canonical_dir
            self.train, self.valid, self.test, self.social = self._load_canonical_split_dir(canonical_dir)
            self.metadata = self._build_canonical_metadata(canonical_dir)
        elif self._is_canonical_split_dir(direct_dir):
            self.source_format = "canonical_hdsr_split"
            self.source_dir = direct_dir
            self.train, self.valid, self.test, self.social = self._load_canonical_split_dir(direct_dir)
            self.metadata = self._build_canonical_metadata(direct_dir)
        else:
            raise FileNotFoundError(
                f"Dataset not found. Tried processed={processed_dir} and canonical={canonical_dir}"
            )

        self.num_users = int(
            pd.concat(
                [
                    self.train["user_id"],
                    self.valid["user_id"],
                    self.test["user_id"],
                    self.social["trustor_id"],
                    self.social["trustee_id"],
                ],
                ignore_index=True,
            ).max()
            + 1
        )
        self.num_items = int(pd.concat([self.train["item_id"], self.valid["item_id"], self.test["item_id"]], ignore_index=True).max() + 1)
        self.device = "cpu"

        self.train_users = self.train["user_id"].to_numpy(dtype=np.int64)
        self.train_items = self.train["item_id"].to_numpy(dtype=np.int64)
        self.train_ratings = self.train["rating"].to_numpy(dtype=np.float32)
        self.train_rating_ids = np.clip(np.rint(self.train_ratings), 1, 5).astype(np.int64)

        self.social_src = self.social["trustor_id"].to_numpy(dtype=np.int64)
        self.social_dst = self.social["trustee_id"].to_numpy(dtype=np.int64)

        self.train_history = self._build_history(self.train)
        self.augmented_history_cache: dict[str, dict[int, set[int]]] = {}
        self.valid_dict = self._build_eval_dict(self.valid)
        self.test_dict = self._build_eval_dict(self.test)
        self.user_positive_items = {user: sorted(items) for user, items in self.train_history.items()}
        self.user_item_rating = self._build_user_item_rating(self.train)
        self.item_user_rating = self._build_item_user_rating(self.train)
        self.item_users = self._build_item_users(self.train)

        self.train_user_counts = Counter(self.train_users.tolist())
        self.train_item_counts = Counter(self.train_items.tolist())
        self.interaction_users = sorted(self.train_history.keys())
        self.interaction_user_set = set(self.interaction_users)
        self.social_pos = self._build_social_pos()
        self.social_neighbors = self._build_social_neighbors()

        self._feature_cache: dict[tuple[Any, ...], DerivedFeatures] = {}
        self._time_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
        self._sim_cache: dict[str, Any] | None = None

    @staticmethod
    def _is_canonical_split_dir(path: Path) -> bool:
        return all((path / name).exists() for name in ["train.txt", "valid.txt", "test.txt", "SG.txt"])

    @staticmethod
    def _load_canonical_split_dir(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        train = pd.read_csv(path / "train.txt", sep="\t", header=None, names=["user_id", "item_id", "rating"])
        valid = pd.read_csv(path / "valid.txt", sep="\t", header=None, names=["user_id", "item_id", "rating"])
        test = pd.read_csv(path / "test.txt", sep="\t", header=None, names=["user_id", "item_id", "rating"])
        social = pd.read_csv(path / "SG.txt", sep="\t", header=None, names=["trustor_id", "trustee_id"])
        return train, valid, test, social

    def _build_canonical_metadata(self, path: Path) -> dict[str, Any]:
        all_users = pd.concat(
            [
                self.train["user_id"],
                self.valid["user_id"],
                self.test["user_id"],
                self.social["trustor_id"],
                self.social["trustee_id"],
            ],
            ignore_index=True,
        )
        all_items = pd.concat([self.train["item_id"], self.valid["item_id"], self.test["item_id"]], ignore_index=True)
        return {
            "dataset": self.dataset,
            "seed": self.seed,
            "source_format": "canonical_hdsr_split",
            "source_dir": str(path),
            "counts": {
                "users": int(all_users.max() + 1),
                "items": int(all_items.max() + 1),
                "train": int(len(self.train)),
                "valid": int(len(self.valid)),
                "test": int(len(self.test)),
                "social_links": int(len(self.social)),
            },
        }

    def _build_history(self, frame: pd.DataFrame) -> dict[int, set[int]]:
        history: dict[int, set[int]] = defaultdict(set)
        for row in frame.itertuples(index=False):
            history[int(row.user_id)].add(int(row.item_id))
        return dict(history)

    def _build_eval_dict(self, frame: pd.DataFrame) -> dict[int, list[int]]:
        eval_dict: dict[int, list[int]] = defaultdict(list)
        for row in frame.itertuples(index=False):
            eval_dict[int(row.user_id)].append(int(row.item_id))
        return dict(eval_dict)

    def _build_user_item_rating(self, frame: pd.DataFrame) -> dict[int, dict[int, float]]:
        mapping: dict[int, dict[int, float]] = defaultdict(dict)
        for row in frame.itertuples(index=False):
            mapping[int(row.user_id)][int(row.item_id)] = float(row.rating)
        return dict(mapping)

    def _build_item_user_rating(self, frame: pd.DataFrame) -> dict[int, list[tuple[int, float]]]:
        mapping: dict[int, list[tuple[int, float]]] = defaultdict(list)
        for row in frame.itertuples(index=False):
            mapping[int(row.item_id)].append((int(row.user_id), float(row.rating)))
        return dict(mapping)

    def _build_item_users(self, frame: pd.DataFrame) -> dict[int, list[int]]:
        mapping: dict[int, list[int]] = defaultdict(list)
        for row in frame.itertuples(index=False):
            mapping[int(row.item_id)].append(int(row.user_id))
        return dict(mapping)

    def _build_social_pos(self) -> dict[int, set[int]]:
        social_pos: dict[int, set[int]] = defaultdict(set)
        for trustor, trustee in zip(self.social_src, self.social_dst, strict=False):
            social_pos[int(trustor)].add(int(trustee))
        return dict(social_pos)

    @staticmethod
    def _group_minmax_scale(values: np.ndarray, groups: np.ndarray, low: float, high: float) -> np.ndarray:
        scaled = np.empty_like(values, dtype=np.float32)
        group_to_indices: dict[int, list[int]] = defaultdict(list)
        for idx, group in enumerate(groups.tolist()):
            group_to_indices[int(group)].append(idx)
        for indices in group_to_indices.values():
            idx_arr = np.array(indices, dtype=np.int64)
            group_values = values[idx_arr]
            min_value = float(group_values.min())
            max_value = float(group_values.max())
            denom = max_value - min_value + 1e-5
            scaled[idx_arr] = ((group_values - min_value) / denom) * (high - low) + low
        return scaled.astype(np.float32)

    def _compute_social_edge_keep_probs(self, config: dict[str, Any]) -> np.ndarray:
        feature_low, feature_high = config.get("feature_range", [0.0, 0.8])
        trustor = self.social_src.astype(np.int64)
        trustee = self.social_dst.astype(np.int64)

        out_degree = Counter(trustor.tolist())
        in_degree = Counter(trustee.tolist())
        degree_raw = np.array(
            [out_degree[int(node_id)] + in_degree[int(node_id)] for node_id in trustee.tolist()],
            dtype=np.float32,
        )

        influence_raw = np.zeros(len(trustor), dtype=np.float32)
        for idx, (edge_trustor, edge_trustee) in enumerate(zip(trustor.tolist(), trustee.tolist(), strict=False)):
            trustor_history = self.train_history.get(int(edge_trustor))
            trustee_history = self.train_history.get(int(edge_trustee))
            if trustor_history and trustee_history:
                overlap = len(trustor_history & trustee_history)
                influence_raw[idx] = float(overlap / max(len(trustor_history), 1))

        degree_scaled = self._group_minmax_scale(degree_raw, trustor, float(feature_low), float(feature_high))
        influence_scaled = self._group_minmax_scale(influence_raw, trustor, float(feature_low), float(feature_high))
        return ((degree_scaled + influence_scaled) / 2.0).astype(np.float32)

    def _split_by_median(self, node_ids: np.ndarray, counts: np.ndarray) -> tuple[set[int], set[int], float, str]:
        if node_ids.size == 0:
            return set(), set(), 0.0, "empty"

        values = counts[node_ids]
        threshold = float(np.median(values))

        low_mask = values < threshold
        high_mask = values >= threshold
        strategy = "lt_ge"

        # When the median hits the minimum frequency, "< median" can empty out the low group.
        if not low_mask.any() or not high_mask.any():
            low_mask = values <= threshold
            high_mask = values > threshold
            strategy = "le_gt"

        # If all counts collapse to the same value, fall back to a rank split to keep TIME usable.
        if not low_mask.any() or not high_mask.any():
            order = np.argsort(values, kind="stable")
            split = max(1, len(order) // 2)
            low_mask = np.zeros_like(values, dtype=bool)
            low_mask[order[:split]] = True
            high_mask = ~low_mask
            strategy = "rank_half"

        low_group = set(int(node_id) for node_id in node_ids[low_mask])
        high_group = set(int(node_id) for node_id in node_ids[high_mask])
        return low_group, high_group, threshold, strategy

    def _build_social_neighbors(self) -> dict[int, np.ndarray]:
        adjacency: dict[int, set[int]] = defaultdict(set)
        for trustor, trustee in zip(self.social_src, self.social_dst, strict=False):
            adjacency[int(trustor)].add(int(trustee))
            adjacency[int(trustee)].add(int(trustor))
        return {node: np.array(sorted(neighbors), dtype=np.int64) for node, neighbors in adjacency.items()}

    def _sample_by_source(self, source_ids: np.ndarray, percent: float, seed: int) -> np.ndarray:
        if percent >= 1.0:
            return np.arange(len(source_ids), dtype=np.int64)
        rng = np.random.default_rng(seed)
        groups: dict[int, list[int]] = defaultdict(list)
        for idx, source_id in enumerate(source_ids.tolist()):
            groups[int(source_id)].append(idx)
        kept_indices: list[int] = []
        for source_id in sorted(groups):
            indices = np.array(groups[source_id], dtype=np.int64)
            keep = max(1, int(math.ceil(len(indices) * max(percent, 0.0))))
            if keep >= len(indices):
                kept_indices.extend(indices.tolist())
            else:
                chosen = np.sort(rng.choice(indices, size=keep, replace=False))
                kept_indices.extend(chosen.tolist())
        return np.array(kept_indices, dtype=np.int64)

    @staticmethod
    def _float_config(config: dict[str, Any], key: str, default: float) -> float:
        value = config.get(key, default)
        return float(default if value is None else value)

    def _time_config_key(self, config: dict[str, Any]) -> tuple[Any, ...]:
        boundary_ratio = self._float_config(config, "boundary_ratio", 0.2)
        boundary_user_ratio = self._float_config(config, "boundary_user_ratio", boundary_ratio)
        boundary_item_ratio = self._float_config(config, "boundary_item_ratio", boundary_ratio)
        return (
            round(boundary_user_ratio, 8),
            round(boundary_item_ratio, 8),
            str(config.get("time_match_mode", "boundary")),
            int(config.get("llm_top_k_users", 10)),
            int(config.get("max_alignment_pairs", 20000)),
        )

    def _augmentation_config_key(self, config: dict[str, Any]) -> tuple[Any, ...]:
        return (
            self._time_config_key(config),
            int(config.get("llm_top_k_items", 20)),
            str(config.get("aug_popularity_mode", "inverse")),
            round(self._float_config(config, "aug_min_llm_weight", 0.0), 8),
        )

    def _get_time_artifacts(self, config: dict[str, Any]) -> dict[str, Any]:
        cache_key = self._time_config_key(config)
        if cache_key in self._time_cache:
            return self._time_cache[cache_key]

        time_match_mode = str(config.get("time_match_mode", "boundary"))
        if time_match_mode not in {"boundary", "low_boundary_high_any"}:
            raise ValueError(f"Unsupported time_match_mode: {time_match_mode}")

        user_scores = np.zeros(self.num_users, dtype=np.float32)
        item_scores = np.zeros(self.num_items, dtype=np.float32)
        user_counts = np.zeros(self.num_users, dtype=np.int64)
        item_counts = np.zeros(self.num_items, dtype=np.int64)
        for user_id, count in self.train_user_counts.items():
            user_counts[user_id] = count
        for item_id, count in self.train_item_counts.items():
            item_counts[item_id] = count

        interaction_users = np.array(self.interaction_users, dtype=np.int64)
        interaction_items = np.array(sorted(self.item_users.keys()), dtype=np.int64)
        low_users, high_users, user_threshold, user_split_strategy = self._split_by_median(interaction_users, user_counts)
        low_items, high_items, item_threshold, item_split_strategy = self._split_by_median(interaction_items, item_counts)

        user_cross_overlap: dict[tuple[int, int], int] = defaultdict(int)
        for item_id, users in self.item_users.items():
            low_group = [user for user in users if user in low_users]
            high_group = [user for user in users if user in high_users]
            if not low_group or not high_group:
                continue
            for low_user in low_group:
                for high_user in high_group:
                    if low_user == high_user:
                        continue
                    user_cross_overlap[(low_user, high_user)] += 1

        user_matches: dict[int, list[tuple[int, float]]] = defaultdict(list)
        pair_rows: list[tuple[int, int, float]] = []
        for (low_user, high_user), overlap in user_cross_overlap.items():
            denom = math.sqrt(max(user_counts[low_user], 1) * max(user_counts[high_user], 1))
            score = float(overlap / denom) if denom else 0.0
            if score <= 0.0:
                continue
            user_scores[low_user] = max(user_scores[low_user], score)
            user_scores[high_user] = max(user_scores[high_user], score)
            user_matches[low_user].append((high_user, score))
            pair_rows.append((low_user, high_user, score))

        item_cross_overlap: dict[tuple[int, int], int] = defaultdict(int)
        for user_id, items in self.user_positive_items.items():
            low_group = [item for item in items if item in low_items]
            high_group = [item for item in items if item in high_items]
            if not low_group or not high_group:
                continue
            for low_item in low_group:
                for high_item in high_group:
                    if low_item == high_item:
                        continue
                    item_cross_overlap[(low_item, high_item)] += 1

        for (low_item, high_item), overlap in item_cross_overlap.items():
            denom = math.sqrt(max(item_counts[low_item], 1) * max(item_counts[high_item], 1))
            score = float(overlap / denom) if denom else 0.0
            if score <= 0.0:
                continue
            item_scores[low_item] = max(item_scores[low_item], score)
            item_scores[high_item] = max(item_scores[high_item], score)

        if user_scores.max() > 0:
            user_scores = user_scores / user_scores.max()
        if item_scores.max() > 0:
            item_scores = item_scores / item_scores.max()

        boundary_ratio = self._float_config(config, "boundary_ratio", 0.2)
        boundary_user_ratio = self._float_config(config, "boundary_user_ratio", boundary_ratio)
        boundary_item_ratio = self._float_config(config, "boundary_item_ratio", boundary_ratio)
        user_candidates = np.where(user_scores > 0)[0]
        item_candidates = np.where(item_scores > 0)[0]

        def _select_top(indices: np.ndarray, scores: np.ndarray, ratio: float) -> set[int]:
            if indices.size == 0:
                return set()
            keep = max(1, int(math.ceil(indices.size * max(0.0, ratio))))
            ranked = sorted(indices.tolist(), key=lambda idx: (-scores[idx], idx))
            return set(ranked[:keep])

        boundary_users = _select_top(user_candidates, user_scores, boundary_user_ratio)
        boundary_items = _select_top(item_candidates, item_scores, boundary_item_ratio)
        top_matches: dict[int, list[tuple[int, float]]] = {}
        for low_user, matches in user_matches.items():
            if low_user not in boundary_users:
                continue
            if time_match_mode == "boundary":
                filtered = [(high_user, score) for high_user, score in matches if high_user in boundary_users]
            else:
                filtered = list(matches)
            filtered.sort(key=lambda item: (-item[1], item[0]))
            if filtered:
                top_matches[low_user] = filtered[: int(config["llm_top_k_users"])]

        pair_rows.sort(key=lambda item: (-item[2], item[0], item[1]))
        max_pairs = int(config["max_alignment_pairs"])
        alignment_pairs = pair_rows[:max_pairs]

        time_artifacts = {
            "user_scores": user_scores,
            "item_scores": item_scores,
            "boundary_users": boundary_users,
            "boundary_items": boundary_items,
            "user_matches": top_matches,
            "alignment_pairs": alignment_pairs,
            "boundary_user_ratio": boundary_user_ratio,
            "boundary_item_ratio": boundary_item_ratio,
            "time_match_mode": time_match_mode,
            "user_threshold": user_threshold,
            "item_threshold": item_threshold,
            "user_split_strategy": user_split_strategy,
            "item_split_strategy": item_split_strategy,
            "low_user_count": len(low_users),
            "high_user_count": len(high_users),
            "low_item_count": len(low_items),
            "high_item_count": len(high_items),
            "boundary_low_user_count": len(boundary_users & low_users),
            "boundary_high_user_count": len(boundary_users & high_users),
            "boundary_low_item_count": len(boundary_items & low_items),
            "boundary_high_item_count": len(boundary_items & high_items),
            "matched_low_user_count": len(top_matches),
            "user_candidate_count": int(user_candidates.size),
            "item_candidate_count": int(item_candidates.size),
        }
        self._time_cache[cache_key] = time_artifacts
        return time_artifacts

    def _build_social_cooccurrence(self, config: dict[str, Any]) -> dict[str, np.ndarray]:
        cache_key = f"{config['random_walks']}-{config['walk_length']}-{config['window_size']}-{config['social_pair_topk']}"
        if self._sim_cache is not None and self._sim_cache["key"] == cache_key:
            return self._sim_cache["value"]

        rng = np.random.default_rng(self.seed)
        window_size = int(config["window_size"])
        pair_counts: dict[int, Counter[int]] = defaultdict(Counter)
        start_nodes = self.interaction_users
        for user_id in _progress(start_nodes, desc=f"Random walk {self.dataset}"):
            neighbors = self.social_neighbors.get(user_id)
            if neighbors is None or len(neighbors) == 0:
                continue
            for _ in range(int(config["random_walks"])):
                walk = [int(user_id)]
                current = int(user_id)
                for _ in range(int(config["walk_length"])):
                    next_neighbors = self.social_neighbors.get(current)
                    if next_neighbors is None or len(next_neighbors) == 0:
                        break
                    current = int(next_neighbors[rng.integers(len(next_neighbors))])
                    walk.append(current)
                for idx, center in enumerate(walk):
                    left = max(0, idx - window_size)
                    right = min(len(walk), idx + window_size + 1)
                    for ctx_idx in range(left, right):
                        if ctx_idx == idx:
                            continue
                        context = walk[ctx_idx]
                        if center != context:
                            pair_counts[center][context] += 1

        rows: list[tuple[int, int, float]] = []
        topk = int(config["social_pair_topk"])
        for user_id, counter in pair_counts.items():
            for context_id, weight in counter.most_common(topk):
                rows.append((user_id, context_id, float(weight)))

        if not rows:
            value = {
                "u": np.zeros(0, dtype=np.int64),
                "v": np.zeros(0, dtype=np.int64),
                "w": np.zeros(0, dtype=np.float32),
            }
        else:
            sim_u = np.array([row[0] for row in rows], dtype=np.int64)
            sim_v = np.array([row[1] for row in rows], dtype=np.int64)
            sim_w = np.array([row[2] for row in rows], dtype=np.float32)
            sim_w = sim_w / max(sim_w.max(), 1.0)
            value = {"u": sim_u, "v": sim_v, "w": sim_w}

        self._sim_cache = {"key": cache_key, "value": value}
        return value

    def _build_augmented_edges(
        self,
        config: dict[str, Any],
        llm_backend: str,
        use_time: bool,
        use_llm: bool,
    ) -> pd.DataFrame:
        if not use_llm:
            return pd.DataFrame(columns=["user_id", "item_id", "rating", "struct_weight", "llm_weight", "is_augmented"])
        if llm_backend != "offline_pattern":
            raise ValueError(f"Unsupported llm backend: {llm_backend}")

        time_artifacts = self._get_time_artifacts(config)
        user_scores = time_artifacts["user_scores"]
        item_scores = time_artifacts["item_scores"]
        boundary_users = time_artifacts["boundary_users"]
        boundary_items = time_artifacts["boundary_items"]
        user_matches = time_artifacts["user_matches"]

        records: list[tuple[int, int, float, float, float, int]] = []
        item_popularity = self.train_item_counts
        max_item_count = max(item_popularity.values()) if item_popularity else 1
        max_pop_log = math.log2(max_item_count + 2.0)
        aug_popularity_mode = str(config.get("aug_popularity_mode", "inverse"))
        if aug_popularity_mode not in {"inverse", "balanced"}:
            raise ValueError(f"Unsupported aug_popularity_mode: {aug_popularity_mode}")

        def _popularity_factor(item_id: int) -> float:
            count = max(int(item_popularity[item_id]), 1)
            inverse_popularity = 1.0 / math.log2(count + 2.0)
            if aug_popularity_mode == "inverse":
                return inverse_popularity
            popularity_reliability = math.log2(count + 2.0) / max(max_pop_log, 1e-8)
            return 0.65 * inverse_popularity + 0.35 * popularity_reliability

        total_low_users = len(user_matches)
        for low_user_idx, low_user in enumerate(sorted(user_matches), start=1):
            candidate_scores: dict[int, float] = defaultdict(float)
            candidate_ratings: dict[int, float] = defaultdict(float)
            history = self.train_history.get(low_user, set())
            for high_user, similarity in user_matches[low_user]:
                if low_user not in boundary_users:
                    continue
                for item_id, rating in self.user_item_rating.get(high_user, {}).items():
                    if item_id in history:
                        continue
                    popularity_penalty = _popularity_factor(item_id)
                    boundary_bonus = 1.0 + (item_scores[item_id] if item_id in boundary_items else 0.0)
                    score = similarity * popularity_penalty * boundary_bonus * float(rating / 5.0)
                    candidate_scores[item_id] += score
                    candidate_ratings[item_id] += score * float(rating)
            if not candidate_scores:
                continue

            ranked_items = sorted(candidate_scores.items(), key=lambda item: (-item[1], item[0]))
            top_items = ranked_items[: int(config["llm_top_k_items"])]
            for item_id, score in top_items:
                pseudo_rating = candidate_ratings[item_id] / max(score, 1e-8)
                pseudo_rating = float(max(1.0, min(5.0, round(pseudo_rating))))
                struct_weight = float((user_scores[low_user] + item_scores[item_id]) / 2.0) if use_time else 0.0
                records.append((low_user, item_id, pseudo_rating, struct_weight, float(score), 1))
            if low_user_idx % 1000 == 0 or low_user_idx == total_low_users:
                logging.info(
                    "augment_edges_progress processed_users=%s/%s current_records=%s",
                    low_user_idx,
                    total_low_users,
                    len(records),
                )

        if not records:
            return pd.DataFrame(columns=["user_id", "item_id", "rating", "struct_weight", "llm_weight", "is_augmented"])

        augmented = pd.DataFrame(
            records,
            columns=["user_id", "item_id", "rating", "struct_weight", "llm_raw_score", "is_augmented"],
        )
        raw_scores = augmented["llm_raw_score"].to_numpy(dtype=np.float32)
        max_score = float(raw_scores.max()) if len(raw_scores) > 0 else 0.0
        min_score = float(raw_scores.min()) if len(raw_scores) > 0 else 0.0
        if max_score > min_score:
            llm_weight = (raw_scores - min_score) / (max_score - min_score + 1e-8)
        elif max_score > 0.0:
            llm_weight = np.ones(len(raw_scores), dtype=np.float32)
        else:
            llm_weight = np.zeros(len(raw_scores), dtype=np.float32)
        augmented["llm_weight"] = np.clip(llm_weight, 0.0, 1.0).astype(np.float32)
        raw_rows = int(len(augmented))
        min_llm_weight = self._float_config(config, "aug_min_llm_weight", 0.0)
        if min_llm_weight > 0.0:
            augmented = augmented[augmented["llm_weight"] >= min_llm_weight].reset_index(drop=True)
        logging.info(
            "augment_edges_filter raw_rows=%s kept_rows=%s aug_min_llm_weight=%.4f aug_popularity_mode=%s",
            raw_rows,
            len(augmented),
            min_llm_weight,
            aug_popularity_mode,
        )
        return augmented[["user_id", "item_id", "rating", "struct_weight", "llm_weight", "is_augmented"]]

    def _build_alignment_pairs(self, config: dict[str, Any], use_time: bool) -> tuple[np.ndarray, np.ndarray]:
        if use_time:
            time_artifacts = self._get_time_artifacts(config)
            pairs = time_artifacts["alignment_pairs"]
            if pairs:
                pairs = pairs[: int(config["max_alignment_pairs"])]
                return (
                    np.array([pair[0] for pair in pairs], dtype=np.int64),
                    np.array([pair[1] for pair in pairs], dtype=np.int64),
                )

        overlaps: dict[tuple[int, int], int] = defaultdict(int)
        for item_id, users in self.item_users.items():
            unique_users = sorted(set(users))
            for left_idx, user_left in enumerate(unique_users):
                for user_right in unique_users[left_idx + 1 :]:
                    overlaps[(user_left, user_right)] += 1
        ranked = sorted(overlaps.items(), key=lambda item: (-item[1], item[0][0], item[0][1]))
        ranked = ranked[: int(config["max_alignment_pairs"])]
        return (
            np.array([pair[0][0] for pair in ranked], dtype=np.int64),
            np.array([pair[0][1] for pair in ranked], dtype=np.int64),
        )

    def build_features(
        self,
        config: dict[str, Any],
        llm_backend: str,
        use_time: bool,
        use_llm: bool,
        use_sgia: bool,
    ) -> DerivedFeatures:
        cache_key = (
            llm_backend,
            bool(use_time),
            bool(use_llm),
            bool(use_sgia),
            float(config["neighbor_sampling_percent"]),
            int(self.seed),
            self._augmentation_config_key(config),
        )
        if cache_key in self._feature_cache:
            return self._feature_cache[cache_key]

        if use_time or use_llm:
            time_artifacts = self._get_time_artifacts(config)
            user_scores = time_artifacts["user_scores"] if use_time else np.zeros(self.num_users, dtype=np.float32)
            item_scores = time_artifacts["item_scores"] if use_time else np.zeros(self.num_items, dtype=np.float32)
        else:
            user_scores = np.zeros(self.num_users, dtype=np.float32)
            item_scores = np.zeros(self.num_items, dtype=np.float32)

        original_struct = ((user_scores[self.train_users] + item_scores[self.train_items]) / 2.0).astype(np.float32)
        original_llm = np.zeros_like(original_struct, dtype=np.float32)
        original_aug_flag = np.zeros_like(self.train_users, dtype=np.int64)

        original_df = pd.DataFrame(
            {
                "user_id": self.train_users,
                "item_id": self.train_items,
                "rating": self.train_ratings,
                "rating_id": self.train_rating_ids,
                "struct_weight": original_struct,
                "llm_weight": original_llm,
                "is_augmented": original_aug_flag,
            }
        )

        augmented_df = self._build_augmented_edges(config=config, llm_backend=llm_backend, use_time=use_time, use_llm=use_llm)
        if not augmented_df.empty:
            augmented_df["rating_id"] = np.clip(np.rint(augmented_df["rating"].to_numpy(dtype=np.float32)), 1, 5).astype(np.int64)
            merged_df = pd.concat([original_df, augmented_df], ignore_index=True)
        else:
            merged_df = original_df.copy()

        percent = float(config["neighbor_sampling_percent"])
        prop_idx = self._sample_by_source(original_df["user_id"].to_numpy(dtype=np.int64), percent, self.seed)
        aug_prop_idx = self._sample_by_source(merged_df["user_id"].to_numpy(dtype=np.int64), percent, self.seed + 1)

        social_prop_src = self.social_dst.copy().astype(np.int64)
        social_prop_dst = self.social_src.copy().astype(np.int64)
        social_prop_keep_probs = self._compute_social_edge_keep_probs(config)
        social_prop_idx = self._sample_by_source(social_prop_dst, percent, self.seed + 2)

        if use_sgia:
            sim_dict = self._build_social_cooccurrence(config)
            sim_u = sim_dict["u"]
            sim_v = sim_dict["v"]
            sim_w = sim_dict["w"]
        else:
            sim_u = np.zeros(0, dtype=np.int64)
            sim_v = np.zeros(0, dtype=np.int64)
            sim_w = np.zeros(0, dtype=np.float32)

        align_inter_u, align_inter_v = self._build_alignment_pairs(config, use_time=use_time)
        align_social_limit = min(len(self.social_src), int(config["max_alignment_pairs"]))
        align_social_u = self.social_src[:align_social_limit].copy()
        align_social_v = self.social_dst[:align_social_limit].copy()

        features = DerivedFeatures(
            users=original_df["user_id"].to_numpy(dtype=np.int64),
            items=original_df["item_id"].to_numpy(dtype=np.int64),
            ratings=original_df["rating"].to_numpy(dtype=np.float32),
            rating_ids=original_df["rating_id"].to_numpy(dtype=np.int64),
            struct_weights=original_df["struct_weight"].to_numpy(dtype=np.float32),
            llm_weights=original_df["llm_weight"].to_numpy(dtype=np.float32),
            is_augmented=original_df["is_augmented"].to_numpy(dtype=np.int64),
            prop_users=original_df["user_id"].to_numpy(dtype=np.int64)[prop_idx],
            prop_items=original_df["item_id"].to_numpy(dtype=np.int64)[prop_idx],
            prop_ratings=original_df["rating"].to_numpy(dtype=np.float32)[prop_idx],
            prop_rating_ids=original_df["rating_id"].to_numpy(dtype=np.int64)[prop_idx],
            prop_struct_weights=original_df["struct_weight"].to_numpy(dtype=np.float32)[prop_idx],
            prop_llm_weights=original_df["llm_weight"].to_numpy(dtype=np.float32)[prop_idx],
            aug_prop_users=merged_df["user_id"].to_numpy(dtype=np.int64)[aug_prop_idx],
            aug_prop_items=merged_df["item_id"].to_numpy(dtype=np.int64)[aug_prop_idx],
            aug_prop_ratings=merged_df["rating"].to_numpy(dtype=np.float32)[aug_prop_idx],
            aug_prop_rating_ids=merged_df["rating_id"].to_numpy(dtype=np.int64)[aug_prop_idx],
            aug_prop_struct_weights=merged_df["struct_weight"].to_numpy(dtype=np.float32)[aug_prop_idx],
            aug_prop_llm_weights=merged_df["llm_weight"].to_numpy(dtype=np.float32)[aug_prop_idx],
            social_src=self.social_src.copy(),
            social_dst=self.social_dst.copy(),
            social_prop_src=social_prop_src[social_prop_idx],
            social_prop_dst=social_prop_dst[social_prop_idx],
            social_prop_keep_probs=social_prop_keep_probs[social_prop_idx],
            sim_u=sim_u,
            sim_v=sim_v,
            sim_w=sim_w,
            align_social_u=align_social_u,
            align_social_v=align_social_v,
            align_inter_u=align_inter_u,
            align_inter_v=align_inter_v,
        )
        self._feature_cache[cache_key] = features
        return features

    def get_history_for_negatives(self, use_llm: bool, llm_backend: str, config: dict[str, Any], use_time: bool) -> dict[int, set[int]]:
        cache_key = f"{llm_backend}-{use_llm}-{use_time}-{self._augmentation_config_key(config)}"
        if cache_key in self.augmented_history_cache:
            return self.augmented_history_cache[cache_key]
        history = {user: set(items) for user, items in self.train_history.items()}
        if use_llm:
            augmented_df = self._build_augmented_edges(config=config, llm_backend=llm_backend, use_time=use_time, use_llm=use_llm)
            for row in augmented_df.itertuples(index=False):
                history.setdefault(int(row.user_id), set()).add(int(row.item_id))
        self.augmented_history_cache[cache_key] = history
        return history

    def sample_ui_negatives(self, rng: np.random.Generator, history: dict[int, set[int]]) -> np.ndarray:
        return self.sample_ui_negatives_for_users(rng, history, self.train_users)

    def sample_ui_negatives_for_users(
        self,
        rng: np.random.Generator,
        history: dict[int, set[int]],
        user_ids: np.ndarray,
    ) -> np.ndarray:
        negatives = np.empty(len(user_ids), dtype=np.int64)
        for idx, user_id in enumerate(user_ids.tolist()):
            seen_items = history.get(int(user_id), set())
            while True:
                candidate = int(rng.integers(self.num_items))
                if candidate not in seen_items:
                    negatives[idx] = candidate
                    break
        return negatives

    def sample_social_negatives(self, rng: np.random.Generator) -> np.ndarray:
        return self.sample_social_negatives_for_trustors(rng, self.social_src)

    def sample_social_negatives_for_trustors(
        self,
        rng: np.random.Generator,
        trustors: np.ndarray,
    ) -> np.ndarray:
        negatives = np.empty(len(trustors), dtype=np.int64)
        for idx, trustor in enumerate(trustors.tolist()):
            positives = self.social_pos.get(int(trustor), set())
            while True:
                candidate = int(rng.integers(self.num_users))
                if candidate != trustor and candidate not in positives:
                    negatives[idx] = candidate
                    break
        return negatives

    def to_device_tensors(self, features: DerivedFeatures, device: str) -> dict[str, torch.Tensor]:
        return {
            name: torch.tensor(getattr(features, name), device=device)
            for name in features.__dataclass_fields__
        }
