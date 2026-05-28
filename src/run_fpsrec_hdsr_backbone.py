import argparse
import json
import logging
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from prettytable import PrettyTable
from torch import optim
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from torch_geometric.data import Data

from Data import MyLoader, TrainDataset, init_seed, load_best, save
from HDSR import HDSR
from Influence import compute_edge_weight
from evaluate_multiproc import eval_model
from fpsrec.data import FPSRecDataBundle
from fpsrec.utils import merge_config


KS = [20, 50, 100]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FPSRec augmentation on top of the original HDSR backbone.")
    parser.add_argument("--dataset", choices=["Epinions", "Yelp2018", "Douban"], required=True)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--llm-top-k-items", type=int, default=5)
    parser.add_argument("--llm-top-k-users", type=int, default=10)
    parser.add_argument("--boundary-ratio", type=float, default=0.2)
    parser.add_argument("--boundary-user-ratio", type=float, default=None)
    parser.add_argument("--boundary-item-ratio", type=float, default=None)
    parser.add_argument("--time-match-mode", choices=["boundary", "low_boundary_high_any"], default="boundary")
    parser.add_argument("--aug-popularity-mode", choices=["inverse", "balanced"], default="inverse")
    parser.add_argument("--aug-min-llm-weight", type=float, default=0.0)
    parser.add_argument("--augment-cache-version", type=str, default=None)
    parser.add_argument("--augment-mode", choices=["batch_only", "graph_switch"], default="batch_only")
    parser.add_argument(
        "--aug-main-strategy",
        choices=["merge", "weighted_merge", "aux_only"],
        default="merge",
    )
    parser.add_argument("--aug-sample-init", type=float, default=0.05)
    parser.add_argument("--aug-sample-max", type=float, default=0.25)
    parser.add_argument("--aug-ramp-epochs", type=int, default=20)
    parser.add_argument(
        "--aug-sampling-scheme",
        choices=[
            "uniform",
            "llm",
            "struct",
            "rcsa",
            "mixed",
            "llm_anchor",
            "struct_anchor",
            "rcsa_anchor",
            "mixed_anchor",
            "llm_topk",
            "struct_topk",
            "rcsa_topk",
            "mixed_topk",
            "llm_usercover",
            "struct_usercover",
            "rcsa_usercover",
            "mixed_usercover",
        ],
        default="uniform",
    )
    parser.add_argument("--aug-sampling-llm-alpha", type=float, default=0.7)
    parser.add_argument("--aug-anchor-frac", type=float, default=0.25)
    parser.add_argument("--batch-log-interval", type=int, default=120)
    parser.add_argument("--data-root", type=Path, default=Path("../data"))
    parser.add_argument("--fpsrec-config", type=Path, default=Path("config/fpsrec_default.yaml"))
    parser.add_argument("--save-path", type=Path, default=None)
    parser.add_argument("--log-dir", type=Path, default=Path("../results/logs"))
    parser.add_argument("--run-tag", type=str, default=None)
    parser.add_argument("--resume-ckpt", type=Path, default=None)
    parser.add_argument("--resume-epoch", type=int, default=0)
    parser.add_argument("--resume-best-score", type=float, default=0.0)
    parser.add_argument("--resume-best-epoch", type=int, default=0)
    parser.add_argument("--aug-extra-loss-weight", type=float, default=0.0)
    parser.add_argument("--aug-extra-repeat-factor", type=int, default=0)
    parser.add_argument("--aug-extra-batch-size", type=int, default=128)
    parser.add_argument("--aug-extra-start-epoch", type=int, default=0)
    parser.add_argument("--aug-extra-top-frac", type=float, default=1.0)
    parser.add_argument("--aug-main-weight-scheme", choices=["none", "llm", "struct", "mixed"], default="mixed")
    parser.add_argument("--aug-main-weight-min", type=float, default=0.25)
    parser.add_argument("--aug-main-weight-max", type=float, default=0.75)
    parser.add_argument("--best-score-metric", choices=["tail", "front", "front_weighted", "balanced"], default="tail")
    parser.add_argument("--aug-weight-scheme", choices=["none", "llm", "struct", "mixed"], default="mixed")
    parser.add_argument("--aug-weight-min", type=float, default=0.5)
    parser.add_argument("--aug-weight-max", type=float, default=1.5)
    parser.add_argument("--aug-weight-llm-alpha", type=float, default=0.7)
    parser.add_argument("--aug-reliability-mode", choices=["none", "rcsa"], default="none")
    parser.add_argument("--rcsa-min-confidence", type=float, default=0.35)
    parser.add_argument("--rcsa-top-frac", type=float, default=0.40)
    parser.add_argument("--rcsa-teacher-negatives", type=int, default=64)
    parser.add_argument("--rcsa-weight-min", type=float, default=0.05)
    parser.add_argument("--rcsa-weight-max", type=float, default=0.40)
    parser.add_argument("--rcsa-refresh-epoch", type=int, default=6)
    parser.add_argument("--rcsa-refresh-min-score", type=float, default=0.0)
    parser.add_argument("--rcsa-min-retain-frac", type=float, default=None)
    parser.add_argument("--rcsa-teacher-mode", choices=["relative", "sigmoid", "hybrid"], default="relative")
    parser.add_argument("--rcsa-teacher-temperature", type=float, default=1.0)
    parser.add_argument("--rcsa-pop-target", type=float, default=0.35)
    parser.add_argument("--rcsa-max-edges-per-user", type=int, default=0)
    parser.add_argument("--rcsa-eval-boost-weight", type=float, default=0.0)
    parser.add_argument(
        "--rcsa-eval-boost-column",
        choices=["rcsa_weight", "rcsa_confidence", "teacher_support", "llm_weight", "struct_weight"],
        default="rcsa_weight",
    )
    parser.add_argument("--rcsa-user-blend-weight", type=float, default=0.0)
    parser.add_argument("--rcsa-user-blend-top-users", type=int, default=5)
    parser.add_argument(
        "--rcsa-user-blend-column",
        choices=["rcsa_weight", "rcsa_confidence", "teacher_support", "llm_weight", "struct_weight"],
        default="rcsa_weight",
    )
    parser.add_argument("--rcsa-teacher-weight", type=float, default=0.30)
    parser.add_argument("--rcsa-llm-weight", type=float, default=0.25)
    parser.add_argument("--rcsa-struct-weight", type=float, default=0.20)
    parser.add_argument("--rcsa-social-weight", type=float, default=0.15)
    parser.add_argument("--rcsa-pop-weight", type=float, default=0.10)
    return parser.parse_args()


def metric_table(metrics: dict[str, np.ndarray]) -> dict[str, str]:
    output = {}
    for metric_name, values in metrics.items():
        for k, value in zip(KS, values):
            output[f"{metric_name}@{k}"] = f"{float(value):.6f}"
    return output


def format_cache_value(value: object) -> str:
    return str(value).replace("/", "_").replace(".", "p").replace("-", "m")


def log_metrics(prefix: str, metrics: dict[str, np.ndarray]) -> None:
    logging.info("%s=%s", prefix, metric_table(metrics))
    for i, k in enumerate(KS):
        table = PrettyTable([f"recall@{k}", f"ndcg@{k}", f"precision@{k}", f"hit_ratio@{k}"])
        table.add_row(
            [
                round(float(metrics["recall"][i]), 6),
                round(float(metrics["ndcg"][i]), 6),
                round(float(metrics["precision"][i]), 6),
                round(float(metrics["hit_ratio"][i]), 6),
            ]
        )
        logging.info("%s_k=%s\n%s", prefix, k, table)


def log_score_summary(prefix: str, metrics: dict[str, np.ndarray]) -> None:
    logging.info(
        "%s_scores tail=%.6f front=%.6f front_weighted=%.6f balanced=%.6f",
        prefix,
        compute_selection_score(metrics, "tail"),
        compute_selection_score(metrics, "front"),
        compute_selection_score(metrics, "front_weighted"),
        compute_selection_score(metrics, "balanced"),
    )


def build_graph_from_train(train_frame: pd.DataFrame, trust_frame: pd.DataFrame, config: dict, device: str):
    src = train_frame.loc[:, "userid"].to_list() + train_frame.loc[:, "itemid"].to_list()
    tgt = train_frame.loc[:, "itemid"].to_list() + train_frame.loc[:, "userid"].to_list()
    edge_index = [src, tgt]

    src_social = trust_frame["trustee"].to_list()
    tgt_social = trust_frame["trustor"].to_list()
    social_index = [src_social, tgt_social]

    config["edge_weight"] = "degree"
    edge_weight_view1 = compute_edge_weight(type("LoaderView", (), {"train": train_frame, "trust": trust_frame})(), social_index, config)
    config["edge_weight"] = "influence"
    edge_weight_view2 = compute_edge_weight(type("LoaderView", (), {"train": train_frame, "trust": trust_frame})(), social_index, config)
    edge_weight = (edge_weight_view1 + edge_weight_view2) / 2

    graph_rec = Data(edge_index=torch.LongTensor(edge_index).contiguous()).to(device)
    graph_soc = Data(edge_index=torch.LongTensor(social_index).contiguous(), edge_attr=edge_weight).to(device)
    return graph_rec, graph_soc


def build_rated_dict(train_frame: pd.DataFrame) -> dict[int, set[int]]:
    rated_dict: dict[int, set[int]] = {}
    rated_group = train_frame.groupby("userid")
    for user_id, frame in rated_group:
        rated_dict[int(user_id)] = set(int(item_id) for item_id in frame["itemid"].tolist())
    return rated_dict


class WeightedTrainDataset(Dataset):
    def __init__(self, df: pd.DataFrame, rated_dict: dict[int, set[int]], user_num: int, item_num: int):
        self.pos = df
        self.pos_rec = rated_dict
        self.user_num = user_num
        self.item_num = item_num
        self.train_cf = df.loc[:, ["userid", "itemid", "sample_weight"]].to_numpy()

    def generate_cf_neg(self, user: int) -> int:
        poss = self.pos_rec[user]
        while True:
            neg = np.random.randint(self.user_num, self.user_num + self.item_num)
            if neg not in poss:
                return int(neg)

    def __len__(self) -> int:
        return len(self.pos)

    def __getitem__(self, index: int):
        user = int(self.train_cf[index][0])
        pos = int(self.train_cf[index][1])
        neg = self.generate_cf_neg(user)
        sample_weight = float(self.train_cf[index][2])
        return user, pos, neg, sample_weight


class MixedTrainDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        rated_dict_base: dict[int, set[int]],
        rated_dict_aug: dict[int, set[int]],
        user_num: int,
        item_num: int,
    ):
        self.pos = df
        self.pos_rec_base = rated_dict_base
        self.pos_rec_aug = rated_dict_aug
        self.user_num = user_num
        self.item_num = item_num
        self.train_cf = df.loc[:, ["userid", "itemid", "sample_weight", "is_augmented"]].to_numpy()

    def generate_cf_neg(self, user: int, pos_item: int, is_augmented: bool) -> int:
        poss = self.pos_rec_aug[user] if is_augmented else self.pos_rec_base[user]
        while True:
            neg = np.random.randint(self.user_num, self.user_num + self.item_num)
            if neg != pos_item and neg not in poss:
                return int(neg)

    def __len__(self) -> int:
        return len(self.pos)

    def __getitem__(self, index: int):
        user = int(self.train_cf[index][0])
        pos = int(self.train_cf[index][1])
        sample_weight = float(self.train_cf[index][2])
        is_augmented = bool(self.train_cf[index][3])
        neg = self.generate_cf_neg(user, pos, is_augmented)
        return user, pos, neg, sample_weight


def build_cf_loader(
    train_frame: pd.DataFrame,
    rated_dict: dict[int, set[int]],
    users: int,
    items: int,
    batch_size: int,
) -> DataLoader:
    train_frame = train_frame.loc[:, ["userid", "itemid", "rating"]].copy()
    train_frame["userid"] = train_frame["userid"].astype(np.int64)
    train_frame["itemid"] = train_frame["itemid"].astype(np.int64)
    train_frame["rating"] = np.rint(train_frame["rating"].astype(np.float32)).astype(np.int64)
    dataset = TrainDataset(train_frame, rated_dict, users, items)
    return DataLoader(dataset, shuffle=True, batch_size=batch_size, pin_memory=True, drop_last=True)


def build_weighted_cf_loader(
    train_frame: pd.DataFrame,
    rated_dict: dict[int, set[int]],
    users: int,
    items: int,
    batch_size: int,
) -> DataLoader | None:
    if train_frame.empty:
        return None
    train_frame = train_frame.loc[:, ["userid", "itemid", "sample_weight"]].copy()
    train_frame["userid"] = train_frame["userid"].astype(np.int64)
    train_frame["itemid"] = train_frame["itemid"].astype(np.int64)
    train_frame["sample_weight"] = train_frame["sample_weight"].astype(np.float32)
    dataset = WeightedTrainDataset(train_frame, rated_dict, users, items)
    return DataLoader(
        dataset,
        shuffle=True,
        batch_size=max(1, min(batch_size, len(train_frame))),
        pin_memory=True,
        drop_last=False,
    )


def build_mixed_cf_loader(
    train_frame: pd.DataFrame,
    rated_dict_base: dict[int, set[int]],
    rated_dict_aug: dict[int, set[int]],
    users: int,
    items: int,
    batch_size: int,
) -> DataLoader | None:
    if train_frame.empty:
        return None
    train_frame = train_frame.loc[:, ["userid", "itemid", "sample_weight", "is_augmented"]].copy()
    train_frame["userid"] = train_frame["userid"].astype(np.int64)
    train_frame["itemid"] = train_frame["itemid"].astype(np.int64)
    train_frame["sample_weight"] = train_frame["sample_weight"].astype(np.float32)
    train_frame["is_augmented"] = train_frame["is_augmented"].astype(np.int64)
    dataset = MixedTrainDataset(train_frame, rated_dict_base, rated_dict_aug, users, items)
    return DataLoader(
        dataset,
        shuffle=True,
        batch_size=max(1, min(batch_size, len(train_frame))),
        pin_memory=True,
        drop_last=True,
    )


def compute_aug_confidence(
    aug_frame: pd.DataFrame,
    scheme: str,
    llm_alpha: float,
) -> np.ndarray:
    if aug_frame.empty:
        return np.zeros(0, dtype=np.float32)
    llm_weight = np.clip(aug_frame["llm_weight"].to_numpy(dtype=np.float32), 0.0, 1.0)
    struct_weight = np.clip(aug_frame["struct_weight"].to_numpy(dtype=np.float32), 0.0, 1.0)
    normalized_scheme = scheme.removesuffix("_topk")
    if normalized_scheme in {"none", "uniform"}:
        return np.ones(len(aug_frame), dtype=np.float32)
    if normalized_scheme == "llm":
        return llm_weight
    if normalized_scheme == "struct":
        return struct_weight
    if normalized_scheme == "rcsa":
        if "rcsa_confidence" in aug_frame.columns:
            return np.clip(aug_frame["rcsa_confidence"].to_numpy(dtype=np.float32), 0.0, 1.0)
        return llm_alpha * llm_weight + (1.0 - llm_alpha) * struct_weight
    return llm_alpha * llm_weight + (1.0 - llm_alpha) * struct_weight


def compute_aug_keep_ratio(epoch: int, warmup_epochs: int, init_ratio: float, max_ratio: float, ramp_epochs: int) -> float:
    if epoch <= warmup_epochs:
        return 0.0
    if ramp_epochs <= 1:
        return float(max_ratio)
    progress = min(1.0, max(0.0, float(epoch - warmup_epochs - 1) / float(ramp_epochs - 1)))
    return float(init_ratio + (max_ratio - init_ratio) * progress)


def sample_augmented_edges(
    aug_only_train: pd.DataFrame,
    keep_ratio: float,
    seed: int,
    epoch: int,
    sampling_scheme: str,
    sampling_llm_alpha: float,
    anchor_frac: float = 0.25,
) -> pd.DataFrame:
    if aug_only_train.empty or keep_ratio <= 0.0:
        return aug_only_train.iloc[0:0].copy()
    if keep_ratio >= 1.0:
        return aug_only_train.copy()

    keep_count = max(1, int(np.ceil(len(aug_only_train) * keep_ratio)))
    rng = np.random.default_rng(seed * 1000 + epoch)
    if sampling_scheme.endswith("_anchor"):
        base_scheme = sampling_scheme.removesuffix("_anchor")
        confidence = compute_aug_confidence(aug_only_train, base_scheme, sampling_llm_alpha).astype(np.float64)
        ranked = aug_only_train.assign(_confidence=confidence).sort_values(
            by=["_confidence", "userid", "itemid"],
            ascending=[False, True, True],
            kind="mergesort",
        ).reset_index(drop=True)
        anchor_count = int(round(keep_count * max(0.0, min(1.0, anchor_frac))))
        if keep_count > 1:
            anchor_count = min(anchor_count, keep_count - 1)
        else:
            anchor_count = keep_count
        anchor_frame = ranked.head(anchor_count).drop(columns="_confidence").reset_index(drop=True)
        if anchor_count >= keep_count:
            return anchor_frame
        tail = ranked.iloc[anchor_count:].reset_index(drop=True)
        tail_count = keep_count - anchor_count
        if tail.empty or tail_count <= 0:
            return anchor_frame
        tail_confidence = np.clip(
            compute_aug_confidence(tail, base_scheme, sampling_llm_alpha).astype(np.float64),
            1e-8,
            None,
        )
        tail_confidence = tail_confidence / tail_confidence.sum()
        tail_selected = np.sort(rng.choice(len(tail), size=min(tail_count, len(tail)), replace=False, p=tail_confidence))
        tail_frame = tail.iloc[tail_selected].reset_index(drop=True)
        return pd.concat([anchor_frame, tail_frame], ignore_index=True)
    if sampling_scheme.endswith("_usercover"):
        base_scheme = sampling_scheme.removesuffix("_usercover")
        confidence = compute_aug_confidence(aug_only_train, base_scheme, sampling_llm_alpha).astype(np.float64)
        work = aug_only_train.copy().reset_index(drop=True)
        work["_confidence"] = np.clip(confidence, 1e-8, None)

        grouped = work.groupby("userid", sort=False)
        user_ids: list[int] = []
        user_scores: list[float] = []
        user_to_indices: dict[int, np.ndarray] = {}
        for user_id, frame in grouped:
            idx = frame.index.to_numpy(dtype=np.int64)
            user_ids.append(int(user_id))
            user_scores.append(float(frame["_confidence"].max()))
            user_to_indices[int(user_id)] = idx

        if not user_ids:
            return aug_only_train.iloc[0:0].copy()

        user_scores_arr = np.clip(np.asarray(user_scores, dtype=np.float64), 1e-8, None)
        user_scores_arr = user_scores_arr / user_scores_arr.sum()
        user_pick_count = min(keep_count, len(user_ids))
        chosen_user_pos = np.sort(rng.choice(len(user_ids), size=user_pick_count, replace=False, p=user_scores_arr))

        selected_indices: list[int] = []
        for pos in chosen_user_pos.tolist():
            user_id = user_ids[pos]
            candidate_idx = user_to_indices[user_id]
            candidate_conf = work.loc[candidate_idx, "_confidence"].to_numpy(dtype=np.float64)
            candidate_conf = np.clip(candidate_conf, 1e-8, None)
            candidate_conf = candidate_conf / candidate_conf.sum()
            selected_local = int(rng.choice(candidate_idx, size=1, replace=False, p=candidate_conf)[0])
            selected_indices.append(selected_local)

        if len(selected_indices) < keep_count:
            remaining_mask = np.ones(len(work), dtype=bool)
            remaining_mask[np.asarray(selected_indices, dtype=np.int64)] = False
            remaining = work.loc[remaining_mask].reset_index(drop=True)
            extra_count = keep_count - len(selected_indices)
            if not remaining.empty and extra_count > 0:
                remaining_conf = np.clip(
                    compute_aug_confidence(remaining, base_scheme, sampling_llm_alpha).astype(np.float64),
                    1e-8,
                    None,
                )
                remaining_conf = remaining_conf / remaining_conf.sum()
                extra_selected = np.sort(
                    rng.choice(len(remaining), size=min(extra_count, len(remaining)), replace=False, p=remaining_conf)
                )
                extra_frame = remaining.iloc[extra_selected].drop(columns="_confidence").reset_index(drop=True)
            else:
                extra_frame = remaining.iloc[0:0].copy()
            base_frame = work.iloc[np.sort(np.asarray(selected_indices, dtype=np.int64))].drop(columns="_confidence").reset_index(drop=True)
            return pd.concat([base_frame, extra_frame], ignore_index=True)

        return work.iloc[np.sort(np.asarray(selected_indices, dtype=np.int64))].drop(columns="_confidence").reset_index(drop=True)
    if sampling_scheme == "uniform":
        selected = np.sort(rng.choice(len(aug_only_train), size=keep_count, replace=False))
    elif sampling_scheme.endswith("_topk"):
        confidence = compute_aug_confidence(aug_only_train, sampling_scheme, sampling_llm_alpha)
        ranked = aug_only_train.assign(_confidence=confidence).sort_values(
            by=["_confidence", "userid", "itemid"],
            ascending=[False, True, True],
            kind="mergesort",
        )
        return ranked.head(keep_count).drop(columns="_confidence").reset_index(drop=True)
    else:
        confidence = compute_aug_confidence(aug_only_train, sampling_scheme, sampling_llm_alpha).astype(np.float64)
        confidence = np.clip(confidence, 1e-8, None)
        confidence = confidence / confidence.sum()
        selected = np.sort(rng.choice(len(aug_only_train), size=keep_count, replace=False, p=confidence))
    return aug_only_train.iloc[selected].reset_index(drop=True)


def build_augmented_supervision_frame(
    sampled_augmented: pd.DataFrame,
    repeat_factor: int,
    weight_scheme: str,
    weight_min: float,
    weight_max: float,
    weight_llm_alpha: float,
    top_frac: float,
) -> pd.DataFrame:
    if sampled_augmented.empty or repeat_factor <= 0:
        return sampled_augmented.iloc[0:0].copy()

    aug_frame = sampled_augmented.copy()
    confidence = compute_aug_confidence(aug_frame, weight_scheme, weight_llm_alpha)
    keep_frac = max(0.0, min(1.0, float(top_frac)))
    if keep_frac <= 0.0:
        return sampled_augmented.iloc[0:0].copy()
    if keep_frac < 1.0:
        keep_count = max(1, int(np.ceil(len(aug_frame) * keep_frac)))
        aug_frame = aug_frame.assign(_confidence=confidence).sort_values(
            by=["_confidence", "userid", "itemid"],
            ascending=[False, True, True],
            kind="mergesort",
        ).head(keep_count).drop(columns="_confidence").reset_index(drop=True)
        confidence = compute_aug_confidence(aug_frame, weight_scheme, weight_llm_alpha)

    if weight_scheme == "none":
        sample_weight = np.ones(len(aug_frame), dtype=np.float32)
    else:
        sample_weight = weight_min + confidence * (weight_max - weight_min)
    aug_frame["sample_weight"] = sample_weight.astype(np.float32)

    repeated = pd.concat([aug_frame] * max(1, repeat_factor), ignore_index=True)
    repeated["userid"] = repeated["userid"].astype(np.int64)
    repeated["itemid"] = repeated["itemid"].astype(np.int64)
    repeated["sample_weight"] = repeated["sample_weight"].astype(np.float32)
    return repeated


def build_rcsa_supervision_frame(sampled_augmented: pd.DataFrame, repeat_factor: int) -> pd.DataFrame:
    if sampled_augmented.empty or repeat_factor <= 0:
        return sampled_augmented.iloc[0:0].copy()
    if "rcsa_weight" not in sampled_augmented.columns:
        raise ValueError("RCSA supervision requires an rcsa_weight column.")
    aug_frame = sampled_augmented.loc[:, ["userid", "itemid", "rcsa_weight"]].copy()
    aug_frame = aug_frame.rename(columns={"rcsa_weight": "sample_weight"})
    repeated = pd.concat([aug_frame] * max(1, repeat_factor), ignore_index=True)
    repeated["userid"] = repeated["userid"].astype(np.int64)
    repeated["itemid"] = repeated["itemid"].astype(np.int64)
    repeated["sample_weight"] = repeated["sample_weight"].astype(np.float32)
    return repeated


def build_rcsa_score_boost_frame(rcsa_frame: pd.DataFrame | None, boost_column: str) -> pd.DataFrame | None:
    if rcsa_frame is None or rcsa_frame.empty:
        return None
    if boost_column not in rcsa_frame.columns:
        raise ValueError(f"RCSA eval boost requires column {boost_column!r}.")
    boost_frame = rcsa_frame.loc[:, ["userid", "itemid", boost_column]].copy()
    boost_frame = boost_frame.rename(columns={boost_column: "score_boost"})
    boost_frame["userid"] = boost_frame["userid"].astype(np.int64)
    boost_frame["itemid"] = boost_frame["itemid"].astype(np.int64)
    boost_frame["score_boost"] = boost_frame["score_boost"].astype(np.float32)
    return boost_frame


def build_rcsa_user_blend_frame(
    rcsa_frame: pd.DataFrame | None,
    original_train: pd.DataFrame,
    top_users: int,
    weight_column: str,
) -> pd.DataFrame | None:
    if rcsa_frame is None or rcsa_frame.empty or top_users <= 0:
        return None
    if weight_column not in rcsa_frame.columns:
        raise ValueError(f"RCSA user blend requires column {weight_column!r}.")
    user_activity = original_train.groupby("userid").size().to_dict()
    item_users: dict[int, list[int]] = {}
    for item_id, frame in original_train.groupby("itemid"):
        users_for_item = sorted(
            (int(user_id) for user_id in frame["userid"].tolist()),
            key=lambda user_id: (-int(user_activity.get(user_id, 0)), user_id),
        )
        item_users[int(item_id)] = users_for_item[: int(top_users)]

    rows: list[tuple[int, int, float]] = []
    for row in rcsa_frame.loc[:, ["userid", "itemid", weight_column]].itertuples(index=False):
        user_id = int(row.userid)
        source_weight = float(getattr(row, weight_column))
        if source_weight <= 0.0:
            continue
        for proto_user in item_users.get(int(row.itemid), []):
            if proto_user == user_id:
                continue
            rows.append((user_id, int(proto_user), source_weight))
    if not rows:
        return None
    blend = pd.DataFrame(rows, columns=["userid", "proto_userid", "blend_weight"])
    blend = blend.groupby(["userid", "proto_userid"], as_index=False)["blend_weight"].sum()
    totals = blend.groupby("userid")["blend_weight"].transform("sum")
    blend["blend_weight"] = (blend["blend_weight"] / totals.clip(lower=1e-8)).astype(np.float32)
    logging.info(
        "rcsa_user_blend_stats rows=%s users=%s proto_users=%s top_users=%s weight_column=%s",
        len(blend),
        blend["userid"].nunique(),
        blend["proto_userid"].nunique(),
        top_users,
        weight_column,
    )
    return blend


def _minmax(values: np.ndarray, default: float = 0.0) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0:
        return values
    min_value = float(np.min(values))
    max_value = float(np.max(values))
    if max_value <= min_value:
        return np.full(values.shape, default, dtype=np.float32)
    return ((values - min_value) / (max_value - min_value + 1e-8)).astype(np.float32)


def _log_component_stats(prefix: str, values: np.ndarray) -> None:
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0:
        logging.info("%s_mean=0.0000 %s_q10=0.0000 %s_q50=0.0000 %s_q90=0.0000", prefix, prefix, prefix, prefix)
        return
    quantiles = np.quantile(values, [0.1, 0.5, 0.9])
    logging.info(
        "%s_mean=%.4f %s_q10=%.4f %s_q50=%.4f %s_q90=%.4f",
        prefix,
        float(np.mean(values)),
        prefix,
        float(quantiles[0]),
        prefix,
        float(quantiles[1]),
        prefix,
        float(quantiles[2]),
    )


def compute_social_support(
    aug_frame: pd.DataFrame,
    original_train: pd.DataFrame,
    trust_frame: pd.DataFrame,
) -> np.ndarray:
    if aug_frame.empty:
        return np.zeros(0, dtype=np.float32)
    item_users: dict[int, set[int]] = {}
    for item_id, frame in original_train.groupby("itemid"):
        item_users[int(item_id)] = set(int(user_id) for user_id in frame["userid"].tolist())

    social_neighbors: dict[int, set[int]] = {}
    for row in trust_frame.loc[:, ["trustee", "trustor"]].itertuples(index=False):
        src = int(row.trustee)
        dst = int(row.trustor)
        if src == dst:
            continue
        social_neighbors.setdefault(src, set()).add(dst)
        social_neighbors.setdefault(dst, set()).add(src)

    counts = np.zeros(len(aug_frame), dtype=np.float32)
    for idx, row in enumerate(aug_frame.loc[:, ["userid", "itemid"]].itertuples(index=False)):
        neighbors = social_neighbors.get(int(row.userid))
        users_for_item = item_users.get(int(row.itemid))
        if neighbors and users_for_item:
            counts[idx] = float(len(neighbors.intersection(users_for_item)))
    if counts.max() <= 0.0:
        return counts
    return (np.log1p(counts) / np.log1p(float(counts.max()))).astype(np.float32)


def compute_pop_balance(
    aug_frame: pd.DataFrame,
    original_train: pd.DataFrame,
    users: int,
    target: float = 0.35,
) -> np.ndarray:
    if aug_frame.empty:
        return np.zeros(0, dtype=np.float32)
    train_counts = original_train.groupby("itemid").size().to_dict()
    counts = np.asarray([float(train_counts.get(int(item_id), 0)) for item_id in aug_frame["itemid"].tolist()], dtype=np.float32)
    log_counts = np.log1p(counts)
    pop_norm = _minmax(log_counts, default=0.0)
    target = max(0.0, min(1.0, float(target)))
    denominator = max(target, 1.0 - target)
    balance = 1.0 - np.abs(pop_norm - target) / denominator
    return np.clip(balance, 0.0, 1.0).astype(np.float32)


def build_popularity_pools(original_train: pd.DataFrame, users: int, items: int, bins: int = 10) -> tuple[list[np.ndarray], np.ndarray]:
    counts = np.zeros(items, dtype=np.float32)
    item_counts = original_train.groupby("itemid").size()
    for item_id, count in item_counts.items():
        item_idx = int(item_id) - users
        if 0 <= item_idx < items:
            counts[item_idx] = float(count)
    pop_norm = _minmax(np.log1p(counts), default=0.0)
    bin_ids = np.minimum((pop_norm * bins).astype(np.int64), bins - 1)
    pools: list[np.ndarray] = []
    for bin_id in range(bins):
        item_indices = np.where(bin_ids == bin_id)[0].astype(np.int64)
        if len(item_indices) == 0:
            item_indices = np.arange(items, dtype=np.int64)
        pools.append(item_indices + users)
    return pools, bin_ids


def sample_popularity_matched_negatives(
    aug_frame: pd.DataFrame,
    original_rated_dict: dict[int, set[int]],
    users: int,
    items: int,
    pools: list[np.ndarray],
    item_bin_ids: np.ndarray,
    negative_count: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    negative_count = max(1, int(negative_count))
    all_items = np.arange(users, users + items, dtype=np.int64)
    negatives = np.empty((len(aug_frame), negative_count), dtype=np.int64)
    for row_idx, row in enumerate(aug_frame.loc[:, ["userid", "itemid"]].itertuples(index=False)):
        user_id = int(row.userid)
        pos_item = int(row.itemid)
        pos_item_idx = pos_item - users
        bin_id = int(item_bin_ids[pos_item_idx]) if 0 <= pos_item_idx < len(item_bin_ids) else 0
        pool = pools[bin_id] if 0 <= bin_id < len(pools) else all_items
        rated = original_rated_dict.get(user_id, set())
        selected: list[int] = []
        attempts = 0
        while len(selected) < negative_count and attempts < 16:
            sample_size = max(negative_count - len(selected), min(negative_count * 2, len(pool)))
            candidates = rng.choice(pool, size=sample_size, replace=len(pool) < sample_size)
            for candidate in candidates.tolist():
                candidate = int(candidate)
                if candidate != pos_item and candidate not in rated:
                    selected.append(candidate)
                    if len(selected) >= negative_count:
                        break
            attempts += 1
        attempts = 0
        while len(selected) < negative_count and attempts < negative_count * 20:
            candidate = int(rng.choice(all_items))
            if candidate != pos_item and candidate not in rated:
                selected.append(candidate)
            attempts += 1
        if not selected:
            selected.append(int(all_items[0]))
        while len(selected) < negative_count:
            selected.append(selected[-1])
        negatives[row_idx] = np.asarray(selected[:negative_count], dtype=np.int64)
    return negatives


def compute_teacher_support(
    model: HDSR,
    graph_rec: Data,
    aug_frame: pd.DataFrame,
    original_rated_dict: dict[int, set[int]],
    original_train: pd.DataFrame,
    users: int,
    items: int,
    negative_count: int,
    seed: int,
    device: str,
    mode: str = "relative",
    temperature: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    if aug_frame.empty:
        empty = np.zeros(0, dtype=np.float32)
        return empty, empty
    pools, item_bin_ids = build_popularity_pools(original_train, users, items)
    neg_matrix = sample_popularity_matched_negatives(
        aug_frame=aug_frame,
        original_rated_dict=original_rated_dict,
        users=users,
        items=items,
        pools=pools,
        item_bin_ids=item_bin_ids,
        negative_count=negative_count,
        seed=seed,
    )
    model.eval()
    margins: list[np.ndarray] = []
    with torch.no_grad():
        all_layer = model.compute(graph_rec, model.user_item_emb.weight, graph_rec.edge_index, model.layer, "rec", False)
        chunk_size = 2048
        user_values = aug_frame["userid"].to_numpy(dtype=np.int64)
        item_values = aug_frame["itemid"].to_numpy(dtype=np.int64)
        for start_idx in range(0, len(aug_frame), chunk_size):
            end_idx = min(start_idx + chunk_size, len(aug_frame))
            user_tensor = torch.as_tensor(user_values[start_idx:end_idx], dtype=torch.long, device=device)
            item_tensor = torch.as_tensor(item_values[start_idx:end_idx], dtype=torch.long, device=device)
            neg_tensor = torch.as_tensor(neg_matrix[start_idx:end_idx], dtype=torch.long, device=device)
            user_emb = all_layer[user_tensor]
            pos_emb = all_layer[item_tensor]
            neg_emb = all_layer[neg_tensor]
            pos_score = torch.sum(user_emb * pos_emb, dim=-1)
            neg_score = torch.sum(user_emb.unsqueeze(1) * neg_emb, dim=-1).mean(dim=1)
            margins.append((pos_score - neg_score).detach().cpu().numpy())
    raw_margin = np.concatenate(margins, axis=0).astype(np.float32)
    relative_support = _minmax(raw_margin, default=0.5)
    temperature = max(1e-6, float(temperature))
    scaled_margin = np.clip(raw_margin / temperature, -50.0, 50.0)
    sigmoid_support = (1.0 / (1.0 + np.exp(-scaled_margin))).astype(np.float32)
    if mode == "sigmoid":
        support = sigmoid_support
    elif mode == "hybrid":
        support = (0.5 * relative_support + 0.5 * sigmoid_support).astype(np.float32)
    else:
        support = relative_support
    return np.clip(support, 0.0, 1.0).astype(np.float32), raw_margin


def build_rcsa_augmented_train(
    augmented_only_train: pd.DataFrame,
    original_train: pd.DataFrame,
    original_rated_dict: dict[int, set[int]],
    trust_frame: pd.DataFrame,
    model: HDSR,
    graph_rec: Data,
    users: int,
    items: int,
    device: str,
    seed: int,
    min_confidence: float,
    top_frac: float,
    min_retain_frac: float | None,
    teacher_negatives: int,
    teacher_mode: str,
    teacher_temperature: float,
    pop_target: float,
    weight_min: float,
    weight_max: float,
    max_edges_per_user: int,
    component_weights: dict[str, float],
) -> pd.DataFrame:
    if augmented_only_train.empty:
        return augmented_only_train.copy()
    work = augmented_only_train.copy().reset_index(drop=True)
    work["social_support"] = compute_social_support(work, original_train, trust_frame)
    teacher_support, teacher_margin = compute_teacher_support(
        model=model,
        graph_rec=graph_rec,
        aug_frame=work,
        original_rated_dict=original_rated_dict,
        original_train=original_train,
        users=users,
        items=items,
        negative_count=teacher_negatives,
        seed=seed,
        device=device,
        mode=teacher_mode,
        temperature=teacher_temperature,
    )
    work["teacher_support"] = teacher_support
    work["teacher_margin"] = teacher_margin
    work["pop_balance"] = compute_pop_balance(work, original_train, users, target=pop_target)

    components = {
        "teacher": np.clip(work["teacher_support"].to_numpy(dtype=np.float32), 0.0, 1.0),
        "llm": np.clip(work["llm_weight"].to_numpy(dtype=np.float32), 0.0, 1.0),
        "struct": np.clip(work["struct_weight"].to_numpy(dtype=np.float32), 0.0, 1.0),
        "social": np.clip(work["social_support"].to_numpy(dtype=np.float32), 0.0, 1.0),
        "pop": np.clip(work["pop_balance"].to_numpy(dtype=np.float32), 0.0, 1.0),
    }
    weights = {key: max(0.0, float(component_weights.get(key, 0.0))) for key in components}
    weight_sum = sum(weights.values())
    if weight_sum <= 0.0:
        weights = {"teacher": 0.30, "llm": 0.25, "struct": 0.20, "social": 0.15, "pop": 0.10}
        weight_sum = 1.0
    weights = {key: value / weight_sum for key, value in weights.items()}
    rcsa_confidence = np.zeros(len(work), dtype=np.float32)
    for key, values in components.items():
        rcsa_confidence += float(weights[key]) * values
    work["rcsa_confidence"] = np.clip(rcsa_confidence, 0.0, 1.0).astype(np.float32)

    raw_rows = int(len(work))
    keep_count = raw_rows
    top_frac = max(0.0, min(1.0, float(top_frac)))
    if top_frac <= 0.0:
        keep_count = 0
    elif top_frac < 1.0:
        keep_count = max(1, int(np.ceil(raw_rows * top_frac)))
    if min_retain_frac is None:
        min_keep_count = keep_count
        logged_min_retain_frac = top_frac
    else:
        logged_min_retain_frac = max(0.0, min(1.0, float(min_retain_frac)))
        if logged_min_retain_frac <= 0.0:
            min_keep_count = 0
        else:
            min_keep_count = max(1, int(np.ceil(raw_rows * logged_min_retain_frac)))
        min_keep_count = min(min_keep_count, keep_count)
    ranked = work.sort_values(
        by=["rcsa_confidence", "userid", "itemid"],
        ascending=[False, True, True],
        kind="mergesort",
    )
    if max_edges_per_user > 0:
        ranked = ranked.groupby("userid", sort=False).head(int(max_edges_per_user)).reset_index(drop=True)
    ranked_rows = int(len(ranked))
    keep_count = min(keep_count, ranked_rows)
    min_keep_count = min(min_keep_count, keep_count)
    filtered = ranked[ranked["rcsa_confidence"] >= float(min_confidence)]
    threshold_rows = int(len(filtered))
    fallback_rows = 0
    if min_keep_count > 0 and len(filtered) < min_keep_count:
        fallback_rows = int(min_keep_count - len(filtered))
        filtered = ranked.head(min_keep_count)
    if keep_count < len(filtered):
        filtered = filtered.head(keep_count)
    filtered = filtered.reset_index(drop=True).copy()
    if filtered.empty:
        logging.info(
            "rcsa_filter_stats raw_rows=%s ranked_rows=%s threshold_rows=%s fallback_rows=%s kept_rows=0 users=0 items=0 min_confidence=%.4f top_frac=%.4f min_retain_frac=%.4f max_edges_per_user=%s",
            raw_rows,
            ranked_rows,
            threshold_rows,
            fallback_rows,
            min_confidence,
            top_frac,
            logged_min_retain_frac,
            max_edges_per_user,
        )
        return filtered
    filtered["rcsa_weight"] = (
        float(weight_min) + filtered["rcsa_confidence"].astype(np.float32) * (float(weight_max) - float(weight_min))
    ).astype(np.float32)
    rcsa_values = filtered["rcsa_confidence"].to_numpy(dtype=np.float32)
    weight_values = filtered["rcsa_weight"].to_numpy(dtype=np.float32)
    logging.info(
        "rcsa_filter_stats raw_rows=%s ranked_rows=%s threshold_rows=%s fallback_rows=%s kept_rows=%s users=%s items=%s min_confidence=%.4f top_frac=%.4f min_retain_frac=%.4f max_edges_per_user=%s",
        raw_rows,
        ranked_rows,
        threshold_rows,
        fallback_rows,
        len(filtered),
        filtered["userid"].nunique(),
        filtered["itemid"].nunique(),
        min_confidence,
        top_frac,
        logged_min_retain_frac,
        max_edges_per_user,
    )
    logging.info(
        "rcsa_weight_config teacher=%.4f llm=%.4f struct=%.4f social=%.4f pop=%.4f weight_min=%.4f weight_max=%.4f",
        weights["teacher"],
        weights["llm"],
        weights["struct"],
        weights["social"],
        weights["pop"],
        weight_min,
        weight_max,
    )
    logging.info(
        "rcsa_score_stats rcsa_mean=%.4f rcsa_q10=%.4f rcsa_q50=%.4f rcsa_q90=%.4f weight_mean=%.4f weight_q10=%.4f weight_q50=%.4f weight_q90=%.4f",
        float(np.mean(rcsa_values)),
        float(np.quantile(rcsa_values, 0.1)),
        float(np.quantile(rcsa_values, 0.5)),
        float(np.quantile(rcsa_values, 0.9)),
        float(np.mean(weight_values)),
        float(np.quantile(weight_values, 0.1)),
        float(np.quantile(weight_values, 0.5)),
        float(np.quantile(weight_values, 0.9)),
    )
    logging.info(
        "rcsa_component_stats teacher_mean=%.4f llm_mean=%.4f struct_mean=%.4f social_mean=%.4f pop_mean=%.4f",
        float(filtered["teacher_support"].mean()),
        float(filtered["llm_weight"].mean()),
        float(filtered["struct_weight"].mean()),
        float(filtered["social_support"].mean()),
        float(filtered["pop_balance"].mean()),
    )
    logging.info(
        "rcsa_teacher_margin_stats mode=%s temperature=%.4f margin_mean=%.4f margin_q10=%.4f margin_q50=%.4f margin_q90=%.4f",
        teacher_mode,
        teacher_temperature,
        float(filtered["teacher_margin"].mean()),
        float(filtered["teacher_margin"].quantile(0.1)),
        float(filtered["teacher_margin"].quantile(0.5)),
        float(filtered["teacher_margin"].quantile(0.9)),
    )
    return filtered


def build_weighted_epoch_train(
    original_train: pd.DataFrame,
    sampled_augmented: pd.DataFrame,
    weight_scheme: str,
    weight_min: float,
    weight_max: float,
    weight_llm_alpha: float,
) -> pd.DataFrame:
    original_weighted = original_train.loc[:, ["userid", "itemid", "rating"]].copy()
    original_weighted["sample_weight"] = np.float32(1.0)
    original_weighted["is_augmented"] = np.int64(0)
    if sampled_augmented.empty:
        return original_weighted

    aug_weighted = sampled_augmented.loc[:, ["userid", "itemid", "rating", "struct_weight", "llm_weight"]].copy()
    confidence = compute_aug_confidence(aug_weighted, weight_scheme, weight_llm_alpha)
    if weight_scheme == "none":
        sample_weight = np.ones(len(aug_weighted), dtype=np.float32)
    else:
        sample_weight = weight_min + confidence * (weight_max - weight_min)
    aug_weighted["sample_weight"] = sample_weight.astype(np.float32)
    aug_weighted["is_augmented"] = np.int64(1)
    aug_weighted = aug_weighted[["userid", "itemid", "rating", "sample_weight", "is_augmented"]]
    return pd.concat([original_weighted, aug_weighted], ignore_index=True)


def compute_selection_score(metrics: dict[str, np.ndarray], mode: str) -> float:
    recall = metrics["recall"]
    ndcg = metrics["ndcg"]
    if mode == "front":
        return float(recall[0] + ndcg[0] + recall[1] + ndcg[1])
    if mode == "front_weighted":
        return float(2.0 * (recall[0] + ndcg[0]) + recall[1] + ndcg[1])
    if mode == "balanced":
        return float(recall[0] + ndcg[0] + recall[1] + ndcg[1] + recall[2] + ndcg[2])
    return float(recall[1] + ndcg[1] + recall[2] + ndcg[2])


def build_augmented_train(
    loader: MyLoader,
    dataset: str,
    seed: int,
    data_root: Path,
    fpsrec_config_path: Path,
    llm_top_k_items: int,
    llm_top_k_users: int,
    boundary_ratio: float,
    boundary_user_ratio: float | None,
    boundary_item_ratio: float | None,
    time_match_mode: str,
    aug_popularity_mode: str,
    aug_min_llm_weight: float,
    augment_cache_version: str | None,
) -> tuple[pd.DataFrame, int]:
    dataset_name = "Yelp" if dataset == "Yelp2018" else dataset
    fpsrec_config = merge_config(fpsrec_config_path, dataset_name)
    fpsrec_config["llm_top_k_items"] = llm_top_k_items
    fpsrec_config["llm_top_k_users"] = llm_top_k_users
    fpsrec_config["boundary_ratio"] = boundary_ratio
    if boundary_user_ratio is not None:
        fpsrec_config["boundary_user_ratio"] = boundary_user_ratio
    if boundary_item_ratio is not None:
        fpsrec_config["boundary_item_ratio"] = boundary_item_ratio
    fpsrec_config["time_match_mode"] = time_match_mode
    fpsrec_config["aug_popularity_mode"] = aug_popularity_mode
    fpsrec_config["aug_min_llm_weight"] = aug_min_llm_weight
    if augment_cache_version is not None:
        fpsrec_config["augment_cache_version"] = augment_cache_version

    cache_root = data_root.parent / "results" / "cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    effective_boundary_user_ratio = float(fpsrec_config.get("boundary_user_ratio", boundary_ratio))
    effective_boundary_item_ratio = float(fpsrec_config.get("boundary_item_ratio", boundary_ratio))
    cache_version = str(fpsrec_config.get("augment_cache_version", "v2_globalnorm")).replace("/", "_")
    cache_tag = "_".join(
        [
            f"u{llm_top_k_users}",
            f"i{llm_top_k_items}",
            f"bu{format_cache_value(effective_boundary_user_ratio)}",
            f"bi{format_cache_value(effective_boundary_item_ratio)}",
            f"tm{format_cache_value(time_match_mode)}",
            f"pop{format_cache_value(aug_popularity_mode)}",
            f"min{format_cache_value(round(float(aug_min_llm_weight), 6))}",
        ]
    )
    cache_path = cache_root / (
        f"fpsrec_aug_{cache_version}_{dataset_name.lower()}_seed{seed}_{cache_tag}.tsv"
    )

    logging.info("augment_bundle_loading dataset=%s data_root=%s cache_version=%s", dataset_name, data_root, cache_version)
    bundle = FPSRecDataBundle(data_root=data_root, dataset=dataset_name, seed=seed)
    logging.info("augment_bundle_ready source=%s format=%s train=%s social=%s", bundle.source_dir, bundle.source_format, len(bundle.train), len(bundle.social))
    time_artifacts = bundle._get_time_artifacts(fpsrec_config)
    logging.info(
        "time_stats mode=%s boundary_user_ratio=%.4f boundary_item_ratio=%.4f "
        "user_candidates=%s item_candidates=%s boundary_users=%s boundary_items=%s "
        "boundary_low_users=%s boundary_high_users=%s boundary_low_items=%s boundary_high_items=%s matched_low_users=%s",
        time_artifacts["time_match_mode"],
        float(time_artifacts["boundary_user_ratio"]),
        float(time_artifacts["boundary_item_ratio"]),
        time_artifacts["user_candidate_count"],
        time_artifacts["item_candidate_count"],
        len(time_artifacts["boundary_users"]),
        len(time_artifacts["boundary_items"]),
        time_artifacts["boundary_low_user_count"],
        time_artifacts["boundary_high_user_count"],
        time_artifacts["boundary_low_item_count"],
        time_artifacts["boundary_high_item_count"],
        time_artifacts["matched_low_user_count"],
    )
    if cache_path.exists():
        augmented_df = pd.read_csv(
            cache_path,
            sep="\t",
            header=None,
            names=["user_id", "item_id", "rating", "struct_weight", "llm_weight", "is_augmented"],
        )
        logging.info("augment_edges_cache_hit path=%s rows=%s", cache_path, len(augmented_df))
    else:
        augmented_df = bundle._build_augmented_edges(
            config=fpsrec_config,
            llm_backend="offline_pattern",
            use_time=True,
            use_llm=True,
        )
        augmented_df.to_csv(cache_path, sep="\t", header=False, index=False)
        logging.info("augment_edges_built rows=%s cache_path=%s", len(augmented_df), cache_path)
    if augmented_df.empty:
        return loader.train.iloc[0:0].copy(), 0

    logging.info(
        "augment_pool_stats rows=%s users=%s items=%s llm_min=%.4f llm_max=%.4f struct_min=%.4f struct_max=%.4f",
        len(augmented_df),
        augmented_df["user_id"].nunique(),
        augmented_df["item_id"].nunique(),
        float(augmented_df["llm_weight"].min()),
        float(augmented_df["llm_weight"].max()),
        float(augmented_df["struct_weight"].min()),
        float(augmented_df["struct_weight"].max()),
    )

    augmented_train = augmented_df.rename(
        columns={"user_id": "userid", "item_id": "itemid"}
    )[["userid", "itemid", "rating", "struct_weight", "llm_weight", "is_augmented"]].copy()
    augmented_train["userid"] = augmented_train["userid"].astype(np.int64)
    augmented_train["itemid"] = augmented_train["itemid"].astype(np.int64) + loader.users
    augmented_train["rating"] = np.rint(augmented_train["rating"].astype(np.float32)).astype(np.int64)
    base_train = loader.train.copy()
    base_pairs = set(zip(base_train["userid"].tolist(), base_train["itemid"].tolist(), strict=False))
    before_dedup_rows = len(augmented_train)
    augmented_train = augmented_train.drop_duplicates(subset=["userid", "itemid"], keep="first").reset_index(drop=True)
    keep_mask = [
        (int(row.userid), int(row.itemid)) not in base_pairs
        for row in augmented_train.itertuples(index=False)
    ]
    filtered_augmented = augmented_train.loc[keep_mask].reset_index(drop=True)
    added_edges = int(len(filtered_augmented))
    logging.info(
        "augment_filter_stats cache_rows=%s dedup_rows=%s final_rows=%s duplicate_removed=%s existing_train_removed=%s",
        before_dedup_rows,
        len(augmented_train),
        added_edges,
        before_dedup_rows - len(augmented_train),
        len(augmented_train) - added_edges,
    )
    return filtered_augmented, added_edges


def main() -> None:
    args = parse_args()
    if args.aug_reliability_mode == "rcsa":
        if args.aug_extra_loss_weight == 0.0:
            args.aug_extra_loss_weight = 0.02
        if args.aug_extra_repeat_factor == 0:
            args.aug_extra_repeat_factor = 1
        if args.aug_extra_start_epoch == 0:
            args.aug_extra_start_epoch = args.rcsa_refresh_epoch
        if args.aug_main_strategy != "aux_only":
            logging.warning("RCSA is designed for aux_only; current aug_main_strategy=%s", args.aug_main_strategy)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_tag = f"_{format_cache_value(args.run_tag)}" if args.run_tag else ""
    log_path = args.log_dir / f"fpsrec_hdsr_backbone_{args.dataset.lower()}_seed{args.seed}_e{args.epochs}{run_tag}_{timestamp}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.FileHandler(log_path, encoding="utf-8"), logging.StreamHandler()],
        force=True,
    )
    logging.info("log_file=%s", log_path)

    config = {
        "dataset": args.dataset,
        "device": args.device,
        "dim": 64,
        "num_epoch": args.epochs,
    }
    with open(Path("./config") / f"config_{args.dataset}.json", "r", encoding="utf-8") as handle:
        best_hyperparam = json.load(handle)
    config.update(best_hyperparam)
    config["patience"] = args.patience
    if args.save_path is None:
        ckpt_dir = Path("../ckpts")
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        config["save_path"] = str(ckpt_dir / f"fpsrec_hdsr_backbone_{args.dataset.lower()}_{args.seed}_e{args.epochs}.pt")
    else:
        args.save_path.parent.mkdir(parents=True, exist_ok=True)
        config["save_path"] = str(args.save_path)

    for key, value in config.items():
        logging.info("%s=%s", key, value)

    init_seed(args.seed, True)
    loader = MyLoader(config)
    logging.info("loader_ready users=%s items=%s train=%s valid=%s test=%s social=%s", loader.users, loader.items, len(loader.train), len(loader.valid), len(loader.test), len(loader.trust))
    original_train = loader.train.copy()
    original_rated_dict = {user: set(items) for user, items in loader.rated_dict.items()}
    graph_rec_base, graph_soc_base = build_graph_from_train(original_train, loader.trust, config, config["device"])
    logging.info("base_graph_ready rec_edges=%s social_edges=%s", graph_rec_base.edge_index.size(1), graph_soc_base.edge_index.size(1))
    train_loader_rec_base = build_cf_loader(original_train, original_rated_dict, loader.users, loader.items, config["trainbatch"])
    logging.info("base_train_loader_ready batches=%s", len(train_loader_rec_base))

    augmented_only_train, added_edges = build_augmented_train(
        loader=loader,
        dataset=args.dataset,
        seed=args.seed,
        data_root=args.data_root,
        fpsrec_config_path=args.fpsrec_config,
        llm_top_k_items=args.llm_top_k_items,
        llm_top_k_users=args.llm_top_k_users,
        boundary_ratio=args.boundary_ratio,
        boundary_user_ratio=args.boundary_user_ratio,
        boundary_item_ratio=args.boundary_item_ratio,
        time_match_mode=args.time_match_mode,
        aug_popularity_mode=args.aug_popularity_mode,
        aug_min_llm_weight=args.aug_min_llm_weight,
        augment_cache_version=args.augment_cache_version,
    )
    logging.info("augmented_edges_added=%s", added_edges)
    if added_edges > 0:
        llm_quantiles = augmented_only_train["llm_weight"].quantile([0.1, 0.5, 0.9]).to_dict()
        struct_quantiles = augmented_only_train["struct_weight"].quantile([0.1, 0.5, 0.9]).to_dict()
        logging.info(
            "augmented_edge_stats users=%s items=%s itemid_min=%s itemid_max=%s",
            augmented_only_train["userid"].nunique(),
            augmented_only_train["itemid"].nunique(),
            int(augmented_only_train["itemid"].min()),
            int(augmented_only_train["itemid"].max()),
        )
        logging.info(
            "augmented_weight_stats struct_mean=%.4f llm_mean=%.4f struct_q10=%.4f struct_q50=%.4f struct_q90=%.4f llm_q10=%.4f llm_q50=%.4f llm_q90=%.4f",
            float(augmented_only_train["struct_weight"].mean()),
            float(augmented_only_train["llm_weight"].mean()),
            float(struct_quantiles[0.1]),
            float(struct_quantiles[0.5]),
            float(struct_quantiles[0.9]),
            float(llm_quantiles[0.1]),
            float(llm_quantiles[0.5]),
            float(llm_quantiles[0.9]),
        )
        logging.info(
            "augmented_config mode=%s warmup_epochs=%s aug_sample_init=%.4f aug_sample_max=%.4f aug_ramp_epochs=%s "
            "boundary_ratio=%.4f boundary_user_ratio=%s boundary_item_ratio=%s time_match_mode=%s aug_popularity_mode=%s aug_min_llm_weight=%.4f",
            args.augment_mode,
            args.warmup_epochs,
            args.aug_sample_init,
            args.aug_sample_max,
            args.aug_ramp_epochs,
            args.boundary_ratio,
            args.boundary_user_ratio,
            args.boundary_item_ratio,
            args.time_match_mode,
            args.aug_popularity_mode,
            args.aug_min_llm_weight,
        )
        logging.info(
            "augmented_sampling_config scheme=%s llm_alpha=%.3f anchor_frac=%.3f main_strategy=%s main_weight_scheme=%s main_weight_range=[%.3f, %.3f] best_score_metric=%s",
            args.aug_sampling_scheme,
            args.aug_sampling_llm_alpha,
            args.aug_anchor_frac,
            args.aug_main_strategy,
            args.aug_main_weight_scheme,
            args.aug_main_weight_min,
            args.aug_main_weight_max,
            args.best_score_metric,
        )
        logging.info(
            "augmented_extra_config loss_weight=%.4f repeat_factor=%s batch_size=%s start_epoch=%s top_frac=%.3f weight_scheme=%s weight_range=[%.3f, %.3f] llm_alpha=%.3f",
            args.aug_extra_loss_weight,
            args.aug_extra_repeat_factor,
            args.aug_extra_batch_size,
            args.aug_extra_start_epoch,
            args.aug_extra_top_frac,
            args.aug_weight_scheme,
            args.aug_weight_min,
            args.aug_weight_max,
            args.aug_weight_llm_alpha,
        )
        logging.info(
            "augmented_reliability_config mode=%s rcsa_min_confidence=%.4f rcsa_top_frac=%.4f rcsa_teacher_negatives=%s "
            "rcsa_weight_range=[%.3f, %.3f] rcsa_refresh_epoch=%s rcsa_refresh_min_score=%.6f rcsa_min_retain_frac=%s "
            "rcsa_teacher_mode=%s rcsa_teacher_temperature=%.4f rcsa_pop_target=%.4f rcsa_max_edges_per_user=%s "
            "rcsa_eval_boost_weight=%.4f rcsa_eval_boost_column=%s "
            "rcsa_user_blend_weight=%.4f rcsa_user_blend_top_users=%s rcsa_user_blend_column=%s "
            "rcsa_component_weights=[teacher=%.3f,llm=%.3f,struct=%.3f,social=%.3f,pop=%.3f]",
            args.aug_reliability_mode,
            args.rcsa_min_confidence,
            args.rcsa_top_frac,
            args.rcsa_teacher_negatives,
            args.rcsa_weight_min,
            args.rcsa_weight_max,
            args.rcsa_refresh_epoch,
            args.rcsa_refresh_min_score,
            "None" if args.rcsa_min_retain_frac is None else f"{args.rcsa_min_retain_frac:.4f}",
            args.rcsa_teacher_mode,
            args.rcsa_teacher_temperature,
            args.rcsa_pop_target,
            args.rcsa_max_edges_per_user,
            args.rcsa_eval_boost_weight,
            args.rcsa_eval_boost_column,
            args.rcsa_user_blend_weight,
            args.rcsa_user_blend_top_users,
            args.rcsa_user_blend_column,
            args.rcsa_teacher_weight,
            args.rcsa_llm_weight,
            args.rcsa_struct_weight,
            args.rcsa_social_weight,
            args.rcsa_pop_weight,
        )
    augmented_train_full = pd.concat([original_train, augmented_only_train], ignore_index=True) if added_edges > 0 else original_train.copy()
    augmented_rated_dict_full = build_rated_dict(augmented_train_full)
    graph_rec_aug_full = None
    graph_soc_aug_full = None
    if args.augment_mode == "graph_switch" and added_edges > 0:
        graph_rec_aug_full, graph_soc_aug_full = build_graph_from_train(augmented_train_full, loader.trust, config, config["device"])
        logging.info(
            "aug_graph_ready rec_edges=%s social_edges=%s train=%s",
            graph_rec_aug_full.edge_index.size(1),
            graph_soc_aug_full.edge_index.size(1),
            len(augmented_train_full),
        )

    train_loader_soc, _ = loader.get_sg_loader(bs=config["trainbatch"])
    model = HDSR(config).to(config["device"])
    if args.resume_ckpt is not None:
        resume_state = torch.load(args.resume_ckpt, map_location=config["device"])
        model.load_state_dict(resume_state)
        logging.info("resume_ckpt=%s resume_epoch=%s resume_best_score=%.6f", args.resume_ckpt, args.resume_epoch, args.resume_best_score)
        if float(args.resume_best_score) > 0.0:
            save(model, config)
            logging.info(
                "resume_best_initialized score=%.6f best_epoch=%s save_path=%s",
                args.resume_best_score,
                args.resume_best_epoch,
                config["save_path"],
            )
    optimizer = optim.Adam(model.parameters(), lr=config["lr"])

    best_score = float(args.resume_best_score)
    best_epoch = int(args.resume_best_epoch)
    best_valid = None
    best_used_augmented = False
    best_used_eval_boost = False
    best_score_adjustments: pd.DataFrame | None = None
    best_user_blend: pd.DataFrame | None = None
    patience = config["patience"]
    gpu_peak_mb = 0.0
    if torch.cuda.is_available() and str(config["device"]).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    rcsa_augmented_train: pd.DataFrame | None = None
    effective_rcsa_refresh_epoch = max(int(args.rcsa_refresh_epoch), int(args.warmup_epochs) + 1)
    rcsa_component_weights = {
        "teacher": args.rcsa_teacher_weight,
        "llm": args.rcsa_llm_weight,
        "struct": args.rcsa_struct_weight,
        "social": args.rcsa_social_weight,
        "pop": args.rcsa_pop_weight,
    }

    start_epoch = max(1, int(args.resume_epoch) + 1)
    for epoch in range(start_epoch, config["num_epoch"] + 1):
        use_augmented = epoch > args.warmup_epochs and added_edges > 0
        aug_keep_ratio = 0.0
        sampled_added = 0
        sampled_users = 0
        graph_rec = graph_rec_base
        graph_soc = graph_soc_base
        train_loader_rec = train_loader_rec_base
        aug_supervision_loader = None
        aug_supervision_rows = 0
        aug_supervision_batches = 0
        aug_supervision_weight_mean = 0.0
        main_weight_mean = 1.0
        rcsa_refreshed_this_epoch = False
        eval_score_adjustments = None
        eval_user_blend = None

        if use_augmented:
            augmented_source_train = augmented_only_train
            if args.aug_reliability_mode == "rcsa":
                if rcsa_augmented_train is None and epoch >= effective_rcsa_refresh_epoch:
                    if args.rcsa_refresh_min_score > 0.0 and best_score < args.rcsa_refresh_min_score:
                        logging.info(
                            "rcsa_refresh_wait epoch=%s best_score=%.6f min_score=%.6f raw_rows=%s",
                            epoch,
                            best_score,
                            args.rcsa_refresh_min_score,
                            len(augmented_only_train),
                        )
                    else:
                        logging.info(
                            "rcsa_refresh_start epoch=%s raw_rows=%s teacher_negatives=%s best_score=%.6f",
                            epoch,
                            len(augmented_only_train),
                            args.rcsa_teacher_negatives,
                            best_score,
                        )
                        rcsa_augmented_train = build_rcsa_augmented_train(
                            augmented_only_train=augmented_only_train,
                            original_train=original_train,
                            original_rated_dict=original_rated_dict,
                            trust_frame=loader.trust,
                            model=model,
                            graph_rec=graph_rec_base,
                            users=loader.users,
                            items=loader.items,
                            device=config["device"],
                            seed=args.seed + epoch,
                            min_confidence=args.rcsa_min_confidence,
                            top_frac=args.rcsa_top_frac,
                            min_retain_frac=args.rcsa_min_retain_frac,
                            teacher_negatives=args.rcsa_teacher_negatives,
                            teacher_mode=args.rcsa_teacher_mode,
                            teacher_temperature=args.rcsa_teacher_temperature,
                            pop_target=args.rcsa_pop_target,
                            weight_min=args.rcsa_weight_min,
                            weight_max=args.rcsa_weight_max,
                            max_edges_per_user=args.rcsa_max_edges_per_user,
                            component_weights=rcsa_component_weights,
                        )
                        logging.info(
                            "rcsa_refresh_ready epoch=%s kept_rows=%s users=%s items=%s",
                            epoch,
                            len(rcsa_augmented_train),
                            rcsa_augmented_train["userid"].nunique() if not rcsa_augmented_train.empty else 0,
                            rcsa_augmented_train["itemid"].nunique() if not rcsa_augmented_train.empty else 0,
                        )
                        rcsa_refreshed_this_epoch = True
                if rcsa_augmented_train is None or rcsa_augmented_train.empty:
                    use_augmented = False
                    augmented_source_train = augmented_only_train.iloc[0:0].copy()
                else:
                    augmented_source_train = rcsa_augmented_train
                    if args.rcsa_eval_boost_weight > 0.0:
                        eval_score_adjustments = build_rcsa_score_boost_frame(
                            rcsa_augmented_train,
                            args.rcsa_eval_boost_column,
                        )
                    if args.rcsa_user_blend_weight > 0.0:
                        eval_user_blend = build_rcsa_user_blend_frame(
                            rcsa_augmented_train,
                            original_train,
                            args.rcsa_user_blend_top_users,
                            args.rcsa_user_blend_column,
                        )

        if use_augmented:
            aug_keep_ratio = compute_aug_keep_ratio(
                epoch=epoch,
                warmup_epochs=args.warmup_epochs,
                init_ratio=args.aug_sample_init,
                max_ratio=args.aug_sample_max,
                ramp_epochs=args.aug_ramp_epochs,
            )
            sampled_augmented = sample_augmented_edges(
                augmented_source_train,
                aug_keep_ratio,
                args.seed,
                epoch,
                args.aug_sampling_scheme,
                args.aug_sampling_llm_alpha,
                args.aug_anchor_frac,
            )
            sampled_added = int(len(sampled_augmented))
            sampled_users = int(sampled_augmented["userid"].nunique()) if sampled_added > 0 else 0
            epoch_train = pd.concat([original_train, sampled_augmented], ignore_index=True)
            epoch_rated_dict = build_rated_dict(epoch_train)
            if args.aug_main_strategy == "merge":
                train_loader_rec = build_cf_loader(epoch_train, epoch_rated_dict, loader.users, loader.items, config["trainbatch"])
            elif args.aug_main_strategy == "weighted_merge":
                weighted_epoch_train = build_weighted_epoch_train(
                    original_train=original_train,
                    sampled_augmented=sampled_augmented,
                    weight_scheme=args.aug_main_weight_scheme,
                    weight_min=args.aug_main_weight_min,
                    weight_max=args.aug_main_weight_max,
                    weight_llm_alpha=args.aug_sampling_llm_alpha,
                )
                main_weight_mean = float(weighted_epoch_train["sample_weight"].mean())
                train_loader_rec = build_mixed_cf_loader(
                    train_frame=weighted_epoch_train,
                    rated_dict_base=original_rated_dict,
                    rated_dict_aug=epoch_rated_dict,
                    users=loader.users,
                    items=loader.items,
                    batch_size=config["trainbatch"],
                )
            else:
                train_loader_rec = train_loader_rec_base
            if (
                args.aug_extra_loss_weight > 0.0
                and sampled_added > 0
                and args.aug_extra_repeat_factor > 0
                and epoch >= args.aug_extra_start_epoch
            ):
                if args.aug_reliability_mode == "rcsa":
                    aug_supervision_frame = build_rcsa_supervision_frame(
                        sampled_augmented=sampled_augmented,
                        repeat_factor=args.aug_extra_repeat_factor,
                    )
                else:
                    aug_supervision_frame = build_augmented_supervision_frame(
                        sampled_augmented=sampled_augmented,
                        repeat_factor=args.aug_extra_repeat_factor,
                        weight_scheme=args.aug_weight_scheme,
                        weight_min=args.aug_weight_min,
                        weight_max=args.aug_weight_max,
                        weight_llm_alpha=args.aug_weight_llm_alpha,
                        top_frac=args.aug_extra_top_frac,
                    )
                aug_supervision_loader = build_weighted_cf_loader(
                    train_frame=aug_supervision_frame,
                    rated_dict=epoch_rated_dict,
                    users=loader.users,
                    items=loader.items,
                    batch_size=args.aug_extra_batch_size,
                )
                if aug_supervision_loader is not None:
                    aug_supervision_rows = int(len(aug_supervision_frame))
                    aug_supervision_batches = int(len(aug_supervision_loader))
                    aug_supervision_weight_mean = float(aug_supervision_frame["sample_weight"].mean())
            if args.augment_mode == "graph_switch":
                graph_rec, graph_soc = build_graph_from_train(epoch_train, loader.trust, config, config["device"])
        logging.info(
            "epoch=%03d setup use_augmented=%s augment_mode=%s aug_main_strategy=%s aug_keep=%.4f sampled_added=%s sampled_users=%s rec_batches=%s rec_edges=%s main_weight_mean=%.4f aug_extra_rows=%s aug_extra_batches=%s aug_extra_weight_mean=%.4f",
            epoch,
            use_augmented,
            args.augment_mode,
            args.aug_main_strategy,
            aug_keep_ratio,
            sampled_added,
            sampled_users,
            len(train_loader_rec),
            int(graph_rec.edge_index.size(1)),
            main_weight_mean,
            aug_supervision_rows,
            aug_supervision_batches,
            aug_supervision_weight_mean,
        )
        if (
            rcsa_refreshed_this_epoch
            and (
                (eval_score_adjustments is not None and args.rcsa_eval_boost_weight > 0.0)
                or (eval_user_blend is not None and args.rcsa_user_blend_weight > 0.0)
            )
        ):
            pre_eval_graph = graph_rec_base if args.augment_mode == "batch_only" else graph_rec
            pre_result = eval_model(
                model,
                loader,
                "valid",
                pre_eval_graph,
                score_adjustments=eval_score_adjustments,
                score_adjustment_weight=args.rcsa_eval_boost_weight,
                user_blend=eval_user_blend,
                user_blend_weight=args.rcsa_user_blend_weight,
            )
            pre_score = compute_selection_score(pre_result, args.best_score_metric)
            pre_eval_epoch = max(start_epoch - 1, epoch - 1)
            logging.info(
                "rcsa_eval_boost_pretrain epoch=%s model_epoch=%s score=%.6f best=%.6f weight=%.4f column=%s rows=%s user_blend_weight=%.4f user_blend_rows=%s",
                epoch,
                pre_eval_epoch,
                pre_score,
                best_score,
                args.rcsa_eval_boost_weight,
                args.rcsa_eval_boost_column,
                0 if eval_score_adjustments is None else len(eval_score_adjustments),
                args.rcsa_user_blend_weight,
                0 if eval_user_blend is None else len(eval_user_blend),
            )
            log_metrics("rcsa_eval_boost_pretrain_valid", pre_result)
            log_score_summary("rcsa_eval_boost_pretrain_valid", pre_result)
            if pre_score > best_score:
                best_score = pre_score
                best_epoch = pre_eval_epoch
                best_valid = pre_result
                best_used_augmented = use_augmented
                best_used_eval_boost = True
                best_score_adjustments = eval_score_adjustments.copy() if eval_score_adjustments is not None else None
                best_user_blend = eval_user_blend.copy() if eval_user_blend is not None else None
                save(model, config)
                patience = config["patience"]
                logging.info(
                    "rcsa_eval_boost_new_best score=%.6f model_epoch=%s save_path=%s",
                    best_score,
                    best_epoch,
                    config["save_path"],
                )

        loss_list = []
        aug_loss_list = []
        start = time.time()
        model.train()
        dataloader_iterator = iter(train_loader_soc)
        try:
            for batch_idx, batch_data in enumerate(train_loader_rec, start=1):
                try:
                    batch_data_soc = next(dataloader_iterator)
                except StopIteration:
                    dataloader_iterator = iter(train_loader_soc)
                    batch_data_soc = next(dataloader_iterator)
                user_sg, pos_sg, neg_sg = [tensor.to(config["device"]) for tensor in batch_data_soc]
                if args.aug_main_strategy == "weighted_merge" and use_augmented:
                    user, pos, neg, main_weight = [tensor.to(config["device"]) for tensor in batch_data]
                else:
                    user, pos, neg = [tensor.to(config["device"]) for tensor in batch_data]
                    main_weight = None
                optimizer.zero_grad()
                cf_loss = model.train_cf(graph_rec, user, pos, neg, sample_weight=main_weight)
                sg_loss = model.train_sg(graph_soc, user_sg, pos_sg, neg_sg)
                inter_gcl_loss = model.train_inter_gcl(graph_soc, graph_rec, user)
                loss = cf_loss + sg_loss + inter_gcl_loss
                loss.backward()
                optimizer.step()
                loss_list.append(float(loss.detach().cpu().numpy()))
                if torch.cuda.is_available() and str(config["device"]).startswith("cuda"):
                    gpu_peak_mb = max(gpu_peak_mb, float(torch.cuda.max_memory_allocated() / (1024 * 1024)))
                if use_augmented and args.batch_log_interval > 0 and batch_idx % args.batch_log_interval == 0:
                    logging.info(
                        "epoch=%03d batch=%03d/%03d partial_loss=%.6f gpu_peak_mb=%.2f",
                        epoch,
                        batch_idx,
                        len(train_loader_rec),
                        float(np.mean(loss_list)),
                        gpu_peak_mb,
                    )
            if aug_supervision_loader is not None:
                for aug_batch_idx, aug_batch_data in enumerate(aug_supervision_loader, start=1):
                    aug_user, aug_pos, aug_neg, aug_weight = [tensor.to(config["device"]) for tensor in aug_batch_data]
                    optimizer.zero_grad()
                    aug_cf_loss = model.train_cf(graph_rec, aug_user, aug_pos, aug_neg, sample_weight=aug_weight)
                    aug_loss = args.aug_extra_loss_weight * aug_cf_loss
                    aug_loss.backward()
                    optimizer.step()
                    aug_loss_list.append(float(aug_loss.detach().cpu().numpy()))
                    if torch.cuda.is_available() and str(config["device"]).startswith("cuda"):
                        gpu_peak_mb = max(gpu_peak_mb, float(torch.cuda.max_memory_allocated() / (1024 * 1024)))
                    if args.batch_log_interval > 0 and aug_batch_idx % args.batch_log_interval == 0:
                        logging.info(
                            "epoch=%03d aug_batch=%03d/%03d partial_aug_loss=%.6f gpu_peak_mb=%.2f",
                            epoch,
                            aug_batch_idx,
                            len(aug_supervision_loader),
                            float(np.mean(aug_loss_list)),
                            gpu_peak_mb,
                        )
        except Exception:
            logging.exception("epoch=%03d failed use_augmented=%s augment_mode=%s aug_keep=%.4f", epoch, use_augmented, args.augment_mode, aug_keep_ratio)
            raise

        loader.rated_dict = original_rated_dict
        eval_graph = graph_rec_base if args.augment_mode == "batch_only" else graph_rec
        curr_used_eval_boost = (
            (eval_score_adjustments is not None and args.rcsa_eval_boost_weight > 0.0)
            or (eval_user_blend is not None and args.rcsa_user_blend_weight > 0.0)
        )
        result = eval_model(
            model,
            loader,
            "valid",
            eval_graph,
            score_adjustments=eval_score_adjustments if curr_used_eval_boost else None,
            score_adjustment_weight=args.rcsa_eval_boost_weight
            if curr_used_eval_boost and eval_score_adjustments is not None
            else 0.0,
            user_blend=eval_user_blend if curr_used_eval_boost else None,
            user_blend_weight=args.rcsa_user_blend_weight if curr_used_eval_boost and eval_user_blend is not None else 0.0,
        )
        curr_score = compute_selection_score(result, args.best_score_metric)
        if curr_score > best_score:
            best_score = curr_score
            best_epoch = epoch
            best_valid = result
            best_used_augmented = use_augmented
            best_used_eval_boost = curr_used_eval_boost
            best_score_adjustments = (
                eval_score_adjustments.copy()
                if curr_used_eval_boost and eval_score_adjustments is not None
                else None
            )
            best_user_blend = eval_user_blend.copy() if curr_used_eval_boost and eval_user_blend is not None else None
            save(model, config)
            patience = config["patience"]
            logging.info(
                "epoch=%03d new_best score=%.6f use_augmented=%s use_eval_boost=%s save_path=%s",
                epoch,
                best_score,
                use_augmented,
                curr_used_eval_boost,
                config["save_path"],
            )
        else:
            patience -= 1

        logging.info(
            "epoch=%03d/%03d loss=%.6f elapsed=%.2fs score=%.6f best=%.6f patience=%d use_augmented=%s gpu_peak_mb=%.2f",
            epoch,
            config["num_epoch"],
            float(np.mean(loss_list)),
            time.time() - start,
            curr_score,
            best_score,
            patience,
            use_augmented,
            gpu_peak_mb,
        )
        if aug_loss_list:
            logging.info(
                "epoch=%03d aug_loss=%.6f aug_steps=%s",
                epoch,
                float(np.mean(aug_loss_list)),
                len(aug_loss_list),
            )
        log_metrics("valid", result)
        if patience <= 0:
            logging.info("early_stop epoch=%03d best_epoch=%03d", epoch, best_epoch)
            break

    loader.rated_dict = original_rated_dict
    if args.augment_mode == "graph_switch" and best_used_augmented and graph_rec_aug_full is not None:
        graph_rec_final = graph_rec_aug_full
    else:
        graph_rec_final = graph_rec_base
    model = load_best(model, config)
    final_score_adjustments = best_score_adjustments if best_used_eval_boost else None
    final_boost_weight = args.rcsa_eval_boost_weight if final_score_adjustments is not None else 0.0
    final_user_blend = best_user_blend if best_used_eval_boost else None
    final_user_blend_weight = args.rcsa_user_blend_weight if final_user_blend is not None else 0.0
    result = eval_model(
        model,
        loader,
        "test",
        graph_rec_final,
        score_adjustments=final_score_adjustments,
        score_adjustment_weight=final_boost_weight,
        user_blend=final_user_blend,
        user_blend_weight=final_user_blend_weight,
    )
    logging.info("best_epoch=%s", best_epoch)
    logging.info(
        "best_used_eval_boost=%s rcsa_eval_boost_weight=%.4f rcsa_eval_boost_rows=%s rcsa_user_blend_weight=%.4f rcsa_user_blend_rows=%s",
        best_used_eval_boost,
        final_boost_weight,
        0 if final_score_adjustments is None else len(final_score_adjustments),
        final_user_blend_weight,
        0 if final_user_blend is None else len(final_user_blend),
    )
    if best_valid is not None:
        log_metrics("final_valid", best_valid)
        log_score_summary("final_valid", best_valid)
    log_metrics("final_test", result)
    log_score_summary("final_test", result)
    logging.info("gpu_peak_mb=%.2f", gpu_peak_mb)


if __name__ == "__main__":
    main()
