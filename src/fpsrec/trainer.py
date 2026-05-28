from __future__ import annotations

import itertools
import logging
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import optim

from .data import FPSRecDataBundle
from .eval import KS, evaluate_ranking, format_metric_table, selection_score
from .model import FPSRecModel
from .utils import ensure_dir, infer_device, merge_config, save_json, set_seed, to_builtin


LOGGER = logging.getLogger(__name__)


def _apply_overrides(config: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    merged = dict(config)
    for key, value in overrides.items():
        if value is not None:
            merged[key] = value
    return merged


def _build_variant_flags(experiment: str, config: dict[str, Any] | None = None) -> dict[str, bool]:
    if experiment == "fpsrec":
        flags = {"use_time": True, "use_llm": True, "use_sgia": True, "use_cva": True, "use_inter_gcl": False}
    elif experiment == "hdsr_plain":
        flags = {"use_time": False, "use_llm": False, "use_sgia": False, "use_cva": False, "use_inter_gcl": True}
    elif experiment == "hdsr_time":
        flags = {"use_time": True, "use_llm": False, "use_sgia": False, "use_cva": False, "use_inter_gcl": True}
    else:
        raise ValueError(f"Unsupported experiment: {experiment}")
    if config is not None:
        for key in list(flags.keys()):
            if key in config:
                flags[key] = bool(config[key])
    return flags


def _sample_kd_indices(bundle: FPSRecDataBundle, rng: np.random.Generator, max_samples: int) -> np.ndarray:
    total = len(bundle.train_users)
    take = min(total, max_samples)
    if take <= 0:
        return np.zeros(0, dtype=np.int64)
    return np.sort(rng.choice(np.arange(total), size=take, replace=False))


def _sample_inter_gcl_users(bundle: FPSRecDataBundle, rng: np.random.Generator, max_samples: int) -> np.ndarray:
    total = len(bundle.interaction_users)
    take = min(total, max_samples)
    if take <= 0:
        return np.zeros(0, dtype=np.int64)
    return np.sort(rng.choice(np.array(bundle.interaction_users, dtype=np.int64), size=take, replace=False))


def _make_tensor(array: np.ndarray, device: str) -> torch.Tensor:
    return torch.tensor(array, dtype=torch.long, device=device)


def _sample_rows(rng: np.random.Generator, total: int, take: int) -> np.ndarray:
    if total <= 0 or take <= 0:
        return np.zeros(0, dtype=np.int64)
    if take >= total:
        return np.arange(total, dtype=np.int64)
    return np.sort(rng.choice(np.arange(total), size=take, replace=False))


def _warmup_value(epoch: int, target: float, warmup_epochs: int, start: float = 0.0) -> float:
    if warmup_epochs <= 0:
        return float(target)
    progress = min(max(epoch, 0) / float(warmup_epochs), 1.0)
    return float(start + (target - start) * progress)


def _build_epoch_config(config: dict[str, Any], experiment: str, epoch: int) -> dict[str, Any]:
    epoch_config = dict(config)
    if experiment != "fpsrec":
        return epoch_config

    epoch_config["lambda_sim"] = _warmup_value(
        epoch=epoch,
        target=float(config.get("lambda_sim", 0.0)),
        warmup_epochs=int(config.get("sim_warmup_epochs", 0)),
        start=float(config.get("lambda_sim_start", 0.0)),
    )
    epoch_config["lambda_cva"] = _warmup_value(
        epoch=epoch,
        target=float(config.get("lambda_cva", 0.0)),
        warmup_epochs=int(config.get("cva_warmup_epochs", 0)),
        start=float(config.get("lambda_cva_start", 0.0)),
    )
    epoch_config["train_aug_view_weight"] = _warmup_value(
        epoch=epoch,
        target=float(config.get("train_aug_view_weight", config.get("aug_view_weight", 0.0))),
        warmup_epochs=int(config.get("aug_warmup_epochs", 0)),
        start=float(config.get("train_aug_view_weight_start", 0.0)),
    )
    epoch_config["train_rank_social_weight"] = _warmup_value(
        epoch=epoch,
        target=float(config.get("train_rank_social_weight", config.get("rank_social_weight", 0.0))),
        warmup_epochs=int(config.get("social_rank_warmup_epochs", 0)),
        start=float(config.get("train_rank_social_weight_start", 0.0)),
    )
    return epoch_config


def run_single_experiment(
    dataset: str,
    seed: int,
    config_path: str | Path,
    result_root: Path,
    data_root: Path,
    experiment: str,
    llm_backend: str = "offline_pattern",
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    config = merge_config(config_path, dataset)
    config = _apply_overrides(config, overrides or {})
    config["device"] = infer_device(config.get("device"))
    config["seed"] = seed

    flags = _build_variant_flags(experiment, config)
    set_seed(seed, reproducible=bool(config.get("reproducible", True)))
    bundle = FPSRecDataBundle(data_root=Path(data_root), dataset=dataset, seed=seed)
    LOGGER.info(
        "data_source=%s format=%s users=%s items=%s train=%s valid=%s test=%s social=%s",
        bundle.source_dir,
        bundle.source_format,
        bundle.num_users,
        bundle.num_items,
        len(bundle.train),
        len(bundle.valid),
        len(bundle.test),
        len(bundle.social),
    )
    if flags["use_time"]:
        time_artifacts = bundle._get_time_artifacts(config)
        LOGGER.info(
            "time_stats user_split=%s item_split=%s boundary_users=%s boundary_items=%s low_users=%s high_users=%s low_items=%s high_items=%s",
            time_artifacts["user_split_strategy"],
            time_artifacts["item_split_strategy"],
            len(time_artifacts["boundary_users"]),
            len(time_artifacts["boundary_items"]),
            time_artifacts["low_user_count"],
            time_artifacts["high_user_count"],
            time_artifacts["low_item_count"],
            time_artifacts["high_item_count"],
        )
    features = bundle.build_features(
        config=config,
        llm_backend=llm_backend,
        use_time=flags["use_time"],
        use_llm=flags["use_llm"],
        use_sgia=flags["use_sgia"],
    )
    inputs = bundle.to_device_tensors(features, device=config["device"])

    history_for_neg = bundle.get_history_for_negatives(
        use_llm=flags["use_llm"],
        llm_backend=llm_backend,
        config=config,
        use_time=flags["use_time"],
    )

    model = FPSRecModel(num_users=bundle.num_users, num_items=bundle.num_items, config=config).to(config["device"])
    optimizer = optim.Adam(model.parameters(), lr=float(config["learning_rate"]), weight_decay=float(config["weight_decay"]))
    gpu_peak_mb = None
    if torch.cuda.is_available() and str(config["device"]).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    best_state = None
    best_metrics = None
    best_epoch = 0
    best_score = float("-inf")
    patience = int(config["patience"])
    history: list[dict[str, Any]] = []
    LOGGER.info(
        "experiment=%s dataset=%s seed=%s device=%s max_epochs=%s batch_size=%s emb_dim=%s",
        experiment,
        dataset,
        seed,
        config["device"],
        config["max_epochs"],
        config["batch_size"],
        config["embedding_dim"],
    )

    for epoch in range(1, int(config["max_epochs"]) + 1):
        epoch_start = time.time()
        rng = np.random.default_rng(seed + epoch)
        model.train()
        epoch_config = _build_epoch_config(config, experiment, epoch)
        batch_size = int(config["batch_size"])
        rec_order = rng.permutation(len(bundle.train_users))
        soc_order = rng.permutation(len(bundle.social_src))
        social_cursor = 0
        num_batches = len(rec_order) // batch_size
        if num_batches <= 0:
            num_batches = 1

        epoch_loss_sums: dict[str, float] = {}
        steps = 0
        for batch_idx in range(num_batches):
            rec_idx = rec_order[batch_idx * batch_size : (batch_idx + 1) * batch_size]
            if rec_idx.size == 0:
                continue
            if social_cursor + rec_idx.size > len(soc_order):
                soc_order = rng.permutation(len(bundle.social_src))
                social_cursor = 0
            soc_idx = soc_order[social_cursor : social_cursor + rec_idx.size]
            social_cursor += rec_idx.size
            if soc_idx.size == 0:
                continue

            batch_users = bundle.train_users[rec_idx]
            batch_items = bundle.train_items[rec_idx]
            batch_ui_negatives = bundle.sample_ui_negatives_for_users(rng, history_for_neg, batch_users)
            batch_social_src = bundle.social_src[soc_idx]
            batch_social_dst = bundle.social_dst[soc_idx]
            batch_social_negatives = bundle.sample_social_negatives_for_trustors(rng, batch_social_src)

            batch_inputs = dict(inputs)
            batch_inputs["users"] = torch.tensor(batch_users, dtype=torch.long, device=config["device"])
            batch_inputs["items"] = torch.tensor(batch_items, dtype=torch.long, device=config["device"])
            batch_inputs["social_src"] = torch.tensor(batch_social_src, dtype=torch.long, device=config["device"])
            batch_inputs["social_dst"] = torch.tensor(batch_social_dst, dtype=torch.long, device=config["device"])

            if flags["use_sgia"] and len(features.sim_u):
                sim_take = min(len(features.sim_u), int(config.get("sim_batch_size", batch_size * 4)))
                sim_rows = _sample_rows(rng, len(features.sim_u), sim_take)
                batch_inputs["sim_u"] = torch.tensor(features.sim_u[sim_rows], dtype=torch.long, device=config["device"])
                batch_inputs["sim_v"] = torch.tensor(features.sim_v[sim_rows], dtype=torch.long, device=config["device"])
                batch_inputs["sim_w"] = torch.tensor(features.sim_w[sim_rows], dtype=torch.float32, device=config["device"])
                sim_negatives = rng.integers(bundle.num_users, size=sim_rows.size, dtype=np.int64)
            else:
                batch_inputs["sim_u"] = torch.zeros(0, dtype=torch.long, device=config["device"])
                batch_inputs["sim_v"] = torch.zeros(0, dtype=torch.long, device=config["device"])
                batch_inputs["sim_w"] = torch.zeros(0, dtype=torch.float32, device=config["device"])
                sim_negatives = np.zeros(0, dtype=np.int64)

            if flags["use_cva"]:
                align_take = min(len(features.align_inter_u), int(config.get("alignment_batch_size", batch_size * 2)))
                inter_rows = _sample_rows(rng, len(features.align_inter_u), align_take)
                social_rows = _sample_rows(rng, len(features.align_social_u), align_take)
                batch_inputs["align_inter_u"] = torch.tensor(features.align_inter_u[inter_rows], dtype=torch.long, device=config["device"])
                batch_inputs["align_inter_v"] = torch.tensor(features.align_inter_v[inter_rows], dtype=torch.long, device=config["device"])
                batch_inputs["align_social_u"] = torch.tensor(features.align_social_u[social_rows], dtype=torch.long, device=config["device"])
                batch_inputs["align_social_v"] = torch.tensor(features.align_social_v[social_rows], dtype=torch.long, device=config["device"])
                kd_take = min(rec_idx.size, int(config.get("kd_batch_size", batch_size)))
                kd_rows = _sample_rows(rng, rec_idx.size, kd_take)
                kd_users = batch_users[kd_rows]
                kd_pos_items = batch_items[kd_rows]
                kd_neg_items = batch_ui_negatives[kd_rows]
            else:
                kd_users = np.zeros(0, dtype=np.int64)
                kd_pos_items = np.zeros(0, dtype=np.int64)
                kd_neg_items = np.zeros(0, dtype=np.int64)

            inter_gcl_users = np.unique(batch_users)
            if inter_gcl_users.size > int(config["inter_gcl_batch_size"]):
                user_rows = _sample_rows(rng, inter_gcl_users.size, int(config["inter_gcl_batch_size"]))
                inter_gcl_users = inter_gcl_users[user_rows]

            optimizer.zero_grad()
            total_loss, loss_dict, _ = model.compute_losses(
                inputs=batch_inputs,
                config=epoch_config,
                ui_negatives=torch.tensor(batch_ui_negatives, dtype=torch.long, device=config["device"]),
                social_negatives=torch.tensor(batch_social_negatives, dtype=torch.long, device=config["device"]),
                sim_negatives=torch.tensor(sim_negatives, dtype=torch.long, device=config["device"]),
                kd_user_ids=torch.tensor(kd_users, dtype=torch.long, device=config["device"]),
                kd_pos_items=torch.tensor(kd_pos_items, dtype=torch.long, device=config["device"]),
                kd_neg_items=torch.tensor(kd_neg_items, dtype=torch.long, device=config["device"]),
                inter_gcl_user_ids=torch.tensor(inter_gcl_users, dtype=torch.long, device=config["device"]),
                use_sgia=flags["use_sgia"],
                use_cva=flags["use_cva"],
                use_inter_gcl=flags["use_inter_gcl"],
            )
            total_loss.backward()
            optimizer.step()
            steps += 1
            for name, value in loss_dict.items():
                epoch_loss_sums[name] = epoch_loss_sums.get(name, 0.0) + float(value)

            if torch.cuda.is_available() and str(config["device"]).startswith("cuda"):
                gpu_peak_mb = max(gpu_peak_mb or 0.0, float(torch.cuda.max_memory_allocated() / (1024 * 1024)))

        loss_dict = {name: value / max(steps, 1) for name, value in epoch_loss_sums.items()}
        loss_summary = ", ".join(f"{name}={float(value):.6f}" for name, value in loss_dict.items())
        LOGGER.info(
            "epoch=%03d/%03d train_loss=%.6f steps=%d aug_w=%.4f sim_w=%.4f cva_w=%.4f %s elapsed=%.2fs gpu_peak_mb=%.2f",
            epoch,
            int(config["max_epochs"]),
            float(loss_dict.get("loss", 0.0)),
            steps,
            float(epoch_config.get("train_aug_view_weight", config.get("aug_view_weight", 0.0))),
            float(epoch_config.get("lambda_sim", 0.0)),
            float(epoch_config.get("lambda_cva", 0.0)),
            loss_summary,
            time.time() - epoch_start,
            float(gpu_peak_mb or 0.0),
        )

        if epoch % int(config["eval_every"]) == 0:
            model.eval()
            with torch.no_grad():
                views = model.compute_views(inputs)
                user_repr, item_repr = model.compose_ranking_representations(views, config)
                valid_metrics = evaluate_ranking(
                    user_repr=user_repr,
                    item_repr=item_repr,
                    ground_truth=bundle.valid_dict,
                    train_history=bundle.train_history,
                    batch_size=int(config["eval_batch_users"]),
                    device=config["device"],
                )
            current_score = selection_score(valid_metrics)
            LOGGER.info(
                "epoch=%03d valid=%s score=%.6f best_score=%.6f patience=%d",
                epoch,
                format_metric_table(valid_metrics),
                current_score,
                best_score,
                patience,
            )
            if current_score > best_score:
                best_score = current_score
                best_epoch = epoch
                patience = int(config["patience"])
                best_state = deepcopy(model.state_dict())
                best_metrics = valid_metrics
                LOGGER.info("epoch=%03d new_best_epoch=%03d", epoch, best_epoch)
            else:
                patience -= 1

            history.append({"epoch": epoch, "losses": loss_dict, "valid": valid_metrics, "selection_score": current_score})
            if patience <= 0:
                LOGGER.info("early_stop epoch=%03d best_epoch=%03d best_score=%.6f", epoch, best_epoch, best_score)
                break

    if best_state is None:
        best_state = deepcopy(model.state_dict())
        best_epoch = history[-1]["epoch"] if history else 0
        best_metrics = history[-1]["valid"] if history else {name: [0.0] * len(KS) for name in ["recall", "ndcg", "precision", "hit_ratio"]}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        views = model.compute_views(inputs)
        user_repr, item_repr = model.compose_ranking_representations(views, config)
        test_metrics = evaluate_ranking(
            user_repr=user_repr,
            item_repr=item_repr,
            ground_truth=bundle.test_dict,
            train_history=bundle.train_history,
            batch_size=int(config["eval_batch_users"]),
            device=config["device"],
        )
    LOGGER.info("final_valid=%s", format_metric_table(best_metrics))
    LOGGER.info("final_test=%s", format_metric_table(test_metrics))
    if gpu_peak_mb is not None:
        LOGGER.info("gpu_peak_mb=%.2f", gpu_peak_mb)

    save_dir = ensure_dir(Path(result_root) / experiment / dataset / f"seed_{seed}")
    torch.save(best_state, save_dir / "best_model.pt")
    result_payload = {
        "experiment": experiment,
        "dataset": dataset,
        "seed": seed,
        "llm_backend": llm_backend,
        "config": config,
        "variant_flags": flags,
        "best_epoch": best_epoch,
        "best_valid": best_metrics,
        "test_metrics": test_metrics,
        "history": history,
        "valid_table": format_metric_table(best_metrics),
        "test_table": format_metric_table(test_metrics),
        "gpu_peak_mb": gpu_peak_mb,
    }
    save_json(to_builtin(result_payload), save_dir / "metrics.json")
    return result_payload


def run_grid_search(
    dataset: str,
    seed: int,
    config_path: str | Path,
    result_root: Path,
    data_root: Path,
    experiment: str,
    llm_backend: str = "offline_pattern",
    limit: int | None = None,
) -> dict[str, Any]:
    base_config = merge_config(config_path, dataset)
    search_space = base_config["search"]
    keys = ["embedding_dim", "neighbor_sampling_percent", "batch_size"]
    values = [search_space[key] for key in keys]
    combinations = list(itertools.product(*values))
    if limit is not None:
        combinations = combinations[:limit]

    rows = []
    best_payload = None
    best_score = float("-inf")
    search_dir = ensure_dir(Path(result_root) / experiment / dataset / "search")

    for embedding_dim, neighbor_sampling_percent, batch_size in combinations:
        overrides = {
            "embedding_dim": embedding_dim,
            "neighbor_sampling_percent": neighbor_sampling_percent,
            "batch_size": batch_size,
        }
        payload = run_single_experiment(
            dataset=dataset,
            seed=seed,
            config_path=config_path,
            result_root=result_root,
            data_root=data_root,
            experiment=experiment,
            llm_backend=llm_backend,
            overrides=overrides,
        )
        row = {
            "embedding_dim": embedding_dim,
            "neighbor_sampling_percent": neighbor_sampling_percent,
            "batch_size": batch_size,
            "selection_score": selection_score(payload["best_valid"]),
        }
        for name, values in payload["best_valid"].items():
            for k, value in zip(KS, values):
                row[f"valid_{name}@{k}"] = value
        rows.append(row)
        if row["selection_score"] > best_score:
            best_score = row["selection_score"]
            best_payload = payload

    frame = pd.DataFrame(rows).sort_values("selection_score", ascending=False)
    frame.to_csv(search_dir / f"seed_{seed}_search.csv", index=False)
    if best_payload is not None:
        best_config = {
            key: best_payload["config"][key]
            for key in ["embedding_dim", "neighbor_sampling_percent", "batch_size", "learning_rate", "weight_decay"]
            if key in best_payload["config"]
        }
        save_json(best_config, search_dir / f"seed_{seed}_best_config.json")
    return {"rows": rows, "best": best_payload}
