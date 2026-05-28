import argparse
import ast
import re
from pathlib import Path

import pandas as pd


KS = [20, 50, 100]
METRICS = ["precision", "recall", "ndcg", "hit_ratio"]


def _parse_metric_payload(line: str, marker: str) -> dict[str, str] | None:
    if marker not in line:
        return None
    payload = line.split(marker, 1)[1].strip()
    try:
        parsed = ast.literal_eval(payload)
    except (SyntaxError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _flatten(prefix: str, payload: dict[str, str]) -> dict[str, float]:
    row = {}
    for metric in METRICS:
        for k in KS:
            key = f"{metric}@{k}"
            if key in payload:
                row[f"{prefix}_{key}"] = float(payload[key])
    return row


def _score(metrics: dict[str, float], prefix: str, mode: str) -> float | None:
    recall = [metrics.get(f"{prefix}_recall@{k}") for k in KS]
    ndcg = [metrics.get(f"{prefix}_ndcg@{k}") for k in KS]
    if any(value is None for value in recall + ndcg):
        return None
    if mode == "front":
        return recall[0] + ndcg[0] + recall[1] + ndcg[1]
    if mode == "front_weighted":
        return 2.0 * (recall[0] + ndcg[0]) + recall[1] + ndcg[1]
    if mode == "balanced":
        return sum(recall) + sum(ndcg)
    return recall[1] + ndcg[1] + recall[2] + ndcg[2]


def _match_int(pattern: str, line: str) -> int | None:
    match = re.search(pattern, line)
    return int(match.group(1)) if match else None


def _match_float(pattern: str, line: str) -> float | None:
    match = re.search(pattern, line)
    return float(match.group(1)) if match else None


def parse_log(path: Path) -> dict[str, object]:
    row: dict[str, object] = {
        "log_path": str(path),
        "log_file": path.name,
    }
    sampled_added = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "best_epoch=" in line:
            value = _match_int(r"best_epoch=(\d+)", line)
            if value is not None:
                row["best_epoch"] = value
        if "augmented_edges_added=" in line:
            value = _match_int(r"augmented_edges_added=(\d+)", line)
            if value is not None:
                row["augmented_edges_added"] = value
        if "augmented_edge_stats" in line:
            for key in ["users", "items"]:
                value = _match_int(fr"{key}=(\d+)", line)
                if value is not None:
                    row[f"augmented_{key}"] = value
        if "time_stats" in line:
            for key in ["boundary_users", "boundary_items", "matched_low_users"]:
                value = _match_int(fr"{key}=(\d+)", line)
                if value is not None:
                    row[key] = value
        if "sampled_added=" in line:
            value = _match_int(r"sampled_added=(\d+)", line)
            if value is not None:
                sampled_added.append(value)
        if "rcsa_filter_stats" in line:
            for key in ["raw_rows", "ranked_rows", "threshold_rows", "fallback_rows", "kept_rows", "users", "items", "max_edges_per_user"]:
                value = _match_int(fr"{key}=(\d+)", line)
                if value is not None:
                    row[f"rcsa_{key}"] = value
            for key in ["min_confidence", "top_frac", "min_retain_frac"]:
                value = _match_float(fr"{key}=([0-9.]+)", line)
                if value is not None:
                    row[f"rcsa_{key}"] = value
        if "rcsa_refresh_start" in line:
            value = _match_int(r"epoch=(\d+)", line)
            if value is not None:
                row["rcsa_refresh_epoch_actual"] = value
            value = _match_float(r"best_score=([0-9.]+)", line)
            if value is not None:
                row["rcsa_refresh_best_score"] = value
        if "rcsa_refresh_wait" in line:
            row["rcsa_refresh_waits"] = int(row.get("rcsa_refresh_waits", 0)) + 1
        if "rcsa_eval_boost_pretrain" in line:
            value = _match_float(r"score=([0-9.]+)", line)
            if value is not None:
                row["rcsa_eval_boost_pretrain_score"] = value
            value = _match_float(r"weight=([0-9.]+)", line)
            if value is not None:
                row["rcsa_eval_boost_weight"] = value
            value = _match_int(r"rows=(\d+)", line)
            if value is not None:
                row["rcsa_eval_boost_rows"] = value
        if "best_used_eval_boost=" in line:
            row["best_used_eval_boost"] = "best_used_eval_boost=True" in line
            value = _match_float(r"rcsa_eval_boost_weight=([0-9.]+)", line)
            if value is not None:
                row["final_rcsa_eval_boost_weight"] = value
            value = _match_int(r"rcsa_eval_boost_rows=(\d+)", line)
            if value is not None:
                row["final_rcsa_eval_boost_rows"] = value
        if "rcsa_score_stats" in line:
            for key in ["rcsa_mean", "rcsa_q10", "rcsa_q50", "rcsa_q90", "weight_mean", "weight_q10", "weight_q50", "weight_q90"]:
                value = _match_float(fr"{key}=([0-9.]+)", line)
                if value is not None:
                    row[key] = value
        if "rcsa_component_stats" in line:
            for key in ["teacher_mean", "llm_mean", "struct_mean", "social_mean", "pop_mean"]:
                value = _match_float(fr"{key}=([0-9.]+)", line)
                if value is not None:
                    row[f"rcsa_{key}"] = value
        if "rcsa_teacher_margin_stats" in line:
            for key in ["margin_mean", "margin_q10", "margin_q50", "margin_q90"]:
                value = _match_float(fr"{key}=(-?[0-9.]+)", line)
                if value is not None:
                    row[f"rcsa_teacher_{key}"] = value
        if "gpu_peak_mb=" in line:
            value = _match_float(r"gpu_peak_mb=([0-9.]+)", line)
            if value is not None:
                row["gpu_peak_mb"] = value
        valid = _parse_metric_payload(line, "final_valid=")
        if valid is not None:
            row.update(_flatten("valid", valid))
        test = _parse_metric_payload(line, "final_test=")
        if test is not None:
            row.update(_flatten("test", test))

    if sampled_added:
        row["sampled_added_mean"] = sum(sampled_added) / len(sampled_added)
        row["sampled_added_max"] = max(sampled_added)
        row["sampled_added_last"] = sampled_added[-1]
    for prefix in ["valid", "test"]:
        for mode in ["tail", "front", "front_weighted", "balanced"]:
            value = _score(row, prefix, mode)
            if value is not None:
                row[f"{prefix}_{mode}_score"] = value
    return row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize run_fpsrec_hdsr_backbone.py log files.")
    parser.add_argument("--log-dir", type=Path, default=Path("../results/logs"))
    parser.add_argument("--pattern", type=str, default="fpsrec_hdsr_backbone_*.log")
    parser.add_argument("--output", type=Path, default=Path("../results/fpsrec_hdsr_backbone_log_summary.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = sorted(args.log_dir.glob(args.pattern), key=lambda path: path.stat().st_mtime)
    rows = [parse_log(path) for path in paths]
    if not rows:
        print("No matching logs found.")
        return
    frame = pd.DataFrame(rows)
    sort_columns = [column for column in ["valid_balanced_score", "test_balanced_score"] if column in frame.columns]
    if sort_columns:
        frame = frame.sort_values(sort_columns, ascending=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    print(f"[summary] wrote {args.output}")


if __name__ == "__main__":
    main()
