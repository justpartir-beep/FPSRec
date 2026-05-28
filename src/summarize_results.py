import argparse
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd


METRICS = ["recall", "ndcg", "precision", "hit_ratio"]
KS = [20, 50, 100]


def _flatten_metrics(prefix: str, payload: dict[str, list[float]]) -> dict[str, float]:
    row = {}
    for metric_name in METRICS:
        for k, value in zip(KS, payload.get(metric_name, [])):
            row[f"{prefix}_{metric_name}@{k}"] = value
    return row


def load_metric_files(results_root: Path) -> list[dict]:
    rows = []
    for metrics_path in results_root.glob("**/metrics.json"):
        with metrics_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        row = {
            "experiment": payload["experiment"],
            "dataset": payload["dataset"],
            "seed": payload["seed"],
            "path": str(metrics_path),
        }
        row.update(_flatten_metrics("valid", payload["best_valid"]))
        row.update(_flatten_metrics("test", payload["test_metrics"]))
        rows.append(row)
    return rows


def build_summary(frame: pd.DataFrame) -> pd.DataFrame:
    grouped_rows = []
    for (experiment, dataset), group in frame.groupby(["experiment", "dataset"]):
        row = {"experiment": experiment, "dataset": dataset, "runs": len(group)}
        for prefix in ["test"]:
            for metric_name in METRICS:
                for k in KS:
                    column = f"{prefix}_{metric_name}@{k}"
                    values = group[column].astype(float)
                    row[f"{column}_mean"] = values.mean()
                    row[f"{column}_std"] = values.std(ddof=0)
        grouped_rows.append(row)
    return pd.DataFrame(grouped_rows).sort_values(["experiment", "dataset"])


def summary_to_markdown(frame: pd.DataFrame) -> str:
    lines = ["# Result Summary", ""]
    if frame.empty:
        lines.append("No metric files found.")
        return "\n".join(lines)
    for row in frame.to_dict(orient="records"):
        lines.append(f"## {row['experiment']} / {row['dataset']}")
        lines.append("")
        for metric_name in ["recall", "ndcg", "precision", "hit_ratio"]:
            metric_cells = []
            for k in KS:
                mean_key = f"test_{metric_name}@{k}_mean"
                std_key = f"test_{metric_name}@{k}_std"
                metric_cells.append(f"{metric_name.upper()}@{k}={row[mean_key]:.4f}±{row[std_key]:.4f}")
            lines.append("- " + " | ".join(metric_cells))
        lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize FPSRec result files.")
    parser.add_argument("--results-root", type=Path, default=Path("../results"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_metric_files(args.results_root)
    if not rows:
        print("No result files found.")
        return
    detail = pd.DataFrame(rows).sort_values(["experiment", "dataset", "seed"])
    summary = build_summary(detail)
    detail.to_csv(args.results_root / "all_runs.csv", index=False)
    summary.to_csv(args.results_root / "summary_metrics.csv", index=False)
    markdown = summary_to_markdown(summary)
    with (args.results_root / "summary_metrics.md").open("w", encoding="utf-8") as handle:
        handle.write(markdown)
    print(f"[summary] wrote {args.results_root / 'summary_metrics.csv'}")
    print(f"[summary] wrote {args.results_root / 'summary_metrics.md'}")


if __name__ == "__main__":
    main()
