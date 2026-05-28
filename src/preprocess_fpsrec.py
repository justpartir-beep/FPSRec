import argparse
from pathlib import Path

from fpsrec.preprocessing import collect_metadata_table, preprocess_dataset
from fpsrec.utils import ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rebuild paper-format FPSRec datasets.")
    parser.add_argument("--dataset", choices=["Ciao", "Epinions", "Yelp", "all"], required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[2024, 2025, 2026, 2027, 2028])
    parser.add_argument("--output-root", type=Path, default=Path("../data/processed"))
    parser.add_argument("--cache-root", type=Path, default=Path("../data/cache"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    datasets = ["Ciao", "Epinions", "Yelp"] if args.dataset == "all" else [args.dataset]
    output_root = ensure_dir(args.output_root)
    cache_root = ensure_dir(args.cache_root)

    metadata_rows = []
    for dataset in datasets:
        for seed in args.seeds:
            print(f"[preprocess] dataset={dataset} seed={seed}")
            metadata = preprocess_dataset(dataset=dataset, seed=seed, output_root=output_root, cache_root=cache_root)
            metadata_rows.append(metadata)
            stats = metadata["filtered_counts"]
            print(
                f"  users={stats['users']} items={stats['items']} "
                f"interactions={stats['interactions']} social_links={stats['social_links']}"
            )

    summary = collect_metadata_table(metadata_rows)
    summary_path = output_root / "preprocess_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"[preprocess] summary saved to {summary_path}")


if __name__ == "__main__":
    main()
