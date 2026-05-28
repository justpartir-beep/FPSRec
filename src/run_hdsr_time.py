import argparse
from pathlib import Path

from fpsrec.trainer import run_single_experiment
from fpsrec.utils import save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run local HDSR-style baseline with and without TIME.")
    parser.add_argument("--dataset", choices=["Epinions", "Yelp"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--config", type=Path, default=Path("config/fpsrec_default.yaml"))
    parser.add_argument("--data-root", type=Path, default=Path("../data/processed"))
    parser.add_argument("--results-root", type=Path, default=Path("../results"))
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overrides = {"device": args.device, "max_epochs": args.max_epochs}

    plain = run_single_experiment(
        dataset=args.dataset,
        seed=args.seed,
        config_path=args.config,
        result_root=args.results_root,
        data_root=args.data_root,
        experiment="hdsr_plain",
        overrides=overrides,
    )
    timed = run_single_experiment(
        dataset=args.dataset,
        seed=args.seed,
        config_path=args.config,
        result_root=args.results_root,
        data_root=args.data_root,
        experiment="hdsr_time",
        overrides=overrides,
    )

    comparison = {
        "dataset": args.dataset,
        "seed": args.seed,
        "plain": plain["test_metrics"],
        "time": timed["test_metrics"],
    }
    save_json(comparison, Path(args.results_root) / "hdsr_time" / args.dataset / f"seed_{args.seed}_comparison.json")
    print("[hdsr_plain]", plain["test_table"])
    print("[hdsr_time]", timed["test_table"])


if __name__ == "__main__":
    main()
