import argparse
import logging
from datetime import datetime
from pathlib import Path

from fpsrec.trainer import run_grid_search, run_single_experiment
from fpsrec.utils import ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate FPSRec.")
    parser.add_argument("--dataset", choices=["Ciao", "Epinions", "Yelp"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--config", type=Path, default=Path("config/fpsrec_default.yaml"))
    parser.add_argument("--llm-backend", type=str, default="offline_pattern")
    parser.add_argument("--data-root", type=Path, default=Path("../data/processed"))
    parser.add_argument("--results-root", type=Path, default=Path("../results"))
    parser.add_argument("--search", action="store_true")
    parser.add_argument("--search-limit", type=int, default=None)
    parser.add_argument("--embedding-dim", type=int, default=None)
    parser.add_argument("--neighbor-sampling-percent", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--lambda-ui-bpr", type=float, default=None)
    parser.add_argument("--lambda-sim", type=float, default=None)
    parser.add_argument("--lambda-cva", type=float, default=None)
    parser.add_argument("--aug-view-weight", type=float, default=None)
    parser.add_argument("--train-aug-view-weight", type=float, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--log-dir", type=Path, default=Path("../results/logs"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    log_dir = ensure_dir(args.log_dir)
    log_path = log_dir / f"fpsrec_{args.dataset}_seed{args.seed}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(),
        ],
        force=True,
    )
    logging.info("log_file=%s", log_path)
    overrides = {
        "embedding_dim": args.embedding_dim,
        "neighbor_sampling_percent": args.neighbor_sampling_percent,
        "batch_size": args.batch_size,
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "learning_rate": args.learning_rate,
        "lambda_ui_bpr": args.lambda_ui_bpr,
        "lambda_sim": args.lambda_sim,
        "lambda_cva": args.lambda_cva,
        "aug_view_weight": args.aug_view_weight,
        "train_aug_view_weight": args.train_aug_view_weight,
        "device": args.device,
    }

    if args.search:
        logging.info("starting grid search dataset=%s seed=%s", args.dataset, args.seed)
        result = run_grid_search(
            dataset=args.dataset,
            seed=args.seed,
            config_path=args.config,
            result_root=args.results_root,
            data_root=args.data_root,
            experiment="fpsrec",
            llm_backend=args.llm_backend,
            limit=args.search_limit,
        )
        best = result["best"]
        if best is not None:
            logging.info("best valid metrics: %s", best["valid_table"])
        return

    logging.info("starting experiment dataset=%s seed=%s max_epochs=%s", args.dataset, args.seed, args.max_epochs)
    payload = run_single_experiment(
        dataset=args.dataset,
        seed=args.seed,
        config_path=args.config,
        result_root=args.results_root,
        data_root=args.data_root,
        experiment="fpsrec",
        llm_backend=args.llm_backend,
        overrides=overrides,
    )
    logging.info("valid=%s", payload["valid_table"])
    logging.info("test=%s", payload["test_table"])
    if payload.get("gpu_peak_mb") is not None:
        logging.info("gpu_peak_mb=%.2f", payload["gpu_peak_mb"])


if __name__ == "__main__":
    main()
