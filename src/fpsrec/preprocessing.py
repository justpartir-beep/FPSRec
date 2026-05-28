from __future__ import annotations

import csv
import math
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd
from tqdm import tqdm

from .utils import PAPER_DATASET_COUNTS, ensure_dir, save_json, source_signature


RAW_ROOT = Path("../../../dataset/review")
HDSR_DATA_ROOT = Path("../data")


def _progress(iterable, desc: str):
    return tqdm(iterable, desc=desc, leave=False, disable=not sys.stderr.isatty())


@dataclass
class DatasetPayload:
    interactions: pd.DataFrame
    social: pd.DataFrame
    raw_paths: list[Path]


@dataclass(frozen=True)
class DatasetPolicy:
    apply_user_k_core: bool
    social_mode: str
    notes: str
    min_positive_rating: float | None


DATASET_POLICIES = {
    "Ciao": DatasetPolicy(
        apply_user_k_core=False,
        social_mode="interaction_subgraph",
        notes="Use the interaction-user subgraph without adding social-only users to stay close to Table 1.",
        min_positive_rating=3.0,
    ),
    "Epinions": DatasetPolicy(
        apply_user_k_core=True,
        social_mode="interaction_subgraph",
        notes="Apply user 5-core and keep the social subgraph induced by retained interaction users.",
        min_positive_rating=3.0,
    ),
    "Yelp": DatasetPolicy(
        apply_user_k_core=False,
        social_mode="full_social",
        notes="Preserve the interaction set and the full available social graph to match the paper-scale Yelp statistics.",
        min_positive_rating=None,
    ),
}


def _parse_ciao_rating(raw_value: str) -> float:
    rating = float(raw_value.strip())
    if rating > 5.0:
        rating = rating / 10.0
    return max(1.0, min(5.0, rating))


def _is_float_token(raw_value: str) -> bool:
    try:
        float(raw_value.strip())
    except ValueError:
        return False
    return True


def _parse_ciao_interactions() -> pd.DataFrame:
    rating_path = RAW_ROOT / "Ciao" / "dataset" / "rating.txt"
    records: list[tuple[str, str, float, str, str]] = []
    with rating_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in _progress(handle, desc="Parse Ciao ratings"):
            parts = line.rstrip("\n").split("::::")
            if len(parts) < 4:
                continue
            user_raw = parts[0].strip()
            product = ""
            category = ""
            rating_token = ""
            time_token = ""
            if len(parts) > 5 and _is_float_token(parts[3]):
                product = parts[1].strip()
                category = parts[2].strip()
                rating_token = parts[3]
                time_token = parts[5].strip()
            elif len(parts) > 6 and _is_float_token(parts[4]):
                product = parts[2].strip()
                category = parts[3].strip()
                rating_token = parts[4]
                time_token = parts[6].strip()
            else:
                continue
            if not user_raw or not product:
                continue
            rating = _parse_ciao_rating(rating_token)
            item_raw = product
            records.append((user_raw, item_raw, rating, time_token, category))
    frame = pd.DataFrame(records, columns=["user_raw", "item_raw", "rating", "timestamp_raw", "category"])
    frame["timestamp"] = pd.to_datetime(frame["timestamp_raw"], format="%d.%m.%Y", errors="coerce")
    return frame


def _parse_ciao_social() -> pd.DataFrame:
    trust_path = RAW_ROOT / "Ciao" / "dataset" / "trustnetwork.txt"
    records: list[tuple[str, str]] = []
    with trust_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in _progress(handle, desc="Parse Ciao trust"):
            parts = line.rstrip("\n").split("::::")
            if len(parts) < 2:
                continue
            trustor = parts[0].strip()
            trustee = parts[1].strip()
            if trustor and trustee and trustor != trustee:
                records.append((trustor, trustee))
    return pd.DataFrame(records, columns=["trustor_raw", "trustee_raw"]).drop_duplicates()


def _parse_epinions_date(raw_value: str) -> pd.Timestamp:
    return pd.to_datetime(raw_value, format="%b %d '%y", errors="coerce")


def _extract_epinions_reviews(target_root: Path) -> Path:
    reviews_dir = target_root / "reviews"
    if reviews_dir.exists():
        return reviews_dir
    ensure_dir(target_root)
    archive = RAW_ROOT / "Epinions" / "dataset" / "reviews.rar"
    subprocess.run(
        ["bsdtar", "-xf", str(archive), "-C", str(target_root), "reviews"],
        check=True,
    )
    return reviews_dir


def _parse_epinions_reviews(cache_root: Path) -> pd.DataFrame:
    reviews_dir = _extract_epinions_reviews(cache_root)
    # Epinions' userreview.txt in this workspace is a user->review-count summary,
    # not the user-item interaction table. The actual interactions live in reviews.rar.
    records = []
    review_files = sorted(reviews_dir.glob("*_reviews.csv"))
    for file_path in _progress(review_files, desc="Parse Epinions reviews"):
        username = file_path.name[: -len("_reviews.csv")].strip()
        if not username:
            continue
        try:
            with file_path.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
                reader = csv.reader(handle)
                for row in reader:
                    if len(row) < 9:
                        continue
                    item_raw = row[4].strip() or row[3].strip()
                    if not item_raw:
                        continue
                    rating = float(row[8])
                    category = row[7].strip() if len(row) > 7 else ""
                    timestamp_raw = row[0].strip() if row else ""
                    records.append((username, item_raw, rating, timestamp_raw, category))
        except OSError:
            continue
    frame = pd.DataFrame(records, columns=["user_raw", "item_raw", "rating", "timestamp_raw", "category"])
    frame["timestamp"] = frame["timestamp_raw"].map(_parse_epinions_date)
    return frame


def _parse_epinions_social() -> pd.DataFrame:
    dataset_root = RAW_ROOT / "Epinions" / "dataset"
    records: set[tuple[str, str]] = set()
    for name, reverse in [("userTrust.csv", False), ("userTrusted.csv", True)]:
        with (dataset_root / name).open("r", encoding="utf-8", errors="ignore", newline="") as handle:
            reader = csv.reader(handle)
            for row in _progress(reader, desc=f"Parse Epinions {name}"):
                if len(row) < 2:
                    continue
                if reverse:
                    trustee, trustor = row[0].strip(), row[1].strip()
                else:
                    trustor, trustee = row[0].strip(), row[1].strip()
                if trustor and trustee and trustor != trustee:
                    records.add((trustor, trustee))
    return pd.DataFrame(sorted(records), columns=["trustor_raw", "trustee_raw"])


def _parse_yelp_interactions() -> pd.DataFrame:
    data_root = HDSR_DATA_ROOT / "Yelp2018"
    pieces = []
    for split in ["train", "valid", "test"]:
        frame = pd.read_csv(data_root / f"{split}.txt", sep="\t", header=None, names=["user_raw", "item_raw", "rating"])
        frame["timestamp"] = pd.NaT
        frame["timestamp_raw"] = ""
        frame["category"] = ""
        pieces.append(frame)
    frame = pd.concat(pieces, ignore_index=True)
    frame["user_raw"] = frame["user_raw"].astype(str)
    frame["item_raw"] = frame["item_raw"].astype(str)
    frame["rating"] = 1.0
    return frame[["user_raw", "item_raw", "rating", "timestamp_raw", "category", "timestamp"]]


def _parse_yelp_social() -> pd.DataFrame:
    data_root = HDSR_DATA_ROOT / "Yelp2018"
    social = pd.read_csv(data_root / "SG.txt", sep="\t", header=None, names=["trustor_raw", "trustee_raw"])
    social["trustor_raw"] = social["trustor_raw"].astype(str)
    social["trustee_raw"] = social["trustee_raw"].astype(str)
    social = social[social["trustor_raw"] != social["trustee_raw"]].drop_duplicates()
    return social


def load_raw_dataset(dataset: str, cache_root: Path) -> DatasetPayload:
    if dataset == "Ciao":
        interactions = _parse_ciao_interactions()
        social = _parse_ciao_social()
        raw_paths = [
            RAW_ROOT / "Ciao" / "dataset" / "rating.txt",
            RAW_ROOT / "Ciao" / "dataset" / "trustnetwork.txt",
        ]
    elif dataset == "Epinions":
        interactions = _parse_epinions_reviews(cache_root / "epinions_extract")
        social = _parse_epinions_social()
        raw_paths = [
            RAW_ROOT / "Epinions" / "dataset" / "reviews.rar",
            RAW_ROOT / "Epinions" / "dataset" / "userTrust.csv",
            RAW_ROOT / "Epinions" / "dataset" / "userTrusted.csv",
            RAW_ROOT / "Epinions" / "dataset" / "userreview.txt",
        ]
    elif dataset == "Yelp":
        interactions = _parse_yelp_interactions()
        social = _parse_yelp_social()
        raw_paths = [
            HDSR_DATA_ROOT / "Yelp2018" / "train.txt",
            HDSR_DATA_ROOT / "Yelp2018" / "valid.txt",
            HDSR_DATA_ROOT / "Yelp2018" / "test.txt",
            HDSR_DATA_ROOT / "Yelp2018" / "SG.txt",
        ]
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")
    return DatasetPayload(interactions=interactions, social=social, raw_paths=raw_paths)


def deduplicate_interactions(frame: pd.DataFrame) -> pd.DataFrame:
    ordered = frame.copy()
    ordered["timestamp_rank"] = ordered["timestamp"].fillna(pd.Timestamp("1970-01-01"))
    ordered = ordered.sort_values(["user_raw", "item_raw", "timestamp_rank"])
    dedup = ordered.drop_duplicates(subset=["user_raw", "item_raw"], keep="last")
    return dedup.drop(columns=["timestamp_rank"]).reset_index(drop=True)


def filter_positive_interactions(frame: pd.DataFrame, min_positive_rating: float | None) -> pd.DataFrame:
    if min_positive_rating is None:
        return frame.reset_index(drop=True)
    filtered = frame[frame["rating"] >= min_positive_rating].copy()
    return filtered.reset_index(drop=True)


def iterative_k_core(frame: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    filtered = frame.copy()
    while True:
        before = len(filtered)
        user_counts = filtered["user_raw"].value_counts()
        keep_users = user_counts[user_counts >= k].index
        filtered = filtered[filtered["user_raw"].isin(keep_users)].copy()
        if len(filtered) == before:
            break
    return filtered.reset_index(drop=True)


def split_user_interactions(frame: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_parts = []
    valid_parts = []
    test_parts = []
    for _, group in frame.groupby("user_raw", sort=False):
        sampled = group.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        n_items = len(sampled)
        n_valid = max(1, int(math.floor(n_items * 0.1)))
        n_test = max(1, int(math.floor(n_items * 0.1)))
        if n_items - n_valid - n_test < 1:
            n_valid = 1
            n_test = 1
        train_end = n_items - n_valid - n_test
        train_parts.append(sampled.iloc[:train_end])
        valid_parts.append(sampled.iloc[train_end : train_end + n_valid])
        test_parts.append(sampled.iloc[train_end + n_valid :])
    train = pd.concat(train_parts, ignore_index=True)
    valid = pd.concat(valid_parts, ignore_index=True)
    test = pd.concat(test_parts, ignore_index=True)
    return train, valid, test


def retain_social_neighbors(interactions: pd.DataFrame, social: pd.DataFrame) -> tuple[pd.DataFrame, set[str]]:
    interaction_users = set(interactions["user_raw"].tolist())
    social = social[
        social["trustor_raw"].isin(interaction_users) | social["trustee_raw"].isin(interaction_users)
    ].copy()
    user_universe = interaction_users | set(social["trustor_raw"].tolist()) | set(social["trustee_raw"].tolist())
    social = social[
        social["trustor_raw"].isin(user_universe) & social["trustee_raw"].isin(user_universe)
    ].drop_duplicates()
    return social.reset_index(drop=True), user_universe


def retain_interaction_subgraph(interactions: pd.DataFrame, social: pd.DataFrame) -> tuple[pd.DataFrame, set[str]]:
    interaction_users = set(interactions["user_raw"].tolist())
    social = social[
        social["trustor_raw"].isin(interaction_users) & social["trustee_raw"].isin(interaction_users)
    ].drop_duplicates()
    return social.reset_index(drop=True), interaction_users


def retain_full_social(interactions: pd.DataFrame, social: pd.DataFrame) -> tuple[pd.DataFrame, set[str]]:
    interaction_users = set(interactions["user_raw"].tolist())
    social = social.drop_duplicates().reset_index(drop=True)
    user_universe = interaction_users | set(social["trustor_raw"].tolist()) | set(social["trustee_raw"].tolist())
    return social, user_universe


def apply_dataset_policy(dataset: str, interactions: pd.DataFrame, social: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, set[str], DatasetPolicy]:
    policy = DATASET_POLICIES[dataset]
    filtered_interactions = interactions.copy()
    if policy.apply_user_k_core:
        filtered_interactions = iterative_k_core(filtered_interactions, k=5)
    if policy.social_mode == "one_hop_union":
        filtered_social, user_universe = retain_social_neighbors(filtered_interactions, social)
    elif policy.social_mode == "interaction_subgraph":
        filtered_social, user_universe = retain_interaction_subgraph(filtered_interactions, social)
    elif policy.social_mode == "full_social":
        filtered_social, user_universe = retain_full_social(filtered_interactions, social)
    else:
        raise ValueError(f"Unsupported social mode: {policy.social_mode}")
    return filtered_interactions, filtered_social, user_universe, policy


def remap_dataset(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    test: pd.DataFrame,
    social: pd.DataFrame,
    user_universe: Iterable[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, dict[str, int]]]:
    item_universe = sorted(set(train["item_raw"]) | set(valid["item_raw"]) | set(test["item_raw"]))
    user_universe = sorted(set(user_universe))
    user_map = {raw_id: idx for idx, raw_id in enumerate(user_universe)}
    item_map = {raw_id: idx for idx, raw_id in enumerate(item_universe)}

    def _map_interactions(frame: pd.DataFrame) -> pd.DataFrame:
        mapped = frame.copy()
        mapped["user_id"] = mapped["user_raw"].map(user_map)
        mapped["item_id"] = mapped["item_raw"].map(item_map)
        return mapped[["user_id", "item_id", "rating"]].sort_values(["user_id", "item_id"]).reset_index(drop=True)

    mapped_social = social.copy()
    mapped_social["trustor_id"] = mapped_social["trustor_raw"].map(user_map)
    mapped_social["trustee_id"] = mapped_social["trustee_raw"].map(user_map)
    mapped_social = mapped_social[["trustor_id", "trustee_id"]].drop_duplicates().sort_values(
        ["trustor_id", "trustee_id"]
    )
    return (
        _map_interactions(train),
        _map_interactions(valid),
        _map_interactions(test),
        mapped_social.reset_index(drop=True),
        {"user_map_size": len(user_map), "item_map_size": len(item_map)},
    )


def validate_remap(train: pd.DataFrame, valid: pd.DataFrame, test: pd.DataFrame, social: pd.DataFrame) -> dict[str, object]:
    users = pd.concat([train["user_id"], valid["user_id"], test["user_id"]], ignore_index=True)
    items = pd.concat([train["item_id"], valid["item_id"], test["item_id"]], ignore_index=True)
    all_users = set(users.tolist()) | set(social["trustor_id"].tolist()) | set(social["trustee_id"].tolist())
    all_items = set(items.tolist())
    ratio = {
        "train": len(train) / (len(train) + len(valid) + len(test)),
        "valid": len(valid) / (len(train) + len(valid) + len(test)),
        "test": len(test) / (len(train) + len(valid) + len(test)),
    }
    return {
        "min_user_id": min(all_users) if all_users else 0,
        "max_user_id": max(all_users) if all_users else -1,
        "user_count": len(all_users),
        "min_item_id": min(all_items) if all_items else 0,
        "max_item_id": max(all_items) if all_items else -1,
        "item_count": len(all_items),
        "split_ratio": ratio,
        "social_edge_valid": bool(
            set(social["trustor_id"]).issubset(all_users) and set(social["trustee_id"]).issubset(all_users)
        ),
    }


def compute_metadata(
    dataset: str,
    seed: int,
    policy: DatasetPolicy,
    raw_payload: DatasetPayload,
    filtered_interactions: pd.DataFrame,
    train: pd.DataFrame,
    valid: pd.DataFrame,
    test: pd.DataFrame,
    social: pd.DataFrame,
    remap_stats: dict[str, int],
    validation: dict[str, object],
) -> dict[str, object]:
    paper_counts = PAPER_DATASET_COUNTS[dataset]
    rebuilt_counts = {
        "users": validation["user_count"],
        "items": validation["item_count"],
        "interactions": len(filtered_interactions),
        "social_links": len(social),
    }
    deltas = {key: rebuilt_counts[key] - paper_counts[key] for key in paper_counts}
    return {
        "dataset": dataset,
        "seed": seed,
        "source_hash": source_signature(raw_payload.raw_paths, {"seed": seed}),
        "policy": {
            "apply_user_k_core": policy.apply_user_k_core,
            "social_mode": policy.social_mode,
            "notes": policy.notes,
            "min_positive_rating": policy.min_positive_rating,
        },
        "raw_counts": {
            "interactions": len(raw_payload.interactions),
            "social_links": len(raw_payload.social),
        },
        "filtered_counts": rebuilt_counts,
        "paper_counts": paper_counts,
        "deltas_vs_paper": deltas,
        "split_counts": {
            "train": len(train),
            "valid": len(valid),
            "test": len(test),
        },
        "remap": remap_stats,
        "validation": validation,
    }


def write_split(frame: pd.DataFrame, path: Path) -> None:
    ensure_dir(path.parent)
    frame.to_csv(path, sep="\t", header=False, index=False)


def preprocess_dataset(dataset: str, seed: int, output_root: Path, cache_root: Path) -> dict[str, object]:
    raw_payload = load_raw_dataset(dataset, cache_root)
    policy = DATASET_POLICIES[dataset]
    interactions = deduplicate_interactions(raw_payload.interactions)
    interactions = filter_positive_interactions(interactions, policy.min_positive_rating)
    interactions, social, user_universe, policy = apply_dataset_policy(
        dataset=dataset,
        interactions=interactions,
        social=raw_payload.social,
    )
    train_raw, valid_raw, test_raw = split_user_interactions(interactions, seed=seed)
    train, valid, test, mapped_social, remap_stats = remap_dataset(
        train_raw, valid_raw, test_raw, social, user_universe
    )
    validation = validate_remap(train, valid, test, mapped_social)
    metadata = compute_metadata(
        dataset=dataset,
        seed=seed,
        policy=policy,
        raw_payload=raw_payload,
        filtered_interactions=interactions,
        train=train,
        valid=valid,
        test=test,
        social=mapped_social,
        remap_stats=remap_stats,
        validation=validation,
    )

    seed_dir = ensure_dir(output_root / dataset / f"seed_{seed}")
    write_split(train, seed_dir / "train.tsv")
    write_split(valid, seed_dir / "valid.tsv")
    write_split(test, seed_dir / "test.tsv")
    write_split(mapped_social, seed_dir / "social.tsv")
    save_json(metadata, seed_dir / "metadata.json")
    return metadata


def collect_metadata_table(metadata_rows: list[dict[str, object]]) -> pd.DataFrame:
    rows = []
    for meta in metadata_rows:
        row = {
            "dataset": meta["dataset"],
            "seed": meta["seed"],
            "users": meta["filtered_counts"]["users"],
            "items": meta["filtered_counts"]["items"],
            "interactions": meta["filtered_counts"]["interactions"],
            "social_links": meta["filtered_counts"]["social_links"],
            "delta_users": meta["deltas_vs_paper"]["users"],
            "delta_items": meta["deltas_vs_paper"]["items"],
            "delta_interactions": meta["deltas_vs_paper"]["interactions"],
            "delta_social_links": meta["deltas_vs_paper"]["social_links"],
        }
        rows.append(row)
    return pd.DataFrame(rows)
