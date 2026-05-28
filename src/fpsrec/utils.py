import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import yaml


PAPER_DATASET_COUNTS = {
    "Ciao": {
        "users": 10908,
        "items": 106807,
        "interactions": 277251,
        "social_links": 130512,
    },
    "Epinions": {
        "users": 30671,
        "items": 195903,
        "interactions": 680287,
        "social_links": 281779,
    },
    "Yelp": {
        "users": 30934,
        "items": 22123,
        "interactions": 441304,
        "social_links": 1001010,
    },
}


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def set_seed(seed: int, reproducible: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if reproducible:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    else:
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def save_json(payload: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, sort_keys=True)


def load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def merge_config(config_path: str | Path, dataset: str) -> dict[str, Any]:
    raw = load_yaml(config_path)
    merged = dict(raw.get("defaults", {}))
    merged.update(raw.get("datasets", {}).get(dataset, {}))
    merged["dataset"] = dataset
    return merged


def source_signature(paths: Iterable[str | Path], extra: dict[str, Any] | None = None) -> str:
    digest = hashlib.sha1()
    for path in sorted(str(Path(path)) for path in paths):
        p = Path(path)
        digest.update(str(p.resolve()).encode("utf-8"))
        if p.exists():
            stat = p.stat()
            digest.update(str(stat.st_size).encode("utf-8"))
            digest.update(str(int(stat.st_mtime)).encode("utf-8"))
    if extra:
        digest.update(json.dumps(extra, sort_keys=True).encode("utf-8"))
    return digest.hexdigest()


def infer_device(device: str | None = None) -> str:
    if device:
        if device.startswith("cuda") and not torch.cuda.is_available():
            return "cpu"
        return device
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def to_builtin(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {k: to_builtin(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_builtin(v) for v in value]
    return value

