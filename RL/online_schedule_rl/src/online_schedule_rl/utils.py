"""Small utilities: seeding, YAML/JSON/CSV I/O, run directories."""

from __future__ import annotations

import csv
import json
import os
import random
from datetime import datetime
from typing import Any, Dict, List

import numpy as np

__all__ = [
    "seed_everything",
    "load_yaml",
    "save_yaml",
    "save_json",
    "load_json",
    "save_csv",
    "timestamp",
    "make_run_dir",
]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def load_yaml(path: str) -> Dict[str, Any]:
    import yaml

    with open(path, "r") as fh:
        return yaml.safe_load(fh)


def save_yaml(obj: Dict[str, Any], path: str) -> None:
    import yaml

    with open(path, "w") as fh:
        yaml.safe_dump(obj, fh, sort_keys=False)


def save_json(obj: Any, path: str) -> None:
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=_json_default)


def load_json(path: str) -> Any:
    with open(path, "r") as fh:
        return json.load(fh)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def save_csv(rows: List[Dict[str, Any]], path: str) -> None:
    if not rows:
        # still create an empty file so downstream tooling does not crash
        open(path, "w").close()
        return
    fieldnames: List[str] = []
    for r in rows:
        for k in r:
            if k not in fieldnames:
                fieldnames.append(k)
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: _csv_value(r.get(k, "")) for k in fieldnames})


def _csv_value(v):
    if isinstance(v, np.ndarray):
        return " ".join(str(int(x)) if float(x).is_integer() else str(x) for x in v)
    if isinstance(v, (list, tuple)):
        return " ".join(str(x) for x in v)
    return v


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def make_run_dir(base: str = "runs", tag: str | None = None) -> str:
    name = timestamp() + (f"_{tag}" if tag else "")
    path = os.path.join(base, name)
    os.makedirs(path, exist_ok=True)
    return path
