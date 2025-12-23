from __future__ import annotations

import json
import os
import random
from typing import Any, Dict, Tuple

import numpy as np


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_json(obj: Dict[str, Any], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def infer_numeric_columns(df) -> list[str]:
    cols = []
    for c in df.columns:
        if str(df[c].dtype).startswith(("int", "float")):
            cols.append(c)
    return cols


def train_test_split_time_safe(df, frac_train: float = 0.8) -> Tuple:
    """
    Simple split that keeps order (useful for time-ish data).
    """
    n = len(df)
    n_train = int(n * frac_train)
    return df.iloc[:n_train].copy(), df.iloc[n_train:].copy()
