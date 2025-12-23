from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler, StandardScaler

from src.utils import infer_numeric_columns


@dataclass
class FeatureBundle:
    X: np.ndarray
    cols: list[str]
    scaler: object


def build_features(df: pd.DataFrame, use_columns: Optional[list[str]], scaling: str) -> FeatureBundle:
    """
    - selects numeric columns
    - optionally restricts to use_columns
    - scales features
    """
    numeric_cols = infer_numeric_columns(df)

    if "is_anomaly" in numeric_cols:
        numeric_cols.remove("is_anomaly")

    cols = use_columns if use_columns else numeric_cols

    if not cols:
        raise ValueError("No numeric columns found for features.")

    X = df[cols].to_numpy(dtype=float)

    if scaling == "robust":
        scaler = RobustScaler()
    elif scaling == "standard":
        scaler = StandardScaler()
    else:
        raise ValueError("features.scaling must be 'standard' or 'robust'")

    Xs = scaler.fit_transform(X)

    return FeatureBundle(X=Xs, cols=cols, scaler=scaler)


def transform_features(df: pd.DataFrame, cols: list[str], scaler) -> np.ndarray:
    X = df[cols].to_numpy(dtype=float)
    return scaler.transform(X)
