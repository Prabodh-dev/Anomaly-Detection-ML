from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM


@dataclass
class TrainedModels:
    cols: list[str]
    scaler: object
    zscore_threshold: float
    isolation_forest: Optional[IsolationForest]
    one_class_svm: Optional[OneClassSVM]


def zscore_anomaly_score(X: np.ndarray) -> np.ndarray:
    """
    Returns anomaly score based on max absolute z-score per row.
    (X is already scaled, so this becomes 'how extreme' per row.)
    """
    return np.max(np.abs(X), axis=1)


def fit_isolation_forest(X: np.ndarray, cfg: dict, seed: int) -> IsolationForest:
    return IsolationForest(
        n_estimators=int(cfg["n_estimators"]),
        contamination=float(cfg["contamination"]),
        random_state=seed,
        n_jobs=-1,
    ).fit(X)


def iforest_score(model: IsolationForest, X: np.ndarray) -> np.ndarray:
    """
    IsolationForest: decision_function gives higher = more normal
    We'll convert to anomaly score where higher = more anomalous.
    """
    normality = model.decision_function(X)
    return -normality


def fit_one_class_svm(X: np.ndarray, cfg: dict) -> OneClassSVM:
    return OneClassSVM(
        nu=float(cfg["nu"]),
        kernel=str(cfg["kernel"]),
        gamma=str(cfg["gamma"]),
    ).fit(X)


def ocsvm_score(model: OneClassSVM, X: np.ndarray) -> np.ndarray:
    normality = model.decision_function(X).reshape(-1)
    return -normality


def normalize_scores(scores: np.ndarray) -> np.ndarray:
    s = scores.astype(float)
    mn, mx = float(np.min(s)), float(np.max(s))
    if mx - mn < 1e-9:
        return np.zeros_like(s)
    return (s - mn) / (mx - mn)
