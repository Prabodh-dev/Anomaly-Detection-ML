from __future__ import annotations

import argparse
from typing import Any, Dict, Optional

import joblib
import numpy as np
import pandas as pd

from src.config import load_yaml
from src.features import transform_features
from src.models import (
    iforest_score,
    normalize_scores,
    ocsvm_score,
    zscore_anomaly_score,
)


def precision_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    idx = np.argsort(scores)[::-1][:k]
    return float(np.mean(y_true[idx] == 1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--input", type=str, required=True, help="CSV with label column")
    parser.add_argument("--label_col", type=str, default=None, help="Label column name (1=anomaly,0=normal)")
    args = parser.parse_args()

    cfg: Dict[str, Any] = load_yaml(args.config)
    label_col = args.label_col or cfg["data"].get("label_col") or "is_anomaly"

    df = pd.read_csv(args.input)
    if label_col not in df.columns:
        raise ValueError(f"Label column '{label_col}' not found in input CSV.")

    y = df[label_col].to_numpy().astype(int)

    bundle_path = f"{cfg['paths']['model_dir']}/bundle.joblib"
    models = joblib.load(bundle_path)

    X = transform_features(df, models.cols, models.scaler)

    z = normalize_scores(zscore_anomaly_score(X))
    finals = [z]

    if models.isolation_forest is not None:
        finals.append(normalize_scores(iforest_score(models.isolation_forest, X)))

    if models.one_class_svm is not None:
        finals.append(normalize_scores(ocsvm_score(models.one_class_svm, X)))

    final_score = np.mean(np.vstack(finals), axis=0)

    k_list = [10, 25, 50, 100]
    print(f"Evaluation using label_col='{label_col}'")
    for k in k_list:
        if k <= len(df):
            p = precision_at_k(y, final_score, k)
            print(f"Precision@{k}: {p:.3f}")

    top_k = int(cfg["scoring"]["top_k"])
    idx = np.argsort(final_score)[::-1][:top_k]
    print(f"Anomaly rate in Top-{top_k}: {float(np.mean(y[idx]==1)):.3f}")


if __name__ == "__main__":
    main()
