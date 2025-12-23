from __future__ import annotations

import argparse
from typing import Any, Dict

import joblib
import pandas as pd

from src.config import load_yaml
from src.data import get_dataset
from src.features import build_features
from src.models import (
    TrainedModels,
    fit_isolation_forest,
    fit_one_class_svm,
)
from src.utils import ensure_dir, save_json, set_seed, train_test_split_time_safe


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    cfg: Dict[str, Any] = load_yaml(args.config)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    df = get_dataset(cfg, seed=seed)

    train_df, test_df = train_test_split_time_safe(df, frac_train=0.8)

    use_cols = cfg["features"]["use_columns"]
    scaling = cfg["features"]["scaling"]
    fb = build_features(train_df, use_columns=use_cols, scaling=scaling)

    zthr = float(cfg["models"]["zscore_threshold"])

    if_cfg = cfg["models"]["isolation_forest"]
    iso = fit_isolation_forest(fb.X, if_cfg, seed=seed) if bool(if_cfg["enabled"]) else None

    svm_cfg = cfg["models"]["one_class_svm"]
    oc = fit_one_class_svm(fb.X, svm_cfg) if bool(svm_cfg["enabled"]) else None

    models = TrainedModels(
        cols=fb.cols,
        scaler=fb.scaler,
        zscore_threshold=zthr,
        isolation_forest=iso,
        one_class_svm=oc,
    )

    artifacts_dir = cfg["paths"]["artifacts_dir"]
    model_dir = cfg["paths"]["model_dir"]
    ensure_dir(artifacts_dir)
    ensure_dir(model_dir)

    joblib.dump(models, f"{model_dir}/bundle.joblib")

    sample_path = cfg["paths"]["sample_scoring_data"]
    cols_to_save = models.cols.copy()
    if cfg["data"]["label_col"] in test_df.columns if cfg["data"]["label_col"] else False:
        cols_to_save.append(cfg["data"]["label_col"])
    if "is_anomaly" in test_df.columns:
        cols_to_save.append("is_anomaly")
        cols_to_save = list(dict.fromkeys(cols_to_save))

    test_df[cols_to_save].head(3000).to_csv(sample_path, index=False)

    metrics = {
        "rows_total": int(len(df)),
        "rows_train": int(len(train_df)),
        "rows_test": int(len(test_df)),
        "feature_cols": models.cols,
        "scaling": scaling,
        "models_enabled": {
            "zscore": True,
            "isolation_forest": iso is not None,
            "one_class_svm": oc is not None,
        },
        "notes": "This is unsupervised anomaly detection. If labels exist, run evaluate.py.",
    }
    save_json(metrics, cfg["paths"]["metrics_path"])

    print("✅ Training complete")
    print(f"Saved model bundle: {model_dir}/bundle.joblib")
    print(f"Saved sample scoring data: {sample_path}")
    print(f"Saved metrics: {cfg['paths']['metrics_path']}")


if __name__ == "__main__":
    main()
