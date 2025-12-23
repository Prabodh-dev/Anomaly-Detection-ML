from __future__ import annotations

import argparse
from typing import Any, Dict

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
from src.utils import ensure_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--input", type=str, required=True, help="CSV to score")
    args = parser.parse_args()

    cfg: Dict[str, Any] = load_yaml(args.config)

    bundle_path = f"{cfg['paths']['model_dir']}/bundle.joblib"
    models = joblib.load(bundle_path)

    df = pd.read_csv(args.input)

    missing = [c for c in models.cols if c not in df.columns]
    if missing:
        raise ValueError(f"Input is missing required columns: {missing}")

    X = transform_features(df, models.cols, models.scaler)

    scores = {}

    z = zscore_anomaly_score(X)
    scores["zscore_raw"] = z
    scores["zscore_norm"] = normalize_scores(z)
    scores["zscore_flag"] = (z >= float(models.zscore_threshold)).astype(int)

    if models.isolation_forest is not None:
        ifs = iforest_score(models.isolation_forest, X)
        scores["iforest_raw"] = ifs
        scores["iforest_norm"] = normalize_scores(ifs)

    if models.one_class_svm is not None:
        svs = ocsvm_score(models.one_class_svm, X)
        scores["ocsvm_raw"] = svs
        scores["ocsvm_norm"] = normalize_scores(svs)

    norms = []
    for k in ["zscore_norm", "iforest_norm", "ocsvm_norm"]:
        if k in scores:
            norms.append(scores[k])
    final_score = np.mean(np.vstack(norms), axis=0) if norms else scores["zscore_norm"]
    df_out = df.copy()
    df_out["anomaly_score"] = final_score

    df_out = df_out.sort_values("anomaly_score", ascending=False).reset_index(drop=True)

    top_k = int(cfg["scoring"]["top_k"])
    report = df_out.head(top_k).copy()

    out_path = cfg["scoring"]["output_path"]
    ensure_dir(cfg["paths"]["artifacts_dir"])
    report.to_csv(out_path, index=False)

    print("✅ Scoring complete")
    print(f"Top-{top_k} anomaly report saved to: {out_path}")
    print("\nTop 5 anomalies (preview):")
    print(report.head(5)[models.cols + ["anomaly_score"]])


if __name__ == "__main__":
    main()
