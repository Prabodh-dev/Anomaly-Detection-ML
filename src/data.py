from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class SyntheticConfig:
    n_rows: int = 15000
    anomaly_rate: float = 0.03


def generate_synthetic_transactions(cfg: SyntheticConfig, seed: int = 42) -> pd.DataFrame:
    """
    Generates transaction-like data:
    - amount
    - hour_of_day
    - day_of_week
    - tx_per_user_1h
    - avg_amount_user_24h
    - merchant_risk_score

    Adds anomalies by injecting unusual patterns.
    Also includes optional label column 'is_anomaly' for evaluation.
    """
    rng = np.random.default_rng(seed)

    n = cfg.n_rows
    amount = rng.lognormal(mean=3.2, sigma=0.6, size=n)
    hour = rng.integers(0, 24, size=n)
    dow = rng.integers(0, 7, size=n)

    tx_per_user_1h = rng.poisson(lam=2.0, size=n).astype(float)
    avg_amount_user_24h = rng.lognormal(mean=3.0, sigma=0.4, size=n)
    merchant_risk = np.clip(rng.normal(loc=0.35, scale=0.15, size=n), 0, 1)

    df = pd.DataFrame(
        {
            "amount": amount,
            "hour_of_day": hour.astype(float),
            "day_of_week": dow.astype(float),
            "tx_per_user_1h": tx_per_user_1h,
            "avg_amount_user_24h": avg_amount_user_24h,
            "merchant_risk_score": merchant_risk,
        }
    )

    n_anom = int(n * cfg.anomaly_rate)
    anom_idx = rng.choice(n, size=n_anom, replace=False)
    df["is_anomaly"] = 0
    df.loc[anom_idx, "is_anomaly"] = 1

    df.loc[anom_idx, "amount"] *= rng.uniform(8, 25, size=n_anom)

    df.loc[anom_idx, "hour_of_day"] = rng.choice([0, 1, 2, 3, 4], size=n_anom)
    df.loc[anom_idx, "tx_per_user_1h"] += rng.uniform(8, 30, size=n_anom)

    df.loc[anom_idx, "merchant_risk_score"] = np.clip(
        df.loc[anom_idx, "merchant_risk_score"] + rng.uniform(0.3, 0.6, size=n_anom),
        0,
        1,
    )
    df.loc[anom_idx, "avg_amount_user_24h"] *= rng.uniform(2, 7, size=n_anom)

    return df


def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def get_dataset(raw_cfg: dict, seed: int) -> pd.DataFrame:
    mode = raw_cfg["data"]["mode"]
    if mode == "synthetic":
        s = raw_cfg["data"]["synthetic"]
        cfg = SyntheticConfig(n_rows=int(s["n_rows"]), anomaly_rate=float(s["anomaly_rate"]))
        return generate_synthetic_transactions(cfg, seed=seed)

    if mode == "csv":
        return load_csv(raw_cfg["data"]["csv_path"])

    raise ValueError(f"Unknown data.mode: {mode}")
