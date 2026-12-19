"""Hybrid merchant risk engine: deterministic policy rules + anomaly + risk score."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import RULES, SEED, SLA_HOURS


MODEL_FEATURES = [
    "cb_rate_bps",
    "rolling_2w_cb_bps",
    "refund_rate_pct",
    "decline_rate_pct",
    "ticket_jump_ratio",
    "peer_cb_ratio",
    "card_share_pct",
    "avg_days_to_cb",
]


def evaluate_policy_rules(row: pd.Series) -> list[str]:
    codes: list[str] = []
    if row["cb_rate_bps"] >= RULES["cb_rate_freeze_bps"]:
        codes.append("CB_RATE_GT_200BPS")
    elif row["cb_rate_bps"] >= RULES["cb_rate_hold_bps"]:
        codes.append("CB_RATE_GT_100BPS")
    if row["refund_rate_pct"] >= RULES["refund_rate_pct"]:
        codes.append("REFUND_SURGE")
    if (pd.notna(row["peer_cb_ratio"])) and row["peer_cb_ratio"] >= RULES["peer_cb_ratio"] and row["cb_cnt"] >= 1:
        codes.append("SPIKE_VS_PEER_3X")
    if (pd.notna(row["ticket_jump_ratio"])) and row["ticket_jump_ratio"] >= RULES["ticket_jump_ratio"]:
        codes.append("HIGH_TICKET_JUMP")
    if row["decline_rate_pct"] >= RULES["decline_rate_pct"]:
        codes.append("DECLINE_RATE_SPIKE")
    return codes


def rule_only_tier(codes: list[str]) -> str:
    if "CB_RATE_GT_200BPS" in codes:
        return "Freeze"
    if "CB_RATE_GT_100BPS" in codes or len(codes) >= 2:
        return "Hold Payout"
    if len(codes) == 1:
        return "Monitor"
    return "Low"


def _prep_matrix(df: pd.DataFrame) -> np.ndarray:
    x = df[MODEL_FEATURES].copy()
    x["ticket_jump_ratio"] = x["ticket_jump_ratio"].fillna(1.0)
    x["peer_cb_ratio"] = x["peer_cb_ratio"].fillna(1.0)
    return x.fillna(0.0).to_numpy(dtype=float)


def fit_and_score(features_df: pd.DataFrame) -> pd.DataFrame:
    df = features_df.copy()
    # Strict temporal split: fit models on W01..W08 only (no future leakage)
    train = df[df["week_num"] <= 8].copy()
    X_train = _prep_matrix(train)
    X_all = _prep_matrix(df)

    # 1. Unsupervised Isolation Forest trained on baseline weeks
    iso_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("iso", IsolationForest(n_estimators=150, contamination=0.05, random_state=SEED)),
        ]
    )
    iso_pipe.fit(X_train)
    # Higher value => more anomalous
    raw_anom = -iso_pipe.decision_function(X_all)
    anom_min, anom_max = float(raw_anom[: len(train)].min()), float(raw_anom[: len(train)].max())
    # Re-scale using train distribution range
    train_anom = -iso_pipe.decision_function(X_train)
    denom = max(float(train_anom.max() - train_anom.min()), 1e-6)
    anom_score = np.clip((raw_anom - float(train_anom.min())) / denom, 0.0, 1.5)
    df["anomaly_score"] = np.round(anom_score, 4)

    # 2. Supervised Logistic Regression proxy trained ONLY on W01..W08 observable risk flag
    # Target: merchant-week had elevated chargeback loss (> 100 bps) or friendly-fraud pattern in train
    y_train = (train["risk_archetype"] != "normal").astype(int).to_numpy()
    lr_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(C=0.8, class_weight="balanced", max_iter=500)),
        ]
    )
    lr_pipe.fit(X_train, y_train)
    df["ml_risk_prob"] = np.round(lr_pipe.predict_proba(X_all)[:, 1], 4)

    # 3. Deterministic policy codes + composite 0..100 risk score
    codes_list = [evaluate_policy_rules(row) for _, row in df.iterrows()]
    df["trigger_codes"] = [", ".join(c) if c else "NONE" for c in codes_list]
    df["rule_count"] = [len(c) for c in codes_list]
    df["rule_only_tier"] = [rule_only_tier(c) for c in codes_list]

    rule_pts = np.clip(df["rule_count"].to_numpy() * 16.0, 0.0, 50.0)
    anom_pts = np.clip(df["anomaly_score"].to_numpy() / 1.2 * 25.0, 0.0, 25.0)
    ml_pts = df["ml_risk_prob"].to_numpy() * 35.0
    df["hybrid_score"] = np.round(np.clip(rule_pts + anom_pts + ml_pts, 0.0, 100.0), 1)

    # Hybrid tiering cuts false positives from single-metric spikes
    conditions = [
        (df["cb_rate_bps"] >= RULES["cb_rate_freeze_bps"]) | (df["hybrid_score"] >= 75.0),
        (df["hybrid_score"] >= 50.0) | ((df["cb_rate_bps"] >= RULES["cb_rate_hold_bps"]) & (df["ml_risk_prob"] >= 0.45)),
        (df["hybrid_score"] >= 32.0) | (df["rule_count"] >= 1),
    ]
    choices = ["Freeze", "Hold Payout", "Monitor"]
    df["hybrid_tier"] = np.select(conditions, choices, default="Low")
    df["sla_hours"] = df["hybrid_tier"].map(SLA_HOURS)
    return df
