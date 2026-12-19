"""Production feature & score drift monitoring using PSI and two-sample KS tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.config import BASELINE_WEEKS, KS_ALPHA, MONITOR_WEEKS, PSI_ALERT, PSI_MONITOR


DRIFT_FEATURES = [
    "avg_ticket_inr",
    "decline_rate_pct",
    "card_share_pct",
    "upi_share_pct",
    "refund_rate_pct",
    "cb_rate_bps",
    "hybrid_score",
]


def calculate_psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    exp = exp[np.isfinite(exp)]
    act = act[np.isfinite(act)]
    if len(exp) == 0 or len(act) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(exp, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_c = np.histogram(exp, bins=edges)[0].astype(float)
    act_c = np.histogram(act, bins=edges)[0].astype(float)
    eps = 1e-4
    exp_pct = np.clip(exp_c / max(exp_c.sum(), 1.0), eps, 1.0)
    act_pct = np.clip(act_c / max(act_c.sum(), 1.0), eps, 1.0)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def classify_drift(psi: float, ks_pvalue: float) -> str:
    if psi >= PSI_ALERT:
        return "Alert (Retrain/Investigate)"
    if psi >= PSI_MONITOR or ks_pvalue < KS_ALPHA:
        return "Monitor"
    return "Stable"


def build_drift_report(
    scored_df: pd.DataFrame,
    baseline_weeks: list[int] = BASELINE_WEEKS,
    monitor_weeks: list[int] = MONITOR_WEEKS,
) -> pd.DataFrame:
    base = scored_df[scored_df["week_num"].isin(baseline_weeks)]
    mon = scored_df[scored_df["week_num"].isin(monitor_weeks)]

    rows = []
    for col in DRIFT_FEATURES:
        b_vals = base[col].dropna().to_numpy(dtype=float)
        m_vals = mon[col].dropna().to_numpy(dtype=float)
        psi = calculate_psi(b_vals, m_vals, n_bins=10)
        ks_stat, ks_p = ks_2samp(b_vals, m_vals)
        rows.append(
            {
                "feature": col,
                "baseline_mean": round(float(np.mean(b_vals)), 2),
                "monitor_mean": round(float(np.mean(m_vals)), 2),
                "mean_shift_pct": round(
                    100.0 * (float(np.mean(m_vals)) - float(np.mean(b_vals))) / max(abs(float(np.mean(b_vals))), 1e-6),
                    2,
                ),
                "psi": round(psi, 4),
                "ks_stat": round(float(ks_stat), 4),
                "ks_pvalue": round(float(ks_p), 6),
                "status": classify_drift(psi, float(ks_p)),
            }
        )
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
