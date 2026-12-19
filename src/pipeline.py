"""End-to-end Merchant Risk & Drift-Monitored Early-Warning pipeline."""

from __future__ import annotations

import json

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import (
    ALERTS_CSV,
    DATA_DIR,
    DRIFT_CSV,
    FEATURES_CSV,
    FIGURES_DIR,
    REPORTS_DIR,
    SQL_DIR,
    WAREHOUSE_DB,
)
from src.drift import build_drift_report
from src.generate_data import save_tables
from src.impact import evaluate_policy_impact
from src.scoring import fit_and_score


plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#cbd5e1",
        "axes.grid": True,
        "grid.color": "#e2e8f0",
        "grid.linewidth": 0.7,
        "font.size": 10,
    }
)


def _save_figures(kpi_df: pd.DataFrame, drift_df: pd.DataFrame, impact_df: pd.DataFrame, scored_df: pd.DataFrame) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Weekly chargeback rate & decline rate trend (shows drift from W13+)
    fig, ax1 = plt.subplots(figsize=(9.2, 4.6))
    ax1.plot(kpi_df["week_num"], kpi_df["cb_rate_bps"], "o-", color="#b91c1c", linewidth=2, label="Chargeback Rate (bps)")
    ax1.axvspan(12.5, 16.5, color="#fef3c7", alpha=0.55, label="Injected Drift Window (W13-W16)")
    ax1.set_xlabel("Week Number")
    ax1.set_ylabel("Chargeback Rate (bps)", color="#b91c1c")
    ax2 = ax1.twinx()
    ax2.plot(kpi_df["week_num"], kpi_df["decline_rate_pct"], "s--", color="#1d4ed8", linewidth=1.6, label="Decline Rate (%)")
    ax2.set_ylabel("Decline Rate (%)", color="#1d4ed8")
    ax1.set_title("Weekly Portfolio Chargeback Rate (bps) & Payment Decline Rate (%)")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "weekly_risk_trend.png", dpi=150)
    plt.close(fig)

    # 2. PSI feature drift monitor
    d_ord = drift_df.sort_values("psi", ascending=True)
    bar_colors = ["#b91c1c" if p >= 0.25 else ("#d97706" if p >= 0.10 else "#15803d") for p in d_ord["psi"]]
    fig, ax = plt.subplots(figsize=(8.6, 4.5))
    ax.barh(d_ord["feature"], d_ord["psi"], color=bar_colors, alpha=0.9)
    ax.axvline(0.10, color="#d97706", linestyle="--", linewidth=1.2, label="Monitor (0.10)")
    ax.axvline(0.25, color="#b91c1c", linestyle="--", linewidth=1.2, label="Alert (0.25)")
    ax.set_title("Feature & Score Drift: Baseline (W01-W08) vs. Monitor (W13-W16)")
    ax.set_xlabel("Population Stability Index (PSI)")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "psi_drift_monitor.png", dpi=150)
    plt.close(fig)

    # 3. Rule-only vs Hybrid business impact
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.3))
    labels = ["Rule-Only", "Hybrid (Rules + ML)"]
    ax1.bar(labels, impact_df["precision_pct"], color=["#64748b", "#0f766e"], width=0.55)
    ax1.set_title("Hold/Freeze Precision (%) — W09 to W16")
    ax1.set_ylabel("Precision (%)")

    x = [0, 1]
    w = 0.34
    ax2.bar([i - w / 2 for i in x], impact_df["loss_prevented_lakh"], w, color="#15803d", label="Loss Prevented (Lakh)")
    ax2.bar([i + w / 2 for i in x], impact_df["fp_friction_cost_lakh"], w, color="#b91c1c", label="FP Friction Cost (Lakh)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_title("Estimated Value vs. False-Positive Cost (INR Lakh)")
    ax2.set_ylabel("INR Lakh")
    ax2.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "policy_impact_comparison.png", dpi=150)
    plt.close(fig)

    # 4. Score distribution shift (normal vs bust-out in W09..W16)
    oot = scored_df[scored_df["week_num"] >= 9]
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    for arch, color in [("normal", "#0f766e"), ("friendly_fraud", "#d97706"), ("bust_out", "#b91c1c")]:
        vals = oot[oot["risk_archetype"] == arch]["hybrid_score"]
        ax.hist(vals, bins=22, alpha=0.55, color=color, label=f"{arch} (n={len(vals)})", density=True)
    ax.axvline(50, color="#1e293b", linestyle="--", linewidth=1.2, label="Hold Threshold (50)")
    ax.axvline(75, color="#7f1d1d", linestyle=":", linewidth=1.2, label="Freeze Threshold (75)")
    ax.set_title("Hybrid Risk Score Separation (W09-W16 Out-of-Time)")
    ax.set_xlabel("Hybrid Risk Score (0-100)")
    ax.set_ylabel("Density")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "risk_score_separation.png", dpi=150)
    plt.close(fig)


def run_pipeline() -> dict:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    required = ["merchants", "orders", "payments", "refunds", "chargebacks"]
    if not all((DATA_DIR / f"{t}.csv").exists() for t in required):
        tables = save_tables()
    else:
        tables = {t: pd.read_csv(DATA_DIR / f"{t}.csv") for t in required}

    # Build multi-table DuckDB feature store
    con = duckdb.connect(str(WAREHOUSE_DB))
    for name, df in tables.items():
        con.register(f"{name}_view", df)
        con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM {name}_view")

    features_df = con.execute((SQL_DIR / "build_features.sql").read_text(encoding="utf-8")).fetchdf()
    con.register("mf_view", features_df)
    con.execute("CREATE OR REPLACE TABLE merchant_features AS SELECT * FROM mf_view")
    kpi_df = con.execute((SQL_DIR / "ops_kpis.sql").read_text(encoding="utf-8")).fetchdf()
    con.close()

    # Score merchants & monitor drift
    scored_df = fit_and_score(features_df)
    drift_df = build_drift_report(scored_df)

    # Policy impact comparison (W09..W16 out-of-time)
    rule_impact = evaluate_policy_impact(scored_df, "rule_only_tier")
    hybrid_impact = evaluate_policy_impact(scored_df, "hybrid_tier")
    impact_df = pd.DataFrame([rule_impact, hybrid_impact])

    # Active latest-week alert queue
    latest_wk = int(scored_df["week_num"].max())
    alerts_df = (
        scored_df[(scored_df["week_num"] == latest_wk) & (scored_df["hybrid_tier"] != "Low")]
        .sort_values("hybrid_score", ascending=False)
        .reset_index(drop=True)
    )

    # Persist outputs
    scored_df.to_csv(FEATURES_CSV, index=False)
    alerts_df.to_csv(ALERTS_CSV, index=False)
    drift_df.to_csv(DRIFT_CSV, index=False)

    kpi_df.to_csv(REPORTS_DIR / "weekly_kpis.csv", index=False)
    drift_df.to_csv(REPORTS_DIR / "drift_report.csv", index=False)
    impact_df.to_csv(REPORTS_DIR / "policy_impact.csv", index=False)
    alerts_df.head(40).to_csv(REPORTS_DIR / "latest_alert_queue.csv", index=False)

    _save_figures(kpi_df, drift_df, impact_df, scored_df)

    metrics = {
        "merchants": int(len(tables["merchants"])),
        "orders": int(len(tables["orders"])),
        "payments": int(len(tables["payments"])),
        "refunds": int(len(tables["refunds"])),
        "chargebacks": int(len(tables["chargebacks"])),
        "merchant_week_rows": int(len(scored_df)),
        "latest_week": latest_wk,
        "latest_week_alerts": int(len(alerts_df)),
        "latest_week_tier_counts": alerts_df["hybrid_tier"].value_counts().to_dict(),
        "drift_alerts_count": int((drift_df["status"] == "Alert (Retrain/Investigate)").sum()),
        "drift_monitor_count": int((drift_df["status"] == "Monitor").sum()),
        "rule_only_impact": rule_impact,
        "hybrid_impact": hybrid_impact,
    }
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    summary = run_pipeline()
    print(json.dumps(summary, indent=2))
