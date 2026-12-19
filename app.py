"""Streamlit Risk Ops Triage & Drift-Monitoring Dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import ALERTS_CSV, DRIFT_CSV, FEATURES_CSV, REPORTS_DIR
from src.pipeline import run_pipeline


st.set_page_config(page_title="Merchant Risk Early-Warning", layout="wide")
st.title("Merchant Risk & Drift-Monitored Early-Warning System")
st.caption("DuckDB 5-table SQL feature store · Hybrid policy rules + Isolation Forest + calibrated risk score · PSI / KS drift monitor")


@st.cache_data
def load_artifacts() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not FEATURES_CSV.exists() or not DRIFT_CSV.exists():
        run_pipeline()
    scored = pd.read_csv(FEATURES_CSV)
    alerts = pd.read_csv(ALERTS_CSV)
    drift = pd.read_csv(DRIFT_CSV)
    kpis = pd.read_csv(REPORTS_DIR / "weekly_kpis.csv")
    impact = pd.read_csv(REPORTS_DIR / "policy_impact.csv")
    return scored, alerts, drift, kpis, impact


scored_df, alerts_df, drift_df, kpi_df, impact_df = load_artifacts()

tab_overview, tab_queue, tab_merchant, tab_drift, tab_impact = st.tabs(
    ["Portfolio Overview", "Alert Queue", "Merchant Drill-Down", "Drift Monitor (PSI/KS)", "Business Impact"]
)

with tab_overview:
    latest = kpi_df.iloc[-1]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Active Merchants (W16)", int(latest["active_merchants"]))
    c2.metric("W16 Chargeback Rate", f"{latest['cb_rate_bps']:.1f} bps")
    c3.metric("W16 Decline Rate", f"{latest['decline_rate_pct']:.2f}%")
    c4.metric("Active Risk Alerts", len(alerts_df))

    fig = px.line(
        kpi_df,
        x="week_num",
        y=["cb_rate_bps", "refund_rate_pct", "decline_rate_pct"],
        markers=True,
        title="Weekly Portfolio Chargeback (bps), Refund (%) & Decline (%) Trends",
    )
    st.plotly_chart(fig, use_container_width=True)

with tab_queue:
    tier_filter = st.multiselect(
        "Filter Tier",
        options=["Freeze", "Hold Payout", "Monitor"],
        default=["Freeze", "Hold Payout", "Monitor"],
    )
    q = alerts_df[alerts_df["hybrid_tier"].isin(tier_filter)]
    cols = [
        "merchant_id",
        "category",
        "hybrid_tier",
        "sla_hours",
        "hybrid_score",
        "cb_rate_bps",
        "refund_rate_pct",
        "decline_rate_pct",
        "trigger_codes",
        "settlement_exposure_inr",
    ]
    st.dataframe(q[cols], use_container_width=True, hide_index=True)

with tab_merchant:
    m_list = sorted(scored_df["merchant_id"].unique())
    default_m = alerts_df.iloc[0]["merchant_id"] if len(alerts_df) else m_list[0]
    sel = st.selectbox("Select Merchant", m_list, index=m_list.index(default_m))
    sub = scored_df[scored_df["merchant_id"] == sel].sort_values("week_num")
    st.write(f"**Category:** {sub.iloc[0]['category']} | **City Tier:** {sub.iloc[0]['city_tier']} | **Latest Tier:** {sub.iloc[-1]['hybrid_tier']} (Score `{sub.iloc[-1]['hybrid_score']}`)")
    fig_m = px.line(
        sub,
        x="week_num",
        y=["hybrid_score", "cb_rate_bps", "refund_rate_pct"],
        markers=True,
        title=f"{sel} Weekly Risk Trajectory",
    )
    st.plotly_chart(fig_m, use_container_width=True)
    st.dataframe(
        sub[["week_num", "order_cnt", "gmv_inr", "cb_rate_bps", "refund_rate_pct", "decline_rate_pct", "hybrid_score", "hybrid_tier", "trigger_codes"]],
        use_container_width=True,
        hide_index=True,
    )

with tab_drift:
    fig_d = px.bar(
        drift_df.sort_values("psi"),
        x="psi",
        y="feature",
        orientation="h",
        color="status",
        title="PSI Drift: Baseline (W01-W08) vs. Monitoring Window (W13-W16)",
    )
    fig_d.add_vline(x=0.10, line_dash="dash", line_color="orange")
    fig_d.add_vline(x=0.25, line_dash="dash", line_color="red")
    st.plotly_chart(fig_d, use_container_width=True)
    st.dataframe(drift_df, use_container_width=True, hide_index=True)

with tab_impact:
    st.subheader("Rule-Only vs. Hybrid Policy (W09-W16 Out-of-Time)")
    st.dataframe(impact_df, use_container_width=True, hide_index=True)
    fig_i = px.bar(
        impact_df,
        x="policy",
        y=["loss_prevented_lakh", "fp_friction_cost_lakh", "net_benefit_lakh"],
        barmode="group",
        title="Estimated Loss Prevented vs. False-Positive Friction Cost (INR Lakh)",
    )
    st.plotly_chart(fig_i, use_container_width=True)
