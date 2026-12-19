# Merchant Risk & Drift-Monitored Early-Warning System

A multi-table SQL + Python risk operations system modeling how payment platforms (Razorpay, Stripe, Amazon Pay) detect **sudden bust-out merchants, chronic high-refund/chargeback accounts, and silent feature/score drift** before payout losses escalate.

> **Data note:** The 5-table relational dataset (`220` merchants, `83,503` orders, `83,503` payments, `5,459` refunds, `544` chargebacks across 16 weeks) is **synthetically generated** (`src/generate_data.py`, `SEED = 42`). It deliberately injects bust-out merchants (clean in `W01–W08`, sharp spike in `W09–W16`), chronic friendly-fraud accounts, and a macro behavior/payment-mix drift in `W13–W16`.

## Highlights

- **5-table DuckDB SQL feature store (`sql/build_features.sql`):** Joins `merchants`, `orders`, `payments`, `refunds`, and `chargebacks` with `FILTER (WHERE ...)`, strictly lagged prior-4-week AOV jump ratios, rolling 2-week chargeback velocity, category-peer CB ratios, and net settlement exposure.
- **Strict temporal split (no leakage):** `IsolationForest` and `LogisticRegression` are trained only on baseline weeks `W01–W08` and evaluated on out-of-time weeks `W09–W16`.
- **Hybrid policy engine (`src/scoring.py`):** Combines deterministic policy reason codes (`CB_RATE_GT_200BPS`, `SPIKE_VS_PEER_3X`, `HIGH_TICKET_JUMP`, `REFUND_SURGE`, `DECLINE_RATE_SPIKE`) with anomaly and ML risk scores to assign tiers (`Low`, `Monitor`, `Hold Payout`, `Freeze`) and Ops SLA turnaround hours (`72h`, `24h`, `8h`, `2h`).
- **Production drift monitor (`src/drift.py`):** Tracks **Population Stability Index (PSI)** and **two-sample KS tests** comparing `W01–W08` vs. `W13–W16`.
- **Business impact evaluation (`src/impact.py`):** Quantifies **Estimated Loss Prevented** vs. **False-Positive GMV Blocked / Friction Cost** (`2.5%` take-rate proxy) between Rule-Only and Hybrid policies.
- **Interactive Ops Triage Dashboard (`app.py`):** Streamlit + Plotly app with Portfolio Overview, Filterable Alert Queue, Merchant Drill-Down timeline, Drift Monitor, and Policy Impact tabs.

## Key Results

### Drift Monitor: Baseline (`W01–W08`) vs. Monitor (`W13–W16`)

| Feature | Baseline Mean | Monitor Mean | Shift % | PSI | KS Stat | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `upi_share_pct` | 58.19 | 39.97 | -31.32% | 2.5063 | 0.6256 | Alert (Retrain/Investigate) |
| `card_share_pct` | 21.68 | 37.97 | +75.12% | 2.2506 | 0.6097 | Alert (Retrain/Investigate) |
| `avg_ticket_inr` | 5,410.12 | 7,365.74 | +36.15% | 1.4512 | 0.2540 | Alert (Retrain/Investigate) |
| `decline_rate_pct` | 5.55 | 12.42 | +123.84% | 1.0324 | 0.4290 | Alert (Retrain/Investigate) |
| `hybrid_score` | 24.99 | 35.03 | +40.15% | 0.8758 | 0.3903 | Alert (Retrain/Investigate) |
| `refund_rate_pct` | 6.96 | 7.62 | +9.51% | 0.0143 | 0.0557 | Stable |
| `cb_rate_bps` | 49.28 | 99.89 | +102.72% | 0.0074 | 0.0511 | Stable* |

*\*Good real-world monitoring takeaway:* `cb_rate_bps` doubled in mean (`49.28 → 99.89 bps`) while quantile-binned PSI stayed near `0` because most merchant-weeks have `0` chargebacks. In production, PSI should always be paired with mean/tail monitoring for sparse event rates.

### Rule-Only vs. Hybrid Policy (`W09–W16` Out-of-Time)

| Policy | Flags | True Pos | False Pos | Precision % | Recall % | Loss Prevented (Lakh) | FP Blocked GMV (Lakh) | FP Friction Cost (Lakh) | Net Benefit (Lakh) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Rule-Only | 281 | 127 | 154 | 45.20% | 58.80% | 14.86 | 215.54 | 5.39 | **9.48** |
| Hybrid (Rules + ML) | 328 | 156 | 172 | **47.56%** | **72.22%** | 14.86 | 242.50 | 6.06 | 8.80 |

Hybrid improves both **precision** (`+2.4 pp`) and **recall** (`+13.4 pp`, catching `29` extra risky merchant-weeks), while illustrating the exact operational cost of score drift: the W13–W16 payment-mix/decline shift pushed `hybrid_score` up `+40.15%`, inflating false-positive holds (`₹6.06 L` vs. `₹5.39 L` friction cost) until the threshold is recalibrated—demonstrating why drift alerts must feed directly back into policy governance.

Latest week (`W16`) alert queue: **`91` alerts** (`23` Freeze, `13` Hold Payout, `55` Monitor).

## Visual Outputs

![Weekly Portfolio Chargeback & Decline Trend](reports/figures/weekly_risk_trend.png)
![PSI Feature Drift Monitor](reports/figures/psi_drift_monitor.png)
![Rule-Only vs Hybrid Policy Impact](reports/figures/policy_impact_comparison.png)
![Hybrid Risk Score Separation](reports/figures/risk_score_separation.png)

## Repository Structure

```text
merchant-risk-early-warning/
├── .github/workflows/ci.yml
├── requirements.txt
├── app.py                         # Streamlit + Plotly Risk Ops triage dashboard
├── sql/
│   ├── build_features.sql         # 5-table DuckDB SQL feature store
│   └── ops_kpis.sql               # Weekly portfolio KPIs
├── src/
│   ├── config.py                  # Policy rules, drift thresholds, Ops SLAs
│   ├── generate_data.py           # 5-table relational synthetic data generator
│   ├── scoring.py                 # Policy codes, Isolation Forest, LogReg score
│   ├── drift.py                   # PSI & two-sample KS drift monitoring
│   ├── impact.py                  # Loss prevented vs. false-positive GMV cost
│   └── pipeline.py                # End-to-end orchestration & plots
├── tests/
│   └── test_merchant_risk.py      # Integrity, PSI, rules, scoring & impact tests
└── reports/
    ├── figures/                   # Generated plots embedded above
    └── *.csv / metrics.json
```

## Quickstart

```bash
pip install -r requirements.txt
python -m src.pipeline
pytest -v
streamlit run app.py
```
