import numpy as np

from src.drift import calculate_psi, classify_drift
from src.generate_data import generate_tables
from src.impact import evaluate_policy_impact
from src.scoring import evaluate_policy_rules, fit_and_score, rule_only_tier


def test_relational_integrity():
    tables = generate_tables(n_merchants=40, seed=7)
    m_ids = set(tables["merchants"]["merchant_id"])
    o_ids = set(tables["orders"]["order_id"])
    p_ids = set(tables["payments"]["payment_id"])

    assert set(tables["orders"]["merchant_id"]).issubset(m_ids)
    assert set(tables["payments"]["order_id"]).issubset(o_ids)
    assert set(tables["refunds"]["payment_id"]).issubset(p_ids)
    assert set(tables["chargebacks"]["payment_id"]).issubset(p_ids)
    assert (tables["orders"]["order_amount_inr"] > 0).all()


def test_psi_stable_and_alert():
    rng = np.random.default_rng(1)
    base = rng.normal(2500, 400, size=2000)
    same = rng.normal(2500, 400, size=2000)
    shifted = rng.normal(3500, 600, size=2000)

    psi_same = calculate_psi(base, same)
    psi_shift = calculate_psi(base, shifted)

    assert psi_same < 0.05
    assert psi_shift > 0.25
    assert classify_drift(psi_same, 0.50) == "Stable"
    assert classify_drift(psi_shift, 0.0001) == "Alert (Retrain/Investigate)"


def test_policy_rules_and_tiering():
    import pandas as pd

    row = pd.Series(
        {
            "cb_rate_bps": 240.0,
            "cb_cnt": 3,
            "refund_rate_pct": 16.0,
            "peer_cb_ratio": 4.2,
            "ticket_jump_ratio": 1.9,
            "decline_rate_pct": 22.0,
        }
    )
    codes = evaluate_policy_rules(row)
    assert "CB_RATE_GT_200BPS" in codes
    assert "REFUND_SURGE" in codes
    assert "SPIKE_VS_PEER_3X" in codes
    assert rule_only_tier(codes) == "Freeze"


def test_scoring_and_impact_pipeline():
    import duckdb
    from src.config import SQL_DIR

    tables = generate_tables(n_merchants=60, seed=19)
    con = duckdb.connect(":memory:")
    for name, df in tables.items():
        con.register(name, df)
    features = con.execute((SQL_DIR / "build_features.sql").read_text(encoding="utf-8")).fetchdf()
    con.close()

    scored = fit_and_score(features)
    assert scored["hybrid_score"].between(0.0, 100.0).all()
    assert set(scored["hybrid_tier"].unique()).issubset({"Low", "Monitor", "Hold Payout", "Freeze"})

    imp = evaluate_policy_impact(scored, "hybrid_tier")
    assert np.isclose(
        imp["net_benefit_lakh"],
        round(imp["loss_prevented_lakh"] - imp["fp_friction_cost_lakh"], 2),
        atol=0.02,
    )
