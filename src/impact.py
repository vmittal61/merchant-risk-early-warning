"""Business impact evaluator: Loss Prevented vs. False-Positive GMV Blocked."""

from __future__ import annotations

import pandas as pd


ACTION_TIERS = {"Freeze", "Hold Payout"}


def evaluate_policy_impact(
    scored_df: pd.DataFrame,
    tier_col: str,
    eval_week_min: int = 9,
    loss_recovery_factor: float = 0.75,
    margin_cost_on_blocked_gmv: float = 0.025,
) -> dict[str, float | int | str]:
    """Compare actioned merchant-weeks on out-of-time weeks (W09..W16).

    - Loss prevented: recovery_factor * net_cb_loss_inr on true risky merchant-weeks flagged.
    - False-positive cost: blocked GMV * platform take-rate / friction margin on normal merchants flagged.
    """
    sub = scored_df[scored_df["week_num"] >= eval_week_min].copy()
    flagged = sub[sub[tier_col].isin(ACTION_TIERS)]
    true_risky = flagged[flagged["risk_archetype"] != "normal"]
    false_pos = flagged[flagged["risk_archetype"] == "normal"]

    total_risky_rows = int((sub["risk_archetype"] != "normal").sum())
    loss_prevented = float(true_risky["net_cb_loss_inr"].sum() * loss_recovery_factor)
    blocked_fp_gmv = float(false_pos["gmv_inr"].sum())
    fp_margin_cost = blocked_fp_gmv * margin_cost_on_blocked_gmv

    precision = len(true_risky) / len(flagged) if len(flagged) > 0 else 0.0
    recall = len(true_risky) / total_risky_rows if total_risky_rows > 0 else 0.0

    return {
        "policy": tier_col,
        "flagged_merchant_weeks": int(len(flagged)),
        "true_positive_flags": int(len(true_risky)),
        "false_positive_flags": int(len(false_pos)),
        "precision_pct": round(100.0 * precision, 2),
        "recall_pct": round(100.0 * recall, 2),
        "loss_prevented_lakh": round(loss_prevented / 1e5, 2),
        "fp_blocked_gmv_lakh": round(blocked_fp_gmv / 1e5, 2),
        "fp_friction_cost_lakh": round(fp_margin_cost / 1e5, 2),
        "net_benefit_lakh": round((loss_prevented - fp_margin_cost) / 1e5, 2),
    }
