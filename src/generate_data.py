"""Relational 5-table merchant payments, refund, and chargeback generator.

Tables written to data/:
  - merchants.csv
  - orders.csv
  - payments.csv
  - refunds.csv
  - chargebacks.csv

Deliberately injects:
  1. Sudden bust-out merchants (clean in W01..W08, sharp fraud/chargeback spike in W09..W16).
  2. Chronic high-refund / friendly-fraud merchants.
  3. Macro behavior & payment-mix drift in W13..W16 (higher ticket sizes,
     elevated decline rates, and shift from UPI toward Card) so PSI & KS drift
     monitors trigger real alerts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CATEGORIES, DATA_DIR, N_MERCHANTS, N_WEEKS, PAYMENT_METHODS, SEED


CATEGORY_PROFILES = {
    "Electronics": {"aov": 8500, "cb_base": 0.0042, "refund_base": 0.055},
    "Fashion": {"aov": 2400, "cb_base": 0.0032, "refund_base": 0.095},
    "Travel": {"aov": 11500, "cb_base": 0.0055, "refund_base": 0.080},
    "Digital Goods": {"aov": 1200, "cb_base": 0.0075, "refund_base": 0.070},
    "SaaS": {"aov": 5200, "cb_base": 0.0035, "refund_base": 0.045},
    "Grocery": {"aov": 1100, "cb_base": 0.0014, "refund_base": 0.032},
    "Education": {"aov": 6800, "cb_base": 0.0038, "refund_base": 0.060},
}


def generate_tables(n_merchants: int = N_MERCHANTS, seed: int = SEED) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)

    # Assign merchant archetypes
    archetypes = rng.choice(
        ["normal", "bust_out", "friendly_fraud"],
        size=n_merchants,
        p=[0.84, 0.09, 0.07],
    )
    cats = rng.choice(CATEGORIES, size=n_merchants)
    city_tiers = rng.choice(["Tier 1", "Tier 2", "Tier 3"], size=n_merchants, p=[0.48, 0.34, 0.18])
    onboard_age_days = rng.integers(45, 900, size=n_merchants)
    settlement_cycle_days = rng.choice([1, 2, 3], size=n_merchants, p=[0.50, 0.35, 0.15])

    merchants = pd.DataFrame(
        {
            "merchant_id": [f"M{1001 + i}" for i in range(n_merchants)],
            "category": cats,
            "city_tier": city_tiers,
            "onboarding_age_days": onboard_age_days,
            "settlement_cycle_days": settlement_cycle_days,
            "risk_archetype": archetypes,  # ground-truth tag used ONLY for evaluation
        }
    )

    orders_rows = []
    payments_rows = []
    refunds_rows = []
    cb_rows = []

    order_seq = 1
    pay_seq = 1
    ref_seq = 1
    cb_seq = 1

    start_date = pd.Timestamp("2026-08-24")

    for _, m in merchants.iterrows():
        mid = m["merchant_id"]
        cat = m["category"]
        arch = m["risk_archetype"]
        prof = CATEGORY_PROFILES[cat]
        weekly_orders_base = int(rng.integers(14, 34))

        for wk in range(1, N_WEEKS + 1):
            wk_start = start_date + pd.Timedelta(days=(wk - 1) * 7)
            is_drift_period = wk >= 13
            is_stress_window = wk >= 9

            n_ord = max(6, int(rng.poisson(weekly_orders_base)))
            # Ticket size & decline shifts in W13..W16 for real drift detection
            ticket_mult = 1.28 if is_drift_period else 1.0
            decline_prob = 0.115 if is_drift_period else 0.055
            pay_probs = [0.40, 0.38, 0.12, 0.10] if is_drift_period else [0.58, 0.22, 0.12, 0.08]

            cb_prob = prof["cb_base"]
            refund_prob = prof["refund_base"]

            if arch == "bust_out" and is_stress_window:
                # Start spiking from week 9 or 10 depending on merchant hash
                spike_start = 9 if (int(mid[1:]) % 2 == 0) else 11
                if wk >= spike_start:
                    ticket_mult *= 1.85
                    cb_prob = min(0.18, cb_prob * 11.0 + 0.032)
                    decline_prob = min(0.35, decline_prob + 0.14)
                    refund_prob = min(0.28, refund_prob * 1.9)
            elif arch == "friendly_fraud":
                cb_prob = min(0.06, cb_prob * 3.8 + 0.008)
                refund_prob = min(0.32, refund_prob * 2.5 + 0.06)

            for _ in range(n_ord):
                oid = f"ORD{order_seq:07d}"
                order_seq += 1
                day_offset = int(rng.integers(0, 7))
                ord_date = wk_start + pd.Timedelta(days=day_offset)

                amt = float(np.clip(rng.lognormal(np.log(prof["aov"] * ticket_mult), 0.42), 150.0, 250000.0))
                amt = round(amt, 2)
                orders_rows.append(
                    {
                        "order_id": oid,
                        "merchant_id": mid,
                        "week_num": wk,
                        "order_date": ord_date.strftime("%Y-%m-%d"),
                        "order_amount_inr": amt,
                    }
                )

                pid = f"PAY{pay_seq:07d}"
                pay_seq += 1
                method = str(rng.choice(PAYMENT_METHODS, p=pay_probs))
                declined = rng.random() < decline_prob
                payments_rows.append(
                    {
                        "payment_id": pid,
                        "order_id": oid,
                        "merchant_id": mid,
                        "week_num": wk,
                        "payment_method": method,
                        "payment_status": "DECLINED" if declined else "CAPTURED",
                        "captured_amount_inr": 0.0 if declined else amt,
                    }
                )

                if declined:
                    continue

                # Refund event
                if rng.random() < refund_prob:
                    rid = f"REF{ref_seq:07d}"
                    ref_seq += 1
                    ref_frac = float(rng.choice([0.5, 1.0], p=[0.25, 0.75]))
                    refunds_rows.append(
                        {
                            "refund_id": rid,
                            "payment_id": pid,
                            "order_id": oid,
                            "merchant_id": mid,
                            "week_num": wk,
                            "refund_amount_inr": round(amt * ref_frac, 2),
                            "refund_reason": str(
                                rng.choice(["Item Not Received", "Quality Issue", "Customer Cancelled", "Duplicate"])
                            ),
                        }
                    )

                # Chargeback event (separate from refund, rare double-hit allowed)
                if rng.random() < cb_prob:
                    cbid = f"CB{cb_seq:07d}"
                    cb_seq += 1
                    lag_days = int(rng.integers(3, 22))
                    won = int(rng.random() < (0.18 if arch == "bust_out" else 0.42))
                    cb_rows.append(
                        {
                            "chargeback_id": cbid,
                            "payment_id": pid,
                            "order_id": oid,
                            "merchant_id": mid,
                            "week_num": wk,
                            "dispute_date": (ord_date + pd.Timedelta(days=lag_days)).strftime("%Y-%m-%d"),
                            "days_to_chargeback": lag_days,
                            "chargeback_amount_inr": amt,
                            "dispute_won": won,
                            "reason_code": str(
                                rng.choice(["FRAUD_CNP", "SERVICE_NOT_RENDERED", "UNAUTHORIZED", "PRODUCT_DEFECT"], p=[0.42, 0.25, 0.20, 0.13])
                            ),
                        }
                    )

    return {
        "merchants": merchants,
        "orders": pd.DataFrame(orders_rows),
        "payments": pd.DataFrame(payments_rows),
        "refunds": pd.DataFrame(refunds_rows),
        "chargebacks": pd.DataFrame(cb_rows),
    }


def save_tables() -> dict[str, pd.DataFrame]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tables = generate_tables()
    for name, df in tables.items():
        df.to_csv(DATA_DIR / f"{name}.csv", index=False)
    return tables


if __name__ == "__main__":
    tbls = save_tables()
    for name, df in tbls.items():
        print(f"{name}: {len(df):,} rows")
