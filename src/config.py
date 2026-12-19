from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
SQL_DIR = ROOT_DIR / "sql"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

WAREHOUSE_DB = DATA_DIR / "merchant_risk.duckdb"
FEATURES_CSV = DATA_DIR / "merchant_features.csv"
ALERTS_CSV = DATA_DIR / "merchant_alerts.csv"
DRIFT_CSV = DATA_DIR / "drift_report.csv"

SEED = 42
N_MERCHANTS = 220
N_WEEKS = 16  # W01..W08 baseline/train, W09..W12 validation, W13..W16 drift/monitor

BASELINE_WEEKS = list(range(1, 9))
MONITOR_WEEKS = list(range(13, 17))

CATEGORIES = [
    "Electronics",
    "Fashion",
    "Travel",
    "Digital Goods",
    "SaaS",
    "Grocery",
    "Education",
]

PAYMENT_METHODS = ["UPI", "Card", "NetBanking", "Wallet"]

# Policy rule thresholds (basis points = 1/100 of 1%)
RULES = {
    "cb_rate_hold_bps": 100.0,       # >= 1.00% chargeback rate
    "cb_rate_freeze_bps": 200.0,     # >= 2.00% chargeback rate
    "refund_rate_pct": 14.0,         # >= 14% refund rate
    "peer_cb_ratio": 3.0,            # >= 3x category peer chargeback rate
    "ticket_jump_ratio": 1.65,       # >= 1.65x merchant historical AOV
    "decline_rate_pct": 18.0,        # >= 18% payment failure/decline rate
}

# PSI & KS drift thresholds
PSI_MONITOR = 0.10
PSI_ALERT = 0.25
KS_ALPHA = 0.01

# Ops SLA turnaround hours by assigned tier
SLA_HOURS = {
    "Freeze": 2,
    "Hold Payout": 8,
    "Monitor": 24,
    "Low": 72,
}
