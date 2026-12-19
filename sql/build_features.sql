-- Multi-table DuckDB feature store joining merchants, orders, payments, refunds, and chargebacks.
-- Computes weekly merchant KPIs, rolling 4-week metrics, AOV jump ratios, and category-peer CB ratios.

WITH pay_agg AS (
    SELECT
        o.merchant_id,
        o.week_num,
        COUNT(*) AS order_cnt,
        COUNT(*) FILTER (WHERE p.payment_status = 'CAPTURED') AS captured_cnt,
        COUNT(*) FILTER (WHERE p.payment_status = 'DECLINED') AS declined_cnt,
        COALESCE(SUM(p.captured_amount_inr), 0.0) AS gmv_inr,
        COALESCE(AVG(p.captured_amount_inr) FILTER (WHERE p.payment_status = 'CAPTURED'), 0.0) AS avg_ticket_inr,
        COUNT(*) FILTER (WHERE p.payment_method = 'Card') AS card_cnt,
        COUNT(*) FILTER (WHERE p.payment_method = 'UPI') AS upi_cnt
    FROM orders o
    LEFT JOIN payments p ON o.order_id = p.order_id
    GROUP BY o.merchant_id, o.week_num
),
ref_agg AS (
    SELECT
        merchant_id,
        week_num,
        COUNT(*) AS refund_cnt,
        COALESCE(SUM(refund_amount_inr), 0.0) AS refund_inr
    FROM refunds
    GROUP BY merchant_id, week_num
),
cb_agg AS (
    SELECT
        merchant_id,
        week_num,
        COUNT(*) AS cb_cnt,
        COALESCE(SUM(chargeback_amount_inr), 0.0) AS cb_inr,
        COALESCE(SUM(chargeback_amount_inr) FILTER (WHERE dispute_won = 0), 0.0) AS net_cb_loss_inr,
        COALESCE(AVG(dispute_won), 0.0) AS dispute_win_rate,
        COALESCE(AVG(days_to_chargeback), 0.0) AS avg_days_to_cb
    FROM chargebacks
    GROUP BY merchant_id, week_num
),
base AS (
    SELECT
        m.merchant_id,
        m.category,
        m.city_tier,
        m.onboarding_age_days,
        m.settlement_cycle_days,
        m.risk_archetype,
        pa.week_num,
        pa.order_cnt,
        pa.captured_cnt,
        pa.declined_cnt,
        ROUND(pa.gmv_inr, 2) AS gmv_inr,
        ROUND(pa.avg_ticket_inr, 2) AS avg_ticket_inr,
        ROUND(100.0 * pa.declined_cnt / NULLIF(pa.order_cnt, 0), 2) AS decline_rate_pct,
        ROUND(100.0 * pa.card_cnt / NULLIF(pa.order_cnt, 0), 2) AS card_share_pct,
        ROUND(100.0 * pa.upi_cnt / NULLIF(pa.order_cnt, 0), 2) AS upi_share_pct,
        COALESCE(ra.refund_cnt, 0) AS refund_cnt,
        ROUND(COALESCE(ra.refund_inr, 0.0), 2) AS refund_inr,
        ROUND(100.0 * COALESCE(ra.refund_cnt, 0) / NULLIF(pa.captured_cnt, 0), 2) AS refund_rate_pct,
        COALESCE(ca.cb_cnt, 0) AS cb_cnt,
        ROUND(COALESCE(ca.cb_inr, 0.0), 2) AS cb_inr,
        ROUND(COALESCE(ca.net_cb_loss_inr, 0.0), 2) AS net_cb_loss_inr,
        ROUND(10000.0 * COALESCE(ca.cb_cnt, 0) / NULLIF(pa.captured_cnt, 0), 2) AS cb_rate_bps,
        ROUND(COALESCE(ca.dispute_win_rate, 0.0), 3) AS dispute_win_rate,
        ROUND(COALESCE(ca.avg_days_to_cb, 0.0), 2) AS avg_days_to_cb
    FROM pay_agg pa
    JOIN merchants m ON pa.merchant_id = m.merchant_id
    LEFT JOIN ref_agg ra ON pa.merchant_id = ra.merchant_id AND pa.week_num = ra.week_num
    LEFT JOIN cb_agg ca ON pa.merchant_id = ca.merchant_id AND pa.week_num = ca.week_num
),
enriched AS (
    SELECT
        b.*,
        -- Rolling prior-4-week merchant baseline AOV (strictly lagged to avoid leakage)
        AVG(b.avg_ticket_inr) OVER (
            PARTITION BY b.merchant_id ORDER BY b.week_num
            ROWS BETWEEN 4 PRECEDING AND 1 PRECEDING
        ) AS prior_4w_aov,
        -- Rolling 2-week chargeback rate for smoother velocity signal
        AVG(b.cb_rate_bps) OVER (
            PARTITION BY b.merchant_id ORDER BY b.week_num
            ROWS BETWEEN 1 PRECEDING AND CURRENT ROW
        ) AS rolling_2w_cb_bps,
        -- Category peer average chargeback rate for the same week
        AVG(b.cb_rate_bps) OVER (
            PARTITION BY b.category, b.week_num
        ) AS peer_avg_cb_bps
    FROM base b
)
SELECT
    merchant_id,
    category,
    city_tier,
    onboarding_age_days,
    settlement_cycle_days,
    risk_archetype,
    week_num,
    order_cnt,
    captured_cnt,
    declined_cnt,
    gmv_inr,
    avg_ticket_inr,
    decline_rate_pct,
    card_share_pct,
    upi_share_pct,
    refund_cnt,
    refund_inr,
    refund_rate_pct,
    cb_cnt,
    cb_inr,
    net_cb_loss_inr,
    cb_rate_bps,
    ROUND(rolling_2w_cb_bps, 2) AS rolling_2w_cb_bps,
    dispute_win_rate,
    avg_days_to_cb,
    ROUND(avg_ticket_inr / NULLIF(prior_4w_aov, 0), 3) AS ticket_jump_ratio,
    ROUND(cb_rate_bps / NULLIF(peer_avg_cb_bps, 0), 3) AS peer_cb_ratio,
    ROUND(gmv_inr * (settlement_cycle_days / 7.0), 2) AS settlement_exposure_inr
FROM enriched
ORDER BY merchant_id, week_num;
