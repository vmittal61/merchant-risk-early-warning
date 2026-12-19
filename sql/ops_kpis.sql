-- Weekly portfolio KPIs and relational integrity assertions.

SELECT
    week_num,
    COUNT(DISTINCT merchant_id) AS active_merchants,
    SUM(order_cnt) AS orders,
    ROUND(SUM(gmv_inr) / 1e5, 2) AS gmv_lakh,
    ROUND(100.0 * SUM(declined_cnt) / NULLIF(SUM(order_cnt), 0), 2) AS decline_rate_pct,
    ROUND(100.0 * SUM(refund_cnt) / NULLIF(SUM(captured_cnt), 0), 2) AS refund_rate_pct,
    SUM(cb_cnt) AS chargebacks,
    ROUND(10000.0 * SUM(cb_cnt) / NULLIF(SUM(captured_cnt), 0), 2) AS cb_rate_bps,
    ROUND(SUM(net_cb_loss_inr) / 1e5, 2) AS net_cb_loss_lakh
FROM merchant_features
GROUP BY week_num
ORDER BY week_num;
