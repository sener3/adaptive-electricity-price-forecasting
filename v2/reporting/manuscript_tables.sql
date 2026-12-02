-- Forecasting Agent Adaptation V2, June–August 2026.
-- Run one numbered SELECT per Word table. Tables 2B and 3D require v2 analyze.
-- Before Tables 4A–4B, run the staging SQL from v2.reporting.prepare_table4
-- in the same connection. Every statement in this file is a SELECT.

-- Table 1. Candidate configurations for hourly and residual models.
WITH candidates AS (
    SELECT model.prefix || entry.position::text AS candidate,
           e.configuration -> 'candidate_base_params' || (entry.spec -> 2) AS params,
           CASE entry.spec ->> 1
               WHEN 'uniform' THEN 'Uniform'
               WHEN 'recent' THEN 'Recency'
               WHEN 'recent_regime' THEN 'Recency and regime'
           END AS observation_weighting
    FROM forecasting_adaptation_v2.experiments AS e
    CROSS JOIN (VALUES ('hourly', 'H'), ('residual', 'R')) AS model(component, prefix)
    CROSS JOIN LATERAL jsonb_array_elements(
        e.configuration -> 'candidate_configurations' -> model.component
    ) WITH ORDINALITY AS entry(spec, position)
    WHERE e.backtest_id = 'forecasting_agent_adaptation_v2_summer_2026'
      AND e.selected_at IS NOT NULL
), cells AS (
    SELECT candidate, row_.*
    FROM candidates
    CROSS JOIN LATERAL (VALUES
        (1, 'Learning rate', params ->> 'learning_rate'),
        (2, 'Maximum leaves', params ->> 'num_leaves'),
        (3, 'Maximum depth', params ->> 'max_depth'),
        (4, 'Minimum observations per leaf', params ->> 'min_child_samples'),
        (5, 'L2 regularization', params ->> 'reg_lambda'),
        (6, 'Observation sampling fraction', params ->> 'subsample'),
        (7, 'Feature sampling fraction', params ->> 'colsample_bytree'),
        (8, 'Maximum bins', params ->> 'max_bin'),
        (9, 'Observation weighting', observation_weighting)
    ) AS row_(row_order, parameter, value)
)
SELECT parameter AS "Parameter",
       max(value) FILTER (WHERE candidate = 'H1') AS "Hourly H1",
       max(value) FILTER (WHERE candidate = 'H2') AS "Hourly H2",
       max(value) FILTER (WHERE candidate = 'H3') AS "Hourly H3",
       max(value) FILTER (WHERE candidate = 'R1') AS "Residual R1",
       max(value) FILTER (WHERE candidate = 'R2') AS "Residual R2",
       max(value) FILTER (WHERE candidate = 'R3') AS "Residual R3"
FROM cells
GROUP BY row_order, parameter
ORDER BY row_order;

-- Table 2A. MAE and RMSE across maintenance policies.
SELECT p.label AS "Maintenance policy",
       round((max(m.mae) FILTER (WHERE m.zone = 'DE_LU'))::numeric, 3) AS "DE_LU MAE",
       round((max(m.rmse) FILTER (WHERE m.zone = 'DE_LU'))::numeric, 3) AS "DE_LU RMSE",
       round((max(m.mae) FILTER (WHERE m.zone = 'RO'))::numeric, 3) AS "RO MAE",
       round((max(m.rmse) FILTER (WHERE m.zone = 'RO'))::numeric, 3) AS "RO RMSE",
       round((max(m.mae) FILTER (WHERE m.zone = 'ES'))::numeric, 3) AS "ES MAE",
       round((max(m.rmse) FILTER (WHERE m.zone = 'ES'))::numeric, 3) AS "ES RMSE"
FROM forecasting_adaptation_v2.metrics AS m
JOIN (VALUES
    (1, 'keep', 'Maintain configuration'),
    (2, 'always_aci', 'Daily ACI'),
    (3, 'always_hedge', 'Daily reweighting'),
    (4, 'weekly_hourly_refit', 'Refitting every 7 days'),
    (5, 'monthly_hourly_refit', 'Refitting every 30 days'),
    (6, 'rule_based', 'Rule-based adaptation'),
    (7, 'linucb_original', 'Mutually exclusive LinUCB'),
    (8, 'linucb_rolling_cp', 'Point selection with rolling CP'),
    (9, 'linucb_always_aci', 'Point selection with daily ACI'),
    (10, 'linucb_dual', 'Dual LinUCB')
) AS p(row_order, strategy, label) ON m.strategy = p.strategy
WHERE m.backtest_id = 'forecasting_agent_adaptation_v2_summer_2026'
  AND m.n_days = 92 AND m.n_observations = 8832
GROUP BY p.row_order, p.label
ORDER BY p.row_order;

-- Table 2B. Point selection with daily ACI versus maintain configuration.
-- For the monthly-refit MAE comparison discussed in the text, use baseline 'monthly_hourly_refit'.
SELECT c.zone AS "Market",
       round(c.mean_gain::numeric, 3) AS "MAE reduction",
       format('[%s, %s]', round(c.ci95_low::numeric, 3), round(c.ci95_high::numeric, 3))
           AS "95% confidence interval",
       c.holm_p_value AS "Holm-adjusted p-value"
FROM forecasting_adaptation_v2.comparisons AS c
WHERE c.backtest_id = 'forecasting_agent_adaptation_v2_summer_2026'
  AND c.candidate = 'linucb_always_aci' AND c.baseline = 'keep' AND c.metric = 'mae'
ORDER BY array_position(ARRAY['DE_LU', 'RO', 'ES'], c.zone);

-- Table 3A. Interval quality, adaptation time and reward for Germany-Luxembourg.
SELECT p.label AS "Maintenance policy",
       round((100 * m.empirical_coverage)::numeric, 2) AS "Coverage (%)",
       round(m.mean_interval_width::numeric, 3) AS "Mean width (EUR/MWh)",
       round(m.mean_interval_score::numeric, 3) AS "Mean IS (EUR/MWh)",
       round(m.cumulative_adaptation_seconds::numeric, 4) AS "Adaptation time (s)",
       round(m.mean_daily_reward::numeric, 4) AS "Mean daily reward"
FROM forecasting_adaptation_v2.metrics AS m
JOIN (VALUES
    (1, 'keep', 'Maintain configuration'),
    (2, 'always_aci', 'Daily ACI'),
    (3, 'always_hedge', 'Daily reweighting'),
    (4, 'weekly_hourly_refit', 'Refitting every 7 days'),
    (5, 'monthly_hourly_refit', 'Refitting every 30 days'),
    (6, 'rule_based', 'Rule-based adaptation'),
    (7, 'linucb_original', 'Mutually exclusive LinUCB'),
    (8, 'linucb_rolling_cp', 'Point selection with rolling CP'),
    (9, 'linucb_always_aci', 'Point selection with daily ACI'),
    (10, 'linucb_dual', 'Dual LinUCB')
) AS p(row_order, strategy, label) ON m.strategy = p.strategy
WHERE m.backtest_id = 'forecasting_agent_adaptation_v2_summer_2026'
  AND m.n_days = 92 AND m.n_observations = 8832 AND m.zone = 'DE_LU'
ORDER BY p.row_order;

-- Table 3B. Interval quality, adaptation time and reward for Romania.
SELECT p.label AS "Maintenance policy",
       round((100 * m.empirical_coverage)::numeric, 2) AS "Coverage (%)",
       round(m.mean_interval_width::numeric, 3) AS "Mean width (EUR/MWh)",
       round(m.mean_interval_score::numeric, 3) AS "Mean IS (EUR/MWh)",
       round(m.cumulative_adaptation_seconds::numeric, 4) AS "Adaptation time (s)",
       round(m.mean_daily_reward::numeric, 4) AS "Mean daily reward"
FROM forecasting_adaptation_v2.metrics AS m
JOIN (VALUES
    (1, 'keep', 'Maintain configuration'),
    (2, 'always_aci', 'Daily ACI'),
    (3, 'always_hedge', 'Daily reweighting'),
    (4, 'weekly_hourly_refit', 'Refitting every 7 days'),
    (5, 'monthly_hourly_refit', 'Refitting every 30 days'),
    (6, 'rule_based', 'Rule-based adaptation'),
    (7, 'linucb_original', 'Mutually exclusive LinUCB'),
    (8, 'linucb_rolling_cp', 'Point selection with rolling CP'),
    (9, 'linucb_always_aci', 'Point selection with daily ACI'),
    (10, 'linucb_dual', 'Dual LinUCB')
) AS p(row_order, strategy, label) ON m.strategy = p.strategy
WHERE m.backtest_id = 'forecasting_agent_adaptation_v2_summer_2026'
  AND m.n_days = 92 AND m.n_observations = 8832 AND m.zone = 'RO'
ORDER BY p.row_order;

-- Table 3C. Interval quality, adaptation time and reward for Spain.
SELECT p.label AS "Maintenance policy",
       round((100 * m.empirical_coverage)::numeric, 2) AS "Coverage (%)",
       round(m.mean_interval_width::numeric, 3) AS "Mean width (EUR/MWh)",
       round(m.mean_interval_score::numeric, 3) AS "Mean IS (EUR/MWh)",
       round(m.cumulative_adaptation_seconds::numeric, 4) AS "Adaptation time (s)",
       round(m.mean_daily_reward::numeric, 4) AS "Mean daily reward"
FROM forecasting_adaptation_v2.metrics AS m
JOIN (VALUES
    (1, 'keep', 'Maintain configuration'),
    (2, 'always_aci', 'Daily ACI'),
    (3, 'always_hedge', 'Daily reweighting'),
    (4, 'weekly_hourly_refit', 'Refitting every 7 days'),
    (5, 'monthly_hourly_refit', 'Refitting every 30 days'),
    (6, 'rule_based', 'Rule-based adaptation'),
    (7, 'linucb_original', 'Mutually exclusive LinUCB'),
    (8, 'linucb_rolling_cp', 'Point selection with rolling CP'),
    (9, 'linucb_always_aci', 'Point selection with daily ACI'),
    (10, 'linucb_dual', 'Dual LinUCB')
) AS p(row_order, strategy, label) ON m.strategy = p.strategy
WHERE m.backtest_id = 'forecasting_agent_adaptation_v2_summer_2026'
  AND m.n_days = 92 AND m.n_observations = 8832 AND m.zone = 'ES'
ORDER BY p.row_order;

-- Table 3D. Paired IS and reward comparisons.
SELECT c.zone AS "Market",
       b.label AS "Baseline",
       m.label AS "Outcome (units)",
       round(c.mean_gain::numeric, 4) AS "Mean gain",
       format('[%s, %s]', round(c.ci95_low::numeric, 4), round(c.ci95_high::numeric, 4))
           AS "Pointwise 95% CI",
       c.holm_p_value AS "Holm-adjusted p-value"
FROM forecasting_adaptation_v2.comparisons AS c
JOIN (VALUES (1, 'always_aci', 'Daily ACI'), (2, 'linucb_original', 'Mutually exclusive LinUCB'))
    AS b(row_order, strategy, label) ON c.baseline = b.strategy
JOIN (VALUES (1, 'interval_score', 'IS'), (2, 'reward', 'Mean daily reward'))
    AS m(row_order, metric, label) ON c.metric = m.metric
WHERE c.backtest_id = 'forecasting_agent_adaptation_v2_summer_2026'
  AND c.candidate = 'linucb_always_aci'
ORDER BY array_position(ARRAY['DE_LU', 'RO', 'ES'], c.zone), b.row_order, m.row_order;

-- Table 4A. Calibration schedules on the fixed V2 point forecasts.
-- The final three columns support the update-reason counts in the discussion.
SELECT c.zone AS "Market",
       s.label AS "Calibration schedule",
       c.updates AS "Updates",
       round(c.coverage_pct::numeric, 2) AS "Coverage (%)",
       round(c.mean_width::numeric, 3) AS "Mean interval width (EUR/MWh)",
       round(c.mean_interval_score::numeric, 3) AS "Mean IS (EUR/MWh)",
       round(c.calibration_seconds::numeric, 6) AS "Calibration time (s)",
       round(c.mean_daily_calibration_reward::numeric, 6) AS "Mean daily calibration reward",
       c.initialization_updates AS "Initialization updates",
       c.coverage_trigger_updates AS "Coverage-triggered updates",
       c.max_age_updates AS "Seven-day maximum-age updates"
FROM pg_temp.v2_manuscript_calibration_schedules AS c
JOIN (VALUES
    (1, 'retain_q', 'Retained quantile'),
    (2, 'daily_aci', 'Daily ACI'),
    (3, 'every_3d', 'ACI every 3 days'),
    (4, 'every_7d', 'ACI every 7 days'),
    (5, 'triggered_aci', 'Triggered ACI')
) AS s(row_order, schedule, label) ON c.schedule = s.schedule
ORDER BY array_position(ARRAY['DE_LU', 'RO', 'ES'], c.zone), s.row_order;

-- Table 4B. Paired exploratory comparisons of triggered ACI.
SELECT c.zone AS "Market",
       s.label AS "Reference schedule",
       round(c.mean_interval_score_gain::numeric, 3) AS "Mean interval-score gain (EUR/MWh)",
       round(c.mean_daily_calibration_reward_gain::numeric, 6) AS "Mean daily calibration reward gain",
       format('[%s, %s]', round(c.ci95_low::numeric, 6), round(c.ci95_high::numeric, 6))
           AS "Pointwise 95% CI for reward gain",
       c.holm_p_value AS "Holm-adjusted p-value"
FROM pg_temp.v2_manuscript_calibration_comparisons AS c
JOIN (VALUES
    (1, 'retain_q', 'Retained quantile'),
    (2, 'daily_aci', 'Daily ACI'),
    (3, 'every_3d', 'ACI every 3 days'),
    (4, 'every_7d', 'ACI every 7 days')
) AS s(row_order, schedule, label) ON c.reference = s.schedule
ORDER BY array_position(ARRAY['DE_LU', 'RO', 'ES'], c.zone), s.row_order;
