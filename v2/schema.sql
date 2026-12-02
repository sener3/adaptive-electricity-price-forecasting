-- Additive V2 migration. All objects and foreign keys are schema-qualified.
CREATE SCHEMA IF NOT EXISTS forecasting_adaptation_v2;

CREATE TABLE IF NOT EXISTS forecasting_adaptation_v2.experiments (
    backtest_id text PRIMARY KEY,
    version text NOT NULL,
    feature_build_id bigint NOT NULL,
    configuration jsonb NOT NULL,
    stage_metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
    selected_at timestamptz,
    initialized_at timestamptz,
    evaluated_at timestamptz,
    analyzed_at timestamptz,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp()
);

CREATE TABLE IF NOT EXISTS forecasting_adaptation_v2.model_artifacts (
    backtest_id text NOT NULL REFERENCES forecasting_adaptation_v2.experiments,
    zone text NOT NULL,
    component text NOT NULL CHECK (component IN ('hourly', 'residual', 'direct')),
    phase text NOT NULL CHECK (phase IN ('selected', 'initial')),
    specification jsonb NOT NULL,
    metadata jsonb NOT NULL,
    sha256 text NOT NULL,
    model_gzip bytea NOT NULL,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (backtest_id, zone, component, phase)
);

CREATE TABLE IF NOT EXISTS forecasting_adaptation_v2.warmup_forecasts (
    backtest_id text NOT NULL REFERENCES forecasting_adaptation_v2.experiments,
    zone text NOT NULL,
    delivery_date date NOT NULL,
    forecast_cutoff_utc timestamptz NOT NULL,
    target_timestamp_utc timestamptz NOT NULL,
    assumed_label_available_utc timestamptz NOT NULL,
    actual_eur_mwh double precision NOT NULL,
    expert_prediction_eur_mwh double precision NOT NULL,
    persistence_prediction_eur_mwh double precision NOT NULL,
    PRIMARY KEY (backtest_id, zone, target_timestamp_utc),
    CHECK (forecast_cutoff_utc < assumed_label_available_utc)
);

CREATE TABLE IF NOT EXISTS forecasting_adaptation_v2.policy_days (
    backtest_id text NOT NULL REFERENCES forecasting_adaptation_v2.experiments,
    zone text NOT NULL,
    strategy text NOT NULL,
    delivery_date date NOT NULL,
    forecast_cutoff_utc timestamptz NOT NULL,
    point_action text NOT NULL,
    calibration_action text NOT NULL,
    executed_point_action text NOT NULL,
    alpha_before double precision NOT NULL,
    alpha_after double precision NOT NULL,
    quantile double precision NOT NULL,
    calibration_n integer NOT NULL,
    context jsonb NOT NULL,
    details jsonb NOT NULL,
    n_observations integer NOT NULL,
    absolute_error_sum double precision NOT NULL,
    squared_error_sum double precision NOT NULL,
    interval_score_sum double precision NOT NULL,
    covered_count integer NOT NULL,
    adaptation_seconds double precision NOT NULL,
    reward double precision NOT NULL,
    interval_width_sum double precision NOT NULL,
    PRIMARY KEY (backtest_id, zone, strategy, delivery_date)
);

CREATE TABLE IF NOT EXISTS forecasting_adaptation_v2.forecasts (
    backtest_id text NOT NULL,
    zone text NOT NULL,
    strategy text NOT NULL,
    delivery_date date NOT NULL,
    forecast_cutoff_utc timestamptz NOT NULL,
    target_timestamp_utc timestamptz NOT NULL,
    assumed_label_available_utc timestamptz NOT NULL,
    actual_eur_mwh double precision NOT NULL,
    expert_prediction_eur_mwh double precision NOT NULL,
    persistence_prediction_eur_mwh double precision NOT NULL,
    prediction_eur_mwh double precision NOT NULL,
    lower_eur_mwh double precision NOT NULL,
    upper_eur_mwh double precision NOT NULL,
    interval_score double precision NOT NULL,
    PRIMARY KEY (backtest_id, zone, strategy, target_timestamp_utc),
    FOREIGN KEY (backtest_id, zone, strategy, delivery_date)
        REFERENCES forecasting_adaptation_v2.policy_days,
    CHECK (forecast_cutoff_utc < assumed_label_available_utc)
);

CREATE TABLE IF NOT EXISTS forecasting_adaptation_v2.bandit_updates (
    backtest_id text NOT NULL,
    zone text NOT NULL,
    strategy text NOT NULL,
    delivery_date date NOT NULL,
    controller text NOT NULL,
    action text NOT NULL,
    label_released_utc timestamptz NOT NULL,
    updated_at_decision_day date NOT NULL,
    updated_before_cutoff_utc timestamptz NOT NULL,
    observed_reward double precision NOT NULL,
    PRIMARY KEY (backtest_id, zone, strategy, delivery_date, controller),
    FOREIGN KEY (backtest_id, zone, strategy, delivery_date)
        REFERENCES forecasting_adaptation_v2.policy_days,
    CHECK (label_released_utc < updated_before_cutoff_utc),
    CHECK (delivery_date < updated_at_decision_day)
);

CREATE TABLE IF NOT EXISTS forecasting_adaptation_v2.refit_attempts (
    backtest_id text NOT NULL,
    market text NOT NULL,
    strategy text NOT NULL,
    delivery_date date NOT NULL,
    action text NOT NULL CHECK (action = 'refit_hourly'),
    refit_duration_seconds double precision NOT NULL CHECK (refit_duration_seconds >= 0),
    refit_success boolean NOT NULL,
    refit_failure_reason text,
    previous_model_age_days integer NOT NULL CHECK (previous_model_age_days >= 7),
    PRIMARY KEY (backtest_id, market, strategy, delivery_date),
    FOREIGN KEY (backtest_id, market, strategy, delivery_date)
        REFERENCES forecasting_adaptation_v2.policy_days,
    CHECK (refit_success = (refit_failure_reason IS NULL))
);

CREATE TABLE IF NOT EXISTS forecasting_adaptation_v2.refit_model_snapshots (
    backtest_id text NOT NULL,
    market text NOT NULL,
    strategy text NOT NULL,
    delivery_date date NOT NULL,
    training_rows integer NOT NULL CHECK (training_rows > 0),
    last_training_delivery_date date NOT NULL,
    sha256 text NOT NULL,
    model_gzip bytea NOT NULL,
    PRIMARY KEY (backtest_id, market, strategy, delivery_date),
    FOREIGN KEY (backtest_id, market, strategy, delivery_date)
        REFERENCES forecasting_adaptation_v2.refit_attempts
);

CREATE TABLE IF NOT EXISTS forecasting_adaptation_v2.metrics (
    backtest_id text NOT NULL REFERENCES forecasting_adaptation_v2.experiments,
    zone text NOT NULL,
    strategy text NOT NULL,
    n_days integer NOT NULL,
    n_observations integer NOT NULL,
    mae double precision NOT NULL,
    rmse double precision NOT NULL,
    empirical_coverage double precision NOT NULL,
    mean_interval_width double precision NOT NULL,
    mean_interval_score double precision NOT NULL,
    cumulative_adaptation_seconds double precision NOT NULL,
    mean_daily_reward double precision NOT NULL,
    refit_attempts integer NOT NULL,
    successful_refits integer NOT NULL,
    mean_refit_seconds double precision,
    median_refit_seconds double precision,
    max_refit_seconds double precision,
    p95_refit_seconds double precision,
    total_refit_seconds double precision NOT NULL,
    PRIMARY KEY (backtest_id, zone, strategy)
);

CREATE TABLE IF NOT EXISTS forecasting_adaptation_v2.comparisons (
    backtest_id text NOT NULL REFERENCES forecasting_adaptation_v2.experiments,
    zone text NOT NULL,
    candidate text NOT NULL,
    baseline text NOT NULL,
    metric text NOT NULL,
    mean_gain double precision NOT NULL,
    ci95_low double precision NOT NULL,
    ci95_high double precision NOT NULL,
    hac_p_value double precision NOT NULL,
    holm_p_value double precision NOT NULL,
    block_days integer NOT NULL,
    bootstrap_draws integer NOT NULL,
    PRIMARY KEY (backtest_id, zone, candidate, baseline, metric)
);
