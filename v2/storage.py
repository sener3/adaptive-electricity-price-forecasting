"""Version-isolated PostgreSQL persistence. The CLI owns each transaction."""

from dataclasses import asdict
import gzip
import hashlib
from itertools import groupby
from pathlib import Path

import lightgbm as lgb
import numpy as np
from psycopg import sql
from psycopg.types.json import Jsonb

from . import config as cfg
from .adaptation import WarmupForecast
from .evaluation import SUM_FIELDS
from .training import FEATURES, ModelSpec, validate_booster

STAGES = {
    "select": "selected_at",
    "initialize": "initialized_at",
    "evaluate": "evaluated_at",
    "analyze": "analyzed_at",
}
WARMUP_FIELDS = (
    "backtest_id", "zone", "delivery_date", "forecast_cutoff_utc", "target_timestamp_utc",
    "assumed_label_available_utc", "actual_eur_mwh", "expert_prediction_eur_mwh",
    "persistence_prediction_eur_mwh",
)
FORECAST_FIELDS = (
    *WARMUP_FIELDS[:2], "strategy", *WARMUP_FIELDS[2:], "prediction_eur_mwh",
    "lower_eur_mwh", "upper_eur_mwh", "interval_score",
)
UPDATE_FIELDS = (
    "backtest_id", "zone", "strategy", "delivery_date", "controller", "action", "label_released_utc",
    "updated_at_decision_day", "updated_before_cutoff_utc", "observed_reward",
)


def table(name):
    return sql.Identifier(cfg.SCHEMA, name)


def migrate(conn):
    conn.execute(Path(__file__).with_name("schema.sql").read_text(encoding="utf-8"))


def begin_experiment(conn, build_id, configuration):
    row = conn.execute(sql.SQL("""
        INSERT INTO {} (backtest_id, version, feature_build_id, configuration)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (backtest_id) DO NOTHING RETURNING backtest_id
    """).format(table("experiments")), (
        cfg.EXPERIMENT_ID, cfg.VERSION, build_id, Jsonb(configuration),
    )).fetchone()
    if row is None:
        raise RuntimeError(f"Experiment {cfg.EXPERIMENT_ID} already exists; select runs once")


def lock_stage(conn, stage):
    previous = {"initialize": "select", "evaluate": "initialize", "analyze": "evaluate"}[stage]
    row = conn.execute(sql.SQL("""
        SELECT version, feature_build_id, configuration, stage_metadata, {}, {}
        FROM {} WHERE backtest_id = %s FOR UPDATE
    """).format(sql.Identifier(STAGES[previous]), sql.Identifier(STAGES[stage]), table("experiments")),
        (cfg.EXPERIMENT_ID,),
    ).fetchone()
    if row is None:
        raise RuntimeError(f"Missing V2 experiment {cfg.EXPERIMENT_ID}; run select first")
    version, build_id, config, stages, prerequisite, finished = row
    if version != cfg.VERSION or not prerequisite:
        raise RuntimeError(f"Expected a matching V2 experiment with completed stage {previous!r}")
    if finished:
        raise RuntimeError(f"Stage {stage!r} already completed for {cfg.EXPERIMENT_ID}")
    return build_id, config, stages


def complete_stage(conn, stage, metadata):
    conn.execute(sql.SQL("""
        UPDATE {} SET {} = clock_timestamp(),
            stage_metadata = stage_metadata || %s WHERE backtest_id = %s
    """).format(table("experiments"), sql.Identifier(STAGES[stage])),
        (Jsonb({stage: metadata}), cfg.EXPERIMENT_ID),
    )


def insert_rows(conn, name, rows):
    if not rows:
        return
    fields = tuple(rows[0])
    columns = sql.SQL(", ").join(map(sql.Identifier, fields))
    placeholders = sql.SQL(", ").join(map(sql.Placeholder, fields))
    statement = sql.SQL("INSERT INTO {} ({}) VALUES ({})").format(table(name), columns, placeholders)
    with conn.cursor() as cursor:
        cursor.executemany(statement, rows)


def copy_rows(conn, name, fields, rows):
    columns = sql.SQL(", ").join(map(sql.Identifier, fields))
    statement = sql.SQL("COPY {} ({}) FROM STDIN").format(table(name), columns)
    with conn.cursor().copy(statement) as copy:
        for row in rows:
            copy.write_row(row)


def model_payload(booster, rounds=-1):
    raw = booster.model_to_string(num_iteration=rounds).encode("utf-8")
    return hashlib.sha256(raw).hexdigest(), gzip.compress(raw, mtime=0)


def save_artifact(conn, zone, phase, spec, booster, metadata):
    checksum, payload = model_payload(booster, spec.rounds if phase == "selected" else -1)
    insert_rows(conn, "model_artifacts", [dict(
        backtest_id=cfg.EXPERIMENT_ID, zone=zone, component=spec.component, phase=phase,
        specification=Jsonb(asdict(spec)), metadata=Jsonb(metadata), sha256=checksum, model_gzip=payload,
    )])


def load_artifact(conn, zone, phase, component):
    row = conn.execute(sql.SQL("""
        SELECT specification, metadata, sha256, model_gzip FROM {}
        WHERE backtest_id = %s AND zone = %s AND phase = %s AND component = %s
    """).format(table("model_artifacts")), (cfg.EXPERIMENT_ID, zone, phase, component)).fetchone()
    if row is None:
        raise RuntimeError(f"Missing V2 artifact {zone}/{phase}/{component}")
    spec_data, metadata, checksum, payload = row
    spec = ModelSpec(spec_data["component"], tuple(spec_data["features"]), spec_data["params"], spec_data["rounds"])
    if spec.component != component or spec.features != FEATURES[component] or spec.rounds < 1:
        raise RuntimeError(f"Invalid V2 specification {zone}/{phase}/{component}")
    raw = gzip.decompress(payload)
    if hashlib.sha256(raw).hexdigest() != checksum:
        raise RuntimeError(f"Checksum failure in {zone}/{phase}/{component}")
    model_text = raw.decode("utf-8")
    validate_booster(lgb.Booster(model_str=model_text), spec)
    return spec, model_text, metadata


def save_warmup(conn, zone, records):
    rows = (
        (cfg.EXPERIMENT_ID, zone, record.day, record.cutoff, ts.to_pydatetime(), cfg.published(record.day),
         float(actual), float(expert), float(persistence))
        for record in records
        for ts, actual, expert, persistence in zip(record.timestamps, record.actual, record.expert, record.persistence)
    )
    copy_rows(conn, "warmup_forecasts", WARMUP_FIELDS, rows)


def load_warmup(conn, zone):
    rows = conn.execute(sql.SQL("""
        SELECT delivery_date, forecast_cutoff_utc, target_timestamp_utc, assumed_label_available_utc,
               actual_eur_mwh, expert_prediction_eur_mwh, persistence_prediction_eur_mwh
        FROM {} WHERE backtest_id = %s AND zone = %s
        ORDER BY delivery_date, target_timestamp_utc
    """).format(table("warmup_forecasts")), (cfg.EXPERIMENT_ID, zone)).fetchall()
    records = []
    for day, group in groupby(rows, key=lambda row: row[0]):
        items = list(group)
        if (len(items) != cfg.QUARTERS_PER_DAY
                or any(row[1] != cfg.forecast_cutoff(day) or row[3] != cfg.published(day) for row in items)):
            raise RuntimeError(f"Invalid V2 warm-up forecasts for {zone}/{day}")
        actual, expert, persistence = np.array([row[4:] for row in items]).T
        records.append(WarmupForecast(day, items[0][1], tuple(row[2] for row in items),
                                      actual, expert, persistence))
    if tuple(row.day for row in records) != cfg.delivery_days(cfg.WARMUP_START, cfg.WARMUP_END):
        raise RuntimeError(f"V2 warm-up calendar is incomplete for {zone}")
    return records


def save_replay(conn, zone, strategy, result):
    days = [
        dict(row, n_observations=int(row["n_observations"]), covered_count=int(row["covered_count"]),
             context=Jsonb(row["context"]), details=Jsonb(row["details"]))
        for row in result.days
    ]
    insert_rows(conn, "policy_days", days)
    copy_rows(conn, "forecasts", FORECAST_FIELDS, result.forecasts)
    copy_rows(conn, "bandit_updates", UPDATE_FIELDS, result.updates)
    insert_rows(conn, "refit_attempts", [asdict(attempt) for attempt in result.attempts])
    insert_rows(conn, "metrics", [dict(backtest_id=cfg.EXPERIMENT_ID, zone=zone, strategy=strategy, **result.metrics)])
    snapshots = []
    for day, fit in result.snapshots:
        checksum, payload = model_payload(fit.booster)
        snapshots.append(dict(
            backtest_id=cfg.EXPERIMENT_ID, market=zone, strategy=strategy, delivery_date=day,
            training_rows=fit.rows, last_training_delivery_date=fit.last_delivery_date,
            sha256=checksum, model_gzip=payload,
        ))
    insert_rows(conn, "refit_model_snapshots", snapshots)


def load_daily_totals(conn, zone):
    fields = sql.SQL(", ").join(map(sql.Identifier, SUM_FIELDS))
    rows = conn.execute(sql.SQL("""
        SELECT strategy, delivery_date, {} FROM {} WHERE backtest_id = %s AND zone = %s
        ORDER BY strategy, delivery_date
    """).format(fields, table("policy_days")), (cfg.EXPERIMENT_ID, zone)).fetchall()
    daily: dict = {}
    for strategy, day, *values in rows:
        daily.setdefault(strategy, {})[day] = np.array(values, dtype=float)
    return daily
