"""Run separately committed stages of the summer backtest."""

from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import logging
from pathlib import Path
import platform
import time

import lightgbm as lgb

from . import config as cfg
from . import storage
from .adaptation import initialize_history, replay_warmup
from .data import feature_build, load_market
from .forecasting import delivery_batches
from .policies import replay_strategy
from .statistics import compare_strategies
from .training import BASE_PARAMS, CANDIDATES, COMPONENTS, EARLY_STOPPING_ROUNDS, fit_model, select_market

log = logging.getLogger(__name__)
PACKAGE_DIR = Path(__file__).resolve().parent


def software():
    files = sorted([*PACKAGE_DIR.glob("*.py"), PACKAGE_DIR / "schema.sql"])
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": {
            name: version(name) for name in (
                "lightgbm", "numpy", "pandas", "psycopg", "python-dotenv", "scikit-learn", "scipy",
            )
        },
        "implementation_sha256": {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in files},
    }


def stage_configuration(build_config, conn):
    return {
        "experiment_id": cfg.EXPERIMENT_ID,
        "version": cfg.VERSION,
        "status": "summer_out_of_sample_backtest_with_prior_overlapping_exploration",
        "markets": list(cfg.MARKETS),
        "policies": list(cfg.STRATEGIES),
        "periods_inclusive": {
            "hourly_candidate": [str(cfg.HOURLY_START), str(cfg.TRAIN_END)],
            "residual_candidate": [str(cfg.RESIDUAL_START), str(cfg.TRAIN_END)],
            "validation": [str(cfg.VALIDATION_START), str(cfg.VALIDATION_END)],
            "may_warmup": [str(cfg.WARMUP_START), str(cfg.WARMUP_END)],
            "evaluation": [str(cfg.EVAL_START), str(cfg.EVAL_END)],
        },
        "first_may_forecast_cutoff_utc": cfg.forecast_cutoff(cfg.WARMUP_START).isoformat(),
        "excluded_transition_day": str(cfg.TRANSITION_DAY),
        "cutoff_local_time": cfg.CUTOFF_TIME.isoformat(),
        "assumed_publication_local_time": cfg.PUBLICATION_TIME.isoformat(),
        "auction_timezone": str(cfg.AUCTION_TIMEZONE),
        "feature_build_version": cfg.FEATURE_VERSION,
        "feature_build_configuration": build_config,
        "expected_observations_per_market_per_policy": cfg.EXPECTED_PER_MARKET,
        "candidate_base_params": BASE_PARAMS,
        "candidate_configurations": CANDIDATES,
        "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
        "operational_observation_weights": "uniform",
        "model_random_seed": cfg.RANDOM_SEED,
        "rolling_calibration_days": cfg.ROLLING_DAYS,
        "controller_history_days": cfg.RECENT_CONTEXT_DAYS,
        "warmup_feedback": "retrospective May coverage at one evaluation-boundary quantile; fresh bandits",
        "refit_cooldown_days": cfg.MIN_REFIT_GAP_DAYS,
        "reward": {"interval_score_scale": cfg.LOSS_SCALE, "cost_per_second": cfg.COST_PER_SECOND},
        "timed_operations": ["context-aware selection", "LightGBM train call", "Hedge", "calibration updates"],
        "aci": {"target_alpha": cfg.TARGET_ALPHA, "gamma": cfg.ACI_GAMMA, "min": cfg.ACI_MIN, "max": cfg.ACI_MAX},
        "hedge": {"eta": cfg.HEDGE_ETA, "discount": cfg.HEDGE_DISCOUNT, "scale": cfg.HEDGE_SCALE},
        "linucb": {"ridge": cfg.LINUCB_RIDGE, "beta": cfg.LINUCB_BETA},
        "bootstrap": {"block_days": cfg.BOOTSTRAP_BLOCK_DAYS, "draws": cfg.BOOTSTRAP_DRAWS,
                      "base_seed": cfg.BOOTSTRAP_SEED},
        "postgresql_server_version": conn.info.server_version,
    }


def check_source(conn):
    build_id, _ = feature_build(conn)
    for zone in cfg.MARKETS:
        market = load_market(conn, build_id, zone, cfg.EVAL_END)
        log.info("%s build %s verified: %s hourly rows, %s quarter rows, SHA-256 %s",
                 zone, build_id, len(market.hourly), len(market.quarter), market.fingerprint(cfg.EVAL_END))


def select(conn):
    build_id, build_config = feature_build(conn)
    storage.begin_experiment(conn, build_id, stage_configuration(build_config, conn))
    inventory = {}
    for zone in cfg.MARKETS:
        market = load_market(conn, build_id, zone, cfg.VALIDATION_END)
        for selection in select_market(market):
            storage.save_artifact(conn, zone, "selected", selection.spec, selection.booster, selection.metadata)
        inventory[zone] = {"source_sha256": market.fingerprint(cfg.VALIDATION_END)}
    return inventory


def verify_input(market, stages, end, phase):
    current = market.fingerprint(end)
    saved = stages[phase]["markets"][market.market]["source_sha256"]
    if saved != current:
        raise RuntimeError(f"Source history changed since {phase} for {market.market} through {end}")


def initialize(conn, build_id, stages):
    cutoff = cfg.forecast_cutoff(cfg.WARMUP_START)
    inventory = {}
    for zone in cfg.MARKETS:
        market = load_market(conn, build_id, zone, cfg.WARMUP_END)
        verify_input(market, stages, cfg.VALIDATION_END, "select")
        models = []
        specs = []
        for component, frame in zip(COMPONENTS, (market.hourly, market.quarter)):
            spec, _, selection = storage.load_artifact(conn, zone, "selected", component)
            fit = fit_model(frame, spec, cutoff)
            storage.save_artifact(conn, zone, "initial", spec, fit.booster, {
                "phase": "final_operational_initialization",
                "training_cutoff_utc": cutoff.isoformat(),
                "last_training_delivery_date": fit.last_delivery_date,
                "training_rows": fit.rows,
                "training_seconds": fit.seconds,
                "observation_weights": "uniform",
                "selected_candidate": selection["selected_candidate"],
            })
            log.info("%s/%s initial fit through %s: %s rows in %.3fs",
                     zone, component, fit.last_delivery_date, fit.rows, fit.seconds)
            models.append(fit.booster)
            specs.append(spec)
        warmup = replay_warmup(market, *models, *specs)
        initialization = initialize_history(warmup)
        storage.save_warmup(conn, zone, warmup)
        inventory[zone] = {
            "source_sha256": market.fingerprint(cfg.WARMUP_END),
            "forecast_days": len(warmup),
            "seed_days": [str(row.day) for row in initialization.history],
            "initial_score_count": initialization.score_count,
            "initial_quantile_eur_mwh": initialization.quantile,
        }
    return inventory


def evaluate(conn, build_id, stages):
    inventory = {}
    for zone in cfg.MARKETS:
        market = load_market(conn, build_id, zone, cfg.EVAL_END)
        verify_input(market, stages, cfg.WARMUP_END, "initialize")
        models = [storage.load_artifact(conn, zone, "initial", component) for component in COMPONENTS]
        specs, model_texts, metadata = zip(*models)
        expected_cutoff = cfg.forecast_cutoff(cfg.WARMUP_START).isoformat()
        if any(item["training_cutoff_utc"] != expected_cutoff for item in metadata):
            raise RuntimeError(f"Unexpected operational cutoff for {zone}")
        warmup = initialize_history(storage.load_warmup(conn, zone))
        expected = stages["initialize"]["markets"][zone]
        if (warmup.quantile != expected["initial_quantile_eur_mwh"]
                or warmup.score_count != expected["initial_score_count"]):
            raise RuntimeError(f"May initialization does not match persisted metadata for {zone}")
        batches = tuple(delivery_batches(market, cfg.EVAL_START, cfg.EVAL_END))
        for strategy in cfg.STRATEGIES:
            result = replay_strategy(strategy, market, batches, specs, model_texts, warmup)
            storage.save_replay(conn, zone, strategy, result)
            log.info("%s/%s persisted %s quarter-hours and %s refit attempts",
                     zone, strategy, result.metrics["n_observations"], len(result.attempts))
        inventory[zone] = {"source_sha256": market.fingerprint(cfg.EVAL_END), "policies": len(cfg.STRATEGIES)}
    return inventory


def analyze(conn):
    inventory = {}
    for zone in cfg.MARKETS:
        comparisons = compare_strategies(storage.load_daily_totals(conn, zone), zone)
        storage.insert_rows(conn, "comparisons", comparisons)
        inventory[zone] = {"comparisons": len(comparisons)}
    return inventory


def run_stage(conn, stage):
    started_at = datetime.now(timezone.utc)
    started = time.perf_counter()
    if stage == "select":
        inventory = select(conn)
    else:
        build_id, config, stages = storage.lock_stage(conn, stage)
        if stage == "analyze":
            inventory = analyze(conn)
        else:
            current_build_id, build_config = feature_build(conn)
            if current_build_id != build_id or build_config != config["feature_build_configuration"]:
                raise RuntimeError("Source feature build differs from candidate selection")
            operation = initialize if stage == "initialize" else evaluate
            inventory = operation(conn, build_id, stages)
    storage.complete_stage(conn, stage, {
        "started_at_utc": started_at.isoformat(),
        "stage_wall_seconds": time.perf_counter() - started,
        "software": software(),
        "markets": inventory,
    })
