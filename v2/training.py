"""LightGBM candidate selection and cutoff-restricted operational fitting."""

from dataclasses import dataclass
from datetime import datetime
import logging
import re
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config as cfg
from .data import HOURLY_FEATURES, PRICE, QUARTER_FEATURES, QUARTER_HOUR
from .data import RELEASE, RESIDUAL, TIMESTAMP, MarketData

log = logging.getLogger(__name__)

MAX_ESTIMATORS = 700
EARLY_STOPPING_ROUNDS = 55
BASE_PARAMS = {
    "boosting_type": "gbdt",
    "objective": "regression",
    "metric": "l1",
    "n_estimators": MAX_ESTIMATORS,
    "learning_rate": 0.05,
    "num_leaves": 15,
    "max_depth": 6,
    "min_child_samples": 80,
    "reg_lambda": 5.0,
    "subsample": 0.9,
    "subsample_freq": 1,
    "colsample_bytree": 0.9,
    "max_bin": 127,
    "random_state": cfg.RANDOM_SEED,
    "n_jobs": cfg.THREADS,
    "device_type": "cpu",
    "deterministic": True,
    "force_col_wise": True,
    "histogram_pool_size": 64,
    "verbosity": -1,
}
CANDIDATES = {
    "hourly": (
        ("baseline", "uniform", {}),
        ("recent", "recent", {}),
        ("recent_regime", "recent_regime", {
            "num_leaves": 23, "min_child_samples": 60, "reg_lambda": 8.0,
        }),
    ),
    "residual": (
        ("baseline", "uniform", {}),
        ("flexible", "uniform", {
            "num_leaves": 31, "max_depth": 7, "min_child_samples": 50,
            "reg_lambda": 6.0, "learning_rate": 0.04,
        }),
        ("regularized", "uniform", {
            "num_leaves": 15, "min_child_samples": 130,
            "reg_lambda": 12.0, "learning_rate": 0.035,
        }),
    ),
    # Retained validation benchmark. The ten policies use hourly and residual.
    "direct": (
        ("baseline", "uniform", {}),
        ("flexible", "uniform", {
            "num_leaves": 31, "max_depth": 7, "min_child_samples": 60,
            "reg_lambda": 6.0, "learning_rate": 0.04,
        }),
        ("regularized", "uniform", {
            "num_leaves": 15, "min_child_samples": 120,
            "reg_lambda": 12.0, "learning_rate": 0.035,
        }),
    ),
}
FEATURES = {"hourly": HOURLY_FEATURES, "residual": QUARTER_FEATURES, "direct": QUARTER_FEATURES}
TARGETS = {"hourly": PRICE, "residual": RESIDUAL, "direct": PRICE}
COMPONENTS = ("hourly", "residual")


@dataclass(frozen=True)
class ModelSpec:
    component: str
    features: tuple[str, ...]
    params: dict
    rounds: int


@dataclass(frozen=True)
class Selection:
    spec: ModelSpec
    booster: lgb.Booster
    metadata: dict


@dataclass(frozen=True)
class Fit:
    booster: lgb.Booster
    rows: int
    last_delivery_date: str
    seconds: float


class FitFailure(RuntimeError):
    def __init__(self, reason: str, seconds: float):
        super().__init__(reason)
        self.seconds = seconds


def eligible_labels(frame, cutoff, start, end=None):
    eligible = frame[RELEASE].lt(pd.Timestamp(cutoff)) & frame.delivery_date.ge(start)
    if end is not None:
        eligible &= frame.delivery_date.le(end)
    return frame.loc[eligible]


def candidate_partitions(frame, task):
    start = cfg.HOURLY_START if task == "hourly" else cfg.RESIDUAL_START
    train = eligible_labels(frame, cfg.forecast_cutoff(cfg.VALIDATION_START), start, cfg.TRAIN_END)
    valid = eligible_labels(
        frame, cfg.forecast_cutoff(cfg.WARMUP_START), cfg.VALIDATION_START, cfg.VALIDATION_END
    )
    expected_valid = frame.delivery_date.between(cfg.VALIDATION_START, cfg.VALIDATION_END)
    expected_train = frame.delivery_date.between(start, cfg.TRAIN_END)
    if (train.empty or valid.empty or len(train) != expected_train.sum()
            or len(valid) != expected_valid.sum()
            or set(valid.delivery_date) != set(cfg.delivery_days(cfg.VALIDATION_START, cfg.VALIDATION_END))
            or train.delivery_date.max() != cfg.TRAIN_END):
        raise RuntimeError(f"Incomplete candidate or validation labels for {task}")
    return train, valid


def candidate_weights(train, mode):
    if mode == "uniform":
        return None
    ages = (train[TIMESTAMP].max() - train[TIMESTAMP]).dt.total_seconds().to_numpy() / 86400
    weights = np.maximum(0.25, np.exp(-np.log(2) * ages / 365))
    if mode == "recent_regime":
        weights *= np.where(train["is_quarter_hourly_regime"] > 0.5, 1.0, 0.55)
    elif mode != "recent":
        raise ValueError(f"Unknown candidate observation weighting {mode}")
    return (weights / weights.mean()).astype("float32")


def feature_matrix(frame, features):
    mat = frame.loc[:, list(features)].to_numpy(dtype="float32")
    if np.isinf(mat).any():
        raise ValueError("Infinite values in LightGBM predictors")
    return mat


def centered_prices(hourly_levels, group_ids, raw_residual):
    counts = np.bincount(group_ids)
    if not np.all(counts == 4):
        raise RuntimeError("An hour requires exactly four quarter-hour predictions")
    means = np.bincount(group_ids, weights=raw_residual) / counts
    return hourly_levels + (raw_residual - means[group_ids])


def select_candidate(market, task, train, valid, combined_context=None):
    features = FEATURES[task]
    x_train = train[list(features)].astype("float32")
    x_valid = valid[list(features)].astype("float32")
    y_train = train[TARGETS[task]].to_numpy(float)
    y_valid = valid[TARGETS[task]].to_numpy(float)
    if x_train.isna().all(axis=0).any() or not np.isfinite(y_train).all() or not np.isfinite(y_valid).all():
        raise RuntimeError(f"Invalid selection inputs for {market}/{task}")
    if combined_context is not None:
        hourly_levels, group_ids = combined_context
        actual = valid[PRICE].to_numpy(float)

        def combined_mae(_labels, raw_residual):
            pred = centered_prices(hourly_levels, group_ids, raw_residual)
            return "combined_price_mae", float(np.mean(np.abs(actual - pred))), False

        eval_metric = combined_mae
    else:
        actual = y_valid
        eval_metric = "l1"

    records = []
    best_model, best_record = None, None
    for name, weight_mode, overrides in CANDIDATES[task]:
        params = {**BASE_PARAMS, **overrides}
        if combined_context is not None:
            params["metric"] = "None"
        model = lgb.LGBMRegressor(**params)
        model.fit(
            x_train, y_train, sample_weight=candidate_weights(train, weight_mode),
            eval_set=[(x_valid, y_valid)], eval_metric=eval_metric,
            callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, first_metric_only=True, verbose=False)],
        )
        rounds = int(model.best_iteration_)
        raw = model.predict(x_valid, num_iteration=rounds)
        pred = raw if combined_context is None else centered_prices(hourly_levels, group_ids, raw)
        error = actual - pred
        record = dict(name=name, weights=weight_mode, params=params, best_iteration=rounds,
                      validation_mae=float(np.mean(np.abs(error))),
                      validation_rmse=float(np.sqrt(np.mean(np.square(error)))))
        if rounds <= 0 or not np.isfinite(pred).all():
            raise RuntimeError(f"Invalid candidate {market}/{task}/{name}")
        records.append(record)
        log.info("%s/%s candidate=%s validation_MAE=%.4f best_iteration=%s",
                 market, task, name, record["validation_mae"], rounds)
        if best_record is None or record["validation_mae"] < best_record["validation_mae"] - 1e-10:
            best_model, best_record = model.booster_, record

    spec = ModelSpec(task, features, operational_params(best_model), best_record["best_iteration"])
    return Selection(spec, best_model, {
        "phase": "candidate_training_and_selection",
        "candidate_start": train.delivery_date.min().isoformat(),
        "candidate_end": train.delivery_date.max().isoformat(),
        "candidate_rows": len(train),
        "last_candidate_label_release_utc": train[RELEASE].max().isoformat(),
        "validation_start": valid.delivery_date.min().isoformat(),
        "validation_end": valid.delivery_date.max().isoformat(),
        "validation_rows": len(valid),
        "last_validation_label_release_utc": valid[RELEASE].max().isoformat(),
        "selection_loss": "centered combined-price MAE" if combined_context else "MAE",
        "selected_candidate": best_record,
        "candidates": records,
    })


def select_market(market: MarketData):
    htrain, hvalid = candidate_partitions(market.hourly, "hourly")
    qtrain, qvalid = candidate_partitions(market.quarter, "residual")
    hourly = select_candidate(market.market, "hourly", htrain, hvalid)
    hourly_validation = hourly.booster.predict(
        feature_matrix(hvalid, hourly.spec.features), num_iteration=hourly.spec.rounds, num_threads=cfg.THREADS
    )
    by_hour = pd.Series(hourly_validation, index=hvalid[TIMESTAMP])
    hourly_levels = qvalid[QUARTER_HOUR].map(by_hour).to_numpy(float)
    if not np.isfinite(hourly_levels).all():
        raise RuntimeError(f"Unaligned hourly validation predictions for {market.market}")
    group_ids, _ = pd.factorize(qvalid[QUARTER_HOUR], sort=False)
    residual = select_candidate(market.market, "residual", qtrain, qvalid, (hourly_levels, group_ids))
    direct = select_candidate(market.market, "direct", qtrain, qvalid)
    return (hourly, residual, direct)


# V1 refits reproduced the selected model's canonical parameters but used
# uniform observation weights. Candidate recency weighting is selection-only.
TRAIN_PARAM_KEYS = {
    "boosting", "objective", "learning_rate", "num_leaves", "max_depth",
    "min_data_in_leaf", "min_sum_hessian_in_leaf", "min_gain_to_split",
    "feature_fraction", "feature_fraction_bynode", "bagging_fraction", "bagging_freq",
    "lambda_l1", "lambda_l2", "max_bin", "min_data_in_bin", "max_delta_step",
    "extra_trees", "path_smooth", "linear_tree", "seed", "bagging_seed",
    "feature_fraction_seed", "data_random_seed", "drop_seed", "verbosity",
    "histogram_pool_size", "deterministic", "force_col_wise", "force_row_wise",
    "use_missing", "zero_as_missing", "feature_pre_filter", "min_data_per_group",
    "max_cat_threshold", "cat_l2", "cat_smooth", "max_cat_to_onehot", "num_threads",
}
BOOLEAN_PARAMS = {
    "deterministic", "force_col_wise", "force_row_wise", "extra_trees", "linear_tree",
    "use_missing", "zero_as_missing", "feature_pre_filter",
}


def operational_params(booster):
    text = booster.model_to_string(num_iteration=-1)
    _, marker, parameters = text.partition("\nparameters:\n")
    if not marker:
        raise RuntimeError("LightGBM model is missing its parameter block")
    params = {
        key: value for key, value in re.findall(r"^\[([^:\]]+):\s*([^\n]*)\]$", parameters, re.M)
        if key in TRAIN_PARAM_KEYS and value
    }
    if not {"objective", "learning_rate", "num_leaves"} <= params.keys():
        raise RuntimeError("LightGBM model is missing operational parameters")
    if params["objective"].lower() not in {"regression", "regression_l2", "l2"}:
        raise RuntimeError("Operational fitting requires L2 regression")
    for key in BOOLEAN_PARAMS & params.keys():
        params[key] = {"0": "false", "1": "true"}.get(params[key].lower(), params[key].lower())
    params["num_threads"] = cfg.THREADS
    params["verbosity"] = -1
    use_columns = params.get("force_col_wise") == "true" or params.get("force_row_wise") != "true"
    params["force_col_wise"] = str(use_columns).lower()
    params["force_row_wise"] = str(not use_columns).lower()
    return params


def validate_booster(booster, spec):
    if booster is None or tuple(booster.feature_name()) != spec.features or booster.num_trees() < 1:
        raise RuntimeError("LightGBM produced an empty or incompatible model")


def fit_model(frame: pd.DataFrame, spec: ModelSpec, cutoff: datetime) -> Fit:
    """Fit from scratch. The timed region is exactly the LightGBM train call."""
    start = cfg.HOURLY_START if spec.component == "hourly" else cfg.RESIDUAL_START
    train = eligible_labels(frame, cutoff, start)
    if train.empty:
        raise ValueError(f"No eligible {spec.component} labels before {cutoff.isoformat()}")
    x = feature_matrix(train, spec.features)
    y = train[TARGETS[spec.component]].to_numpy(float)
    if not np.isfinite(y).all():
        raise ValueError(f"Non-finite {spec.component} training targets")
    dataset = lgb.Dataset(x, label=y, feature_name=list(spec.features), free_raw_data=True)
    started = time.perf_counter()
    try:
        model = lgb.train(dict(spec.params), dataset, num_boost_round=spec.rounds)
    except Exception as exc:
        raise FitFailure(f"{type(exc).__name__}: {exc}", time.perf_counter() - started) from exc
    seconds = time.perf_counter() - started
    try:
        validate_booster(model, spec)
    except Exception as exc:
        raise FitFailure(f"{type(exc).__name__}: {exc}", seconds) from exc
    return Fit(model, len(train), train.delivery_date.max().isoformat(), seconds)
