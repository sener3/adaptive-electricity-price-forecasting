"""Mechanisms shared by the ten V2 policies."""

from dataclasses import dataclass
from datetime import date, datetime, timedelta
import math

import numpy as np

from . import config as cfg
from .forecasting import delivery_batches, observed_prices, predict_day
from .training import Fit, FitFailure, fit_model


@dataclass(frozen=True)
class History:
    day: date
    released: datetime
    expert_mae: float
    persistence_mae: float
    absolute_errors: np.ndarray


@dataclass(frozen=True)
class Signal:
    day: date
    released: datetime
    absolute_mae: float
    coverage: float
    volatility: float
    expert_mae: float
    persistence_mae: float
    miss_rate: float


@dataclass(frozen=True)
class Feedback:
    day: date
    released: datetime
    controller: str
    action: str
    context: np.ndarray
    reward: float


@dataclass(frozen=True)
class WarmupForecast:
    day: date
    cutoff: datetime
    timestamps: tuple
    actual: np.ndarray
    expert: np.ndarray
    persistence: np.ndarray


@dataclass(frozen=True)
class WarmupState:
    history: tuple[History, ...]
    signals: tuple[Signal, ...]
    score_count: int
    quantile: float


class DisjointLinUCB:
    """Per-action ridge UCB with deterministic tie breaking."""

    def __init__(self, actions: tuple[str, ...], dimension: int = 9):
        self.actions = actions
        self.A = {action: cfg.LINUCB_RIDGE * np.eye(dimension) for action in actions}
        self.b = {action: np.zeros(dimension) for action in actions}
        self.selected = dict.fromkeys(actions, 0)
        self.observed = dict.fromkeys(actions, 0)

    def choose(self, context, feasible):
        for action in self.actions:
            if action in feasible and self.selected[action] == 0:
                self.selected[action] += 1
                return action, {"forced_exploration": True, "scores": {}}
        scores = {}
        for action in feasible:
            z = np.linalg.solve(self.A[action], context)
            theta = np.linalg.solve(self.A[action], self.b[action])
            mean_reward = float(theta @ context)
            bonus = cfg.LINUCB_BETA * math.sqrt(max(float(context @ z), 0.0))
            scores[action] = mean_reward + bonus
        selected = max(feasible, key=lambda action: (scores[action], -self.actions.index(action)))
        self.selected[selected] += 1
        return selected, {"forced_exploration": False, "scores": scores}

    def update(self, action, context, reward):
        self.A[action] += np.outer(context, context)
        self.b[action] += reward * context
        self.observed[action] += 1


def released_window(records, cutoff, day, days):
    return [record for record in records if record.released < cutoff
            and day - timedelta(days=days) <= record.day < day]


def recent_scores(history, cutoff, day):
    prior = released_window(history, cutoff, day, cfg.ROLLING_DAYS)
    if not prior:
        raise RuntimeError(f"Incomplete cutoff-eligible rolling calibration history for {day}")
    return np.concatenate([item.absolute_errors for item in prior])


def finite_sample_quantile(scores, alpha):
    scores = np.asarray(scores, dtype="float64")
    if not 0.0 < alpha < 1.0 or len(scores) < 1000:
        raise ValueError("Invalid alpha or insufficient conformal calibration scores")
    if not np.isfinite(scores).all() or np.any(scores < 0):
        raise ValueError("Non-finite or negative nonconformity score")
    rank = math.ceil((len(scores) + 1) * (1.0 - alpha))
    if rank > len(scores):
        raise ValueError("Infinite conformal quantile")
    return float(np.partition(scores, rank - 1)[rank - 1])


def replay_warmup(market, hourly, residual, hs, rs):
    records = []
    for batch in delivery_batches(market, cfg.WARMUP_START, cfg.WARMUP_END):
        expert = predict_day(batch, hourly, residual, hs, rs)
        actual = observed_prices(market.quarter, batch)
        records.append(WarmupForecast(batch.day, batch.cutoff, tuple(batch.timestamps),
                                      actual, expert, batch.persistence))
    return records


def initialize_history(forecasts):
    """Initialize May feedback retrospectively using the evaluation-boundary width."""
    cutoff = cfg.forecast_cutoff(cfg.EVAL_START)
    eligible = [row for row in forecasts if cfg.published(row.day) < cutoff]
    eligible = eligible[-cfg.ROLLING_DAYS:]
    expected = cfg.delivery_days(cfg.WARMUP_END - timedelta(days=cfg.ROLLING_DAYS - 1), cfg.WARMUP_END)
    if tuple(row.day for row in eligible) != expected:
        raise RuntimeError("Incomplete cutoff-eligible May warm-up history")
    history = []
    for row in eligible:
        if len(row.actual) != cfg.QUARTERS_PER_DAY or row.cutoff != cfg.forecast_cutoff(row.day):
            raise RuntimeError(f"Incomplete or misaligned May forecasts for {row.day}")
        errors = np.abs(row.actual - row.expert)
        errors.setflags(write=False)
        history.append(History(row.day, cfg.published(row.day), float(errors.mean()),
                               float(np.abs(row.actual - row.persistence).mean()), errors))
    scores = recent_scores(history, cutoff, cfg.EVAL_START)
    quantile = finite_sample_quantile(scores, cfg.TARGET_ALPHA)
    signals = []
    for row, history_day in zip(eligible, history):
        miss = float(np.mean(history_day.absolute_errors > quantile))
        signals.append(Signal(row.day, history_day.released, history_day.expert_mae, 1.0 - miss,
                              float(np.std(row.actual)), history_day.expert_mae,
                              history_day.persistence_mae, miss))
    return WarmupState(tuple(history), tuple(signals), len(scores), quantile)


def context_vector(signals, cutoff, day, expert, persistence, quantile, last_refit):
    previous = released_window(signals, cutoff, day, cfg.RECENT_CONTEXT_DAYS)
    if len(previous) != cfg.RECENT_CONTEXT_DAYS:
        raise RuntimeError(f"Incomplete cutoff-eligible controller context for {day}")

    def average(name):
        return float(np.mean([getattr(signal, name) for signal in previous]))

    return np.array([
        1.0,
        np.clip(average("absolute_mae") / 50.0, 0.0, 3.0),
        np.clip((0.90 - average("coverage")) * 5.0, -2.0, 2.0),
        np.clip(average("volatility") / 60.0, 0.0, 3.0),
        np.clip(np.mean(np.abs(expert - persistence)) / 50.0, 0.0, 3.0),
        np.clip((average("persistence_mae") - average("expert_mae")) / 20.0, -2.0, 2.0),
        np.clip(max(0, (day - last_refit).days) / 30.0, 0.0, 3.0),
        np.clip(quantile / 100.0, 0.0, 3.0),
        np.clip(float(np.mean(expert)) / 100.0, -2.0, 4.0),
    ], dtype=float)


def hedge_weight(history, cutoff, day):
    loss_diff = sum(
        cfg.HEDGE_DISCOUNT ** max((day - row.day).days - 1, 0)
        * (row.expert_mae - row.persistence_mae) / cfg.HEDGE_SCALE
        for row in history if row.released < cutoff and row.day < day
    )
    log_odds = -cfg.HEDGE_ETA * loss_diff
    if log_odds >= 0.0:
        return 1.0 / (1.0 + math.exp(-min(log_odds, 700)))
    exp = math.exp(max(log_odds, -700))
    return exp / (1.0 + exp)


def feasible_actions(index, day, last_refit):
    return [action for action in cfg.ORIGINAL_ACTIONS if action != "refit_hourly"
            or (index > 0 and (day - last_refit).days >= cfg.MIN_REFIT_GAP_DAYS)]


def choose_rule(context, feasible):
    if context[2] > 0.25:
        return "recalibrate"
    if "refit_hourly" in feasible and context[1] > 0.75 and context[6] >= 1.0:
        return "refit_hourly"
    if context[5] < -0.05:
        return "reweight"
    return "keep"


def fixed_action(strategy, index, feasible):
    if strategy == "always_aci":
        return "recalibrate"
    if strategy == "always_hedge":
        return "reweight"
    schedules = {"weekly_hourly_refit": 7, "monthly_hourly_refit": 30}
    if strategy in schedules and index > 0 and index % schedules[strategy] == 0:
        return "refit_hourly" if "refit_hourly" in feasible else "keep"
    return "keep"


def update_aci(signals, cutoff, alpha, last_processed):
    for signal in signals:
        if last_processed < signal.day and signal.released < cutoff:
            alpha = float(np.clip(
                alpha + cfg.ACI_GAMMA * (cfg.TARGET_ALPHA - signal.miss_rate),
                cfg.ACI_MIN, cfg.ACI_MAX,
            ))
            last_processed = signal.day
    return alpha, last_processed


@dataclass(frozen=True)
class RefitAttempt:
    backtest_id: str
    market: str
    strategy: str
    delivery_date: date
    previous_model_age_days: int
    refit_duration_seconds: float
    refit_success: bool
    refit_failure_reason: str | None
    action: str = "refit_hourly"


def attempt_hourly_refit(batch, hourly, residual_model, hs, rs, market, strategy, last_refit):
    """Return a usable hourly replacement and the measured attempt, including failures."""
    seconds = 0.0
    reason = None
    fit: Fit | None = None
    expert = None
    try:
        fit = fit_model(hourly, hs, batch.cutoff)
        seconds = fit.seconds
        expert = predict_day(batch, fit.booster, residual_model, hs, rs)
    except FitFailure as exc:
        fit, seconds, reason = None, exc.seconds, str(exc)
    except Exception as exc:
        fit, reason = None, f"{type(exc).__name__}: {exc}"
    return fit, expert, RefitAttempt(
        cfg.EXPERIMENT_ID, market, strategy, batch.day, (batch.day - last_refit).days,
        seconds, fit is not None, reason,
    )
