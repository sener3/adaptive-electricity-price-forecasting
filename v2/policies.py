"""Chronological replay of the corrected ten-policy comparison."""

from dataclasses import asdict, dataclass, field
import logging
import time

import lightgbm as lgb
import numpy as np

from . import adaptation as adapt
from . import config as cfg
from .evaluation import SUM_FIELDS, aggregate, evaluate_day
from .forecasting import observed_prices, predict_day

log = logging.getLogger(__name__)


@dataclass
class ReplayResult:
    days: list = field(default_factory=list)
    forecasts: list = field(default_factory=list)
    updates: list = field(default_factory=list)
    attempts: list = field(default_factory=list)
    snapshots: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)


def controllers_for(strategy):
    if strategy == "linucb_original":
        return {"original": adapt.DisjointLinUCB(cfg.ORIGINAL_ACTIONS)}
    if strategy in ("linucb_rolling_cp", "linucb_always_aci", "linucb_dual"):
        agents = {"point": adapt.DisjointLinUCB(cfg.POINT_ACTIONS)}
        if strategy == "linucb_dual":
            agents["calibration"] = adapt.DisjointLinUCB(cfg.CALIBRATION_ACTIONS)
        return agents
    return {}


def choose_point(strategy, agents, index, context, feasible, point_feasible):
    details = {}
    if "original" in agents:
        action, details = agents["original"].choose(context, feasible)
    elif "point" in agents:
        action, details = agents["point"].choose(context, point_feasible)
    elif strategy == "rule_based":
        action = adapt.choose_rule(context, feasible)
    else:
        action = adapt.fixed_action(strategy, index, feasible)
    if action == "recalibrate":
        return "keep", action, details
    return action, "keep", details


def replay_strategy(strategy, market, batches, specs, model_texts, warmup):
    if strategy not in cfg.STRATEGIES:
        raise ValueError(f"Unknown policy {strategy}")
    hourly_model, residual_model = (lgb.Booster(model_str=text) for text in model_texts)
    hs, rs = specs
    history = list(warmup.history)
    signals = list(warmup.signals)
    pending: list[adapt.Feedback] = []
    agents = controllers_for(strategy)
    current_weight = 1.0
    current_q = warmup.quantile
    calibration_n = warmup.score_count
    alpha = cfg.TARGET_ALPHA
    last_refit = cfg.WARMUP_START
    last_aci_processed = cfg.WARMUP_END
    result = ReplayResult()
    daily = {}

    for index, batch in enumerate(batches):
        day, cutoff = batch.day, batch.cutoff
        if day != cfg.EVALUATION_DAYS[index] or cutoff != cfg.forecast_cutoff(day):
            raise RuntimeError(f"Out-of-order evaluation delivery batch {market.market}/{day}")
        release = cfg.published(day)
        still_pending = []
        n_updates = 0
        for feedback in pending:
            if feedback.released < cutoff:
                agents[feedback.controller].update(feedback.action, feedback.context, feedback.reward)
                result.updates.append((
                    cfg.EXPERIMENT_ID, market.market, strategy, feedback.day,
                    feedback.controller, feedback.action, feedback.released, day, cutoff, feedback.reward,
                ))
                n_updates += 1
            else:
                still_pending.append(feedback)
        pending = still_pending

        naive = batch.persistence
        expert = predict_day(batch, hourly_model, residual_model, hs, rs)
        context = adapt.context_vector(signals, cutoff, day, expert, naive, current_q, last_refit)
        feasible = adapt.feasible_actions(index, day, last_refit)
        point_feasible = [action for action in cfg.POINT_ACTIONS if action in feasible]

        started = time.perf_counter()
        point, calibration, selection = choose_point(strategy, agents, index, context, feasible, point_feasible)
        choice_seconds = time.perf_counter() - started
        elapsed = choice_seconds if agents or strategy == "rule_based" else 0.0
        alpha_before, weight_before, q_before = alpha, current_weight, current_q
        refit_before = last_refit
        executed_point = point
        attempt = None

        if point == "refit_hourly":
            fit, replacement, attempt = adapt.attempt_hourly_refit(
                batch, market.hourly, residual_model, hs, rs, market.market, strategy, last_refit,
            )
            result.attempts.append(attempt)
            elapsed += attempt.refit_duration_seconds
            log.info("hourly_refit %s", asdict(attempt))
            if fit is None:
                executed_point = "refit_failed_fallback"
            else:
                hourly_model, expert = fit.booster, replacement
                last_refit = day
                result.snapshots.append((day, fit))
        elif point == "reweight":
            started = time.perf_counter()
            current_weight = adapt.hedge_weight(history, cutoff, day)
            elapsed += time.perf_counter() - started

        # The dual calibration controller observes the expert after the point action.
        cal_context = None
        cal_selection = {}
        if "calibration" in agents:
            cal_context = adapt.context_vector(signals, cutoff, day, expert, naive, current_q, last_refit)
            started = time.perf_counter()
            calibration, cal_selection = agents["calibration"].choose(
                cal_context, list(cfg.CALIBRATION_ACTIONS)
            )
            elapsed += time.perf_counter() - started
        elif strategy == "linucb_rolling_cp":
            calibration = "rolling_cp"
        elif strategy == "linucb_always_aci":
            calibration = "recalibrate"

        if calibration != "keep":
            started = time.perf_counter()
            if calibration == "recalibrate":
                alpha, last_aci_processed = adapt.update_aci(signals, cutoff, alpha, last_aci_processed)
            scores = adapt.recent_scores(history, cutoff, day)
            current_q = adapt.finite_sample_quantile(
                scores, alpha if calibration == "recalibrate" else cfg.TARGET_ALPHA
            )
            calibration_n = len(scores)
            elapsed += time.perf_counter() - started
            if calibration_n != cfg.ROLLING_DAYS * cfg.QUARTERS_PER_DAY:
                raise RuntimeError(f"Incomplete rolling calibration at {market.market}/{day}")

        prediction = current_weight * expert + (1.0 - current_weight) * naive
        actual = observed_prices(market.quarter, batch)
        lower, upper, score, miss, sums = evaluate_day(actual, prediction, current_q, elapsed)
        daily[day] = sums
        reward = float(sums[6])

        if "original" in agents:
            selected = calibration if calibration != "keep" else point
            pending.append(adapt.Feedback(day, release, "original", selected, context.copy(), reward))
        if "point" in agents:
            pending.append(adapt.Feedback(day, release, "point", point, context.copy(), reward))
        if "calibration" in agents:
            pending.append(adapt.Feedback(day, release, "calibration", calibration, cal_context.copy(), reward))

        absolute_errors = np.abs(actual - prediction)
        expert_mae = float(np.mean(np.abs(actual - expert)))
        persistence_mae = float(np.mean(np.abs(actual - naive)))
        history.append(adapt.History(day, release, expert_mae, persistence_mae, absolute_errors))
        signals.append(adapt.Signal(day, release, float(absolute_errors.mean()), 1.0 - miss,
                                    float(np.std(actual)), expert_mae, persistence_mae, miss))
        details = {
            "weight_before": weight_before, "weight_after": current_weight,
            "q_before": q_before, "q_after": current_q,
            "last_refit_before": refit_before.isoformat(), "last_refit_after": last_refit.isoformat(),
            "selection": selection, "calibration_selection": cal_selection,
            "feedback_updates_before_decision": n_updates, "pending_feedback": len(pending),
            "training_seconds": attempt.refit_duration_seconds if attempt else 0.0,
        }
        result.days.append(dict(
            backtest_id=cfg.EXPERIMENT_ID, zone=market.market, strategy=strategy,
            delivery_date=day, forecast_cutoff_utc=cutoff, point_action=point,
            calibration_action=calibration, executed_point_action=executed_point,
            alpha_before=alpha_before, alpha_after=alpha, quantile=current_q,
            calibration_n=calibration_n, context=context.tolist(), details=details,
            **dict(zip(SUM_FIELDS, map(float, sums))),
        ))
        for ts, *values in zip(batch.timestamps, actual, expert, naive, prediction, lower, upper, score):
            result.forecasts.append((
                cfg.EXPERIMENT_ID, market.market, strategy, day, cutoff, ts.to_pydatetime(), release,
                *map(float, values),
            ))

    if tuple(daily) != cfg.EVALUATION_DAYS or len(result.forecasts) != cfg.EXPECTED_PER_MARKET:
        raise RuntimeError(f"Incomplete evaluation for {market.market}/{strategy}")
    result.metrics = aggregate(daily, result.attempts)
    return result
