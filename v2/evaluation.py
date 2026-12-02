"""Observation-weighted point and interval metrics and daily runtime reward."""

import numpy as np

from . import config as cfg

SUM_FIELDS = (
    "n_observations", "absolute_error_sum", "squared_error_sum", "interval_score_sum",
    "covered_count", "adaptation_seconds", "reward", "interval_width_sum",
)


def evaluate_day(actual, prediction, half_width, seconds):
    lower, upper = prediction - half_width, prediction + half_width
    covered = (actual >= lower) & (actual <= upper)
    score = (
        upper - lower
        + (2.0 / cfg.TARGET_ALPHA) * np.maximum(lower - actual, 0.0)
        + (2.0 / cfg.TARGET_ALPHA) * np.maximum(actual - upper, 0.0)
    )
    reward = -(float(np.mean(score)) / cfg.LOSS_SCALE + cfg.COST_PER_SECOND * seconds)
    error = actual - prediction
    sums = np.array([len(actual), np.abs(error).sum(), np.square(error).sum(), score.sum(),
                     covered.sum(), seconds, reward, (upper - lower).sum()], dtype=float)
    return lower, upper, score, float((~covered).mean()), sums


def aggregate(daily, attempts):
    days = np.stack(list(daily.values()))
    n, absolute, squared, score, covered, seconds, _, width = days.sum(axis=0)
    durations = [attempt.refit_duration_seconds for attempt in attempts]
    return {
        "n_days": len(days),
        "n_observations": int(n),
        "mae": float(absolute / n),
        "rmse": float(np.sqrt(squared / n)),
        "empirical_coverage": float(covered / n),
        "mean_interval_width": float(width / n),
        "mean_interval_score": float(score / n),
        "cumulative_adaptation_seconds": float(seconds),
        "mean_daily_reward": float(days[:, 6].mean()),
        "refit_attempts": len(attempts),
        "successful_refits": sum(attempt.refit_success for attempt in attempts),
        "mean_refit_seconds": float(np.mean(durations)) if durations else None,
        "median_refit_seconds": float(np.median(durations)) if durations else None,
        "max_refit_seconds": max(durations) if durations else None,
        "p95_refit_seconds": float(np.percentile(durations, 95)) if durations else None,
        "total_refit_seconds": sum(durations, 0.0),
    }
