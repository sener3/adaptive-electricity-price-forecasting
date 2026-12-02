"""Paired circular moving-block bootstrap, Newey–West HAC and Holm correction."""

import math

import numpy as np

from . import config as cfg

METRICS = ("mae", "rmse", "interval_score", "reward")


def nw_hac_p(differences, lags=7):
    """Two-sided HAC-robust z-test of the mean paired daily loss difference."""
    x = np.asarray(differences, dtype=float)
    n = len(x)
    if n < 2:
        return 1.0
    centered = x - x.mean()
    longvar = float(centered @ centered / n)
    for lag in range(1, min(lags, n - 1) + 1):
        covariance = float(centered[lag:] @ centered[:-lag] / n)
        longvar += 2 * (1 - lag / (lags + 1)) * covariance
    se = math.sqrt(max(longvar, 0) / n)
    if se < 1e-12:
        return 1.0 if abs(x.mean()) < 1e-12 else 0.0
    return math.erfc(abs(float(x.mean()) / se) / math.sqrt(2))


def loss_stat(daily, metric, column):
    sums = np.sum(daily, axis=-2)
    ratio = sums[..., column] / sums[..., 0]
    return np.sqrt(ratio) if metric == "rmse" else ratio


def compare_strategies(daily, market):
    if set(daily) != set(cfg.STRATEGIES):
        raise RuntimeError(f"Incomplete policy inventory for paired analysis in {market}")
    days = cfg.EVALUATION_DAYS
    n = len(days)
    arrays = {}
    for strategy, by_day in daily.items():
        if set(by_day) != set(days):
            raise RuntimeError(f"Misaligned evaluation days for {market}/{strategy}")
        array = np.stack([by_day[day] for day in days])
        if not np.isfinite(array).all() or not np.all(array[:, 0] == cfg.QUARTERS_PER_DAY):
            raise RuntimeError(f"Incomplete daily observations for {market}/{strategy}")
        arrays[strategy] = array

    rng = np.random.default_rng(cfg.BOOTSTRAP_SEED + cfg.MARKETS.index(market) + 1)
    blocks = math.ceil(n / cfg.BOOTSTRAP_BLOCK_DAYS)
    starts = rng.integers(0, n, size=(cfg.BOOTSTRAP_DRAWS, blocks))
    offsets = np.arange(cfg.BOOTSTRAP_BLOCK_DAYS)
    boot = ((starts[:, :, None] + offsets[None, None, :]) % n).reshape(cfg.BOOTSTRAP_DRAWS, -1)[:, :n]
    rows = []
    for candidate in cfg.CANDIDATE_POLICIES:
        for baseline in cfg.COMPARATORS:
            if candidate == baseline:
                continue
            lhs, rhs = arrays[candidate], arrays[baseline]
            for metric in METRICS:
                if metric == "reward":
                    diff = lhs[:, 6] - rhs[:, 6]
                    gain = diff.mean()
                    draws = diff[boot].mean(axis=1)
                else:
                    column = {"mae": 1, "rmse": 2, "interval_score": 3}[metric]
                    # RMSE bootstrap uses pooled RMSE; its HAC test uses daily MSE.
                    diff = (rhs[:, column] - lhs[:, column]) / rhs[:, 0]
                    gain = loss_stat(rhs, metric, column) - loss_stat(lhs, metric, column)
                    draws = loss_stat(rhs[boot], metric, column) - loss_stat(lhs[boot], metric, column)
                low, high = np.quantile(draws, [0.025, 0.975])
                rows.append(dict(
                    backtest_id=cfg.EXPERIMENT_ID, zone=market, candidate=candidate, baseline=baseline,
                    metric=metric, mean_gain=float(gain), ci95_low=float(low), ci95_high=float(high),
                    hac_p_value=nw_hac_p(diff), block_days=cfg.BOOTSTRAP_BLOCK_DAYS,
                    bootstrap_draws=cfg.BOOTSTRAP_DRAWS,
                ))
    for metric in METRICS:
        family = sorted((row for row in rows if row["metric"] == metric), key=lambda row: row["hac_p_value"])
        adjusted = 0.0
        for rank, row in enumerate(family):
            adjusted = max(adjusted, min(1.0, (len(family) - rank) * row["hac_p_value"]))
            row["holm_p_value"] = adjusted
    return rows
