"""Daily point forecasts and the independent outcome stream used for scoring."""

from dataclasses import dataclass
from datetime import date, datetime
from collections.abc import Iterator

import numpy as np
import pandas as pd

from . import config as cfg
from .data import CUTOFF, HOURLY_FEATURES, PERSISTENCE, PRICE, QUARTER_FEATURES, QUARTER_HOUR, TIMESTAMP
from .training import centered_prices, feature_matrix


@dataclass(frozen=True)
class ForecastDay:
    day: date
    cutoff: datetime
    timestamps: pd.DatetimeIndex
    hourly: pd.DataFrame
    quarter: pd.DataFrame
    persistence: np.ndarray


def delivery_batches(market, start, end) -> Iterator[ForecastDay]:
    quarter = market.quarter.loc[market.quarter.delivery_date.between(start, end)]
    hourly = market.hourly.loc[market.hourly.delivery_date.between(start, end)]
    hdays = dict(tuple(hourly.groupby("delivery_date")))
    qdays = tuple(quarter.groupby("delivery_date", sort=True))
    if tuple(day for day, _ in qdays) != cfg.delivery_days(start, end):
        raise RuntimeError(f"Incomplete delivery calendar for {market.market} {start}–{end}")
    for day, qday in qdays:
        hday = hdays[day]
        cutoff = cfg.forecast_cutoff(day)
        if (len(qday) != cfg.QUARTERS_PER_DAY or not qday[CUTOFF].eq(cutoff).all()
                or not hday[CUTOFF].eq(cutoff).all() or not cutoff < cfg.published(day)):
            raise RuntimeError(f"Incomplete or misaligned delivery inputs for {market.market}/{day}")
        yield ForecastDay(
            day, cutoff, pd.DatetimeIndex(qday[TIMESTAMP]),
            hday[[TIMESTAMP, *HOURLY_FEATURES]],
            qday[[QUARTER_HOUR, *QUARTER_FEATURES]],
            qday[PERSISTENCE].to_numpy(float),
        )


def predict_day(batch: ForecastDay, hourly_model, residual_model, hourly_spec, residual_spec):
    hourly = hourly_model.predict(
        feature_matrix(batch.hourly, hourly_spec.features), num_threads=cfg.THREADS,
    )
    residual = residual_model.predict(
        feature_matrix(batch.quarter, residual_spec.features), num_threads=cfg.THREADS,
    )
    groups, hours = pd.factorize(batch.quarter[QUARTER_HOUR], sort=False)
    by_hour = pd.Series(hourly, index=batch.hourly[TIMESTAMP])
    levels = by_hour.reindex(hours).to_numpy(float)
    if len(levels) != len(hourly) or not np.isfinite(levels).all() or not np.isfinite(residual).all():
        raise RuntimeError(f"Invalid component predictions for {batch.day}")
    prediction = centered_prices(levels[groups], groups, residual)
    counts = np.bincount(groups)
    if (not np.isfinite(prediction).all() or not np.allclose(
        np.bincount(groups, weights=prediction) / counts, levels, rtol=0, atol=1e-7
    )):
        raise RuntimeError(f"Invalid or incoherent price predictions for {batch.day}")
    return prediction



def observed_prices(quarter, batch: ForecastDay):
    """Offline scoring only, once that batch's prediction is fixed."""
    outcome = quarter.loc[quarter[TIMESTAMP].isin(batch.timestamps), [TIMESTAMP, PRICE]]
    if not pd.DatetimeIndex(outcome[TIMESTAMP]).equals(batch.timestamps):
        raise RuntimeError(f"Misaligned scoring labels for {batch.day}")
    return outcome[PRICE].to_numpy(float)
