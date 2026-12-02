"""Read and validate the existing price and predictor histories in PostgreSQL."""

from dataclasses import dataclass
from datetime import date, timedelta
import hashlib
from itertools import chain

import numpy as np
import pandas as pd
from psycopg import sql

from . import config as cfg

PRICE = "target_price_eur_mwh"
RESIDUAL = "target_residual_eur_mwh"
PERSISTENCE = "price_lag_1d_same_quarter"
RELEASE = "label_available_utc"
QUARTER_HOUR = "hour_timestamp_utc"
TIMESTAMP = "timestamp_utc"
CUTOFF = "forecast_cutoff_utc"

# Frozen ordered predictor lists from the original market feature build.
COMMON = (
    "delivery_hour", "day_of_week", "month", "day_of_year", "is_weekend",
    "utc_offset_minutes", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    "doy_sin", "doy_cos", "price_lag_1d_same_hour", "price_lag_7d_same_hour",
    "price_lag_1d_daily_mean", "price_lag_7d_daily_mean",
    "price_rolling_7d_daily_mean", "price_rolling_7d_daily_std",
)
SHARED = (
    "price_lag_2d_same_hour", "price_lag_3d_same_hour", "price_change_1d_vs_2d_same_hour",
    "price_lag_1d_daily_range", "price_lag_1d_daily_std",
    "price_rolling_3d_daily_mean", "price_rolling_3d_daily_std",
)
HOURLY_FEATURES = COMMON + ("hour_occurrence", "is_quarter_hourly_regime") + SHARED
QUARTER_FEATURES = COMMON + (
    "hour_occurrence", "quarter_of_hour", "quarter_sin", "quarter_cos",
    PERSISTENCE, "price_lag_7d_same_quarter",
) + SHARED + (
    "price_lag_2d_same_quarter", "price_lag_3d_same_quarter",
    "price_change_1d_vs_2d_same_quarter", "residual_lag_1d_same_quarter",
    "residual_lag_2d_same_quarter", "residual_lag_7d_same_quarter",
    "price_lag_1d_quarter_daily_range", "price_lag_1d_quarter_daily_std",
)

COLUMNS = {
    "hourly": (TIMESTAMP, "delivery_date", CUTOFF, PRICE, "source_resolution_minutes", *HOURLY_FEATURES),
    "quarter_hourly": (TIMESTAMP, "delivery_date", CUTOFF, QUARTER_HOUR, PRICE, RESIDUAL, *QUARTER_FEATURES),
}


@dataclass(frozen=True)
class MarketData:
    market: str
    hourly: pd.DataFrame
    quarter: pd.DataFrame

    def fingerprint(self, end: date) -> str:
        """Identify the ordered source slice, including features, cutoffs and labels."""
        digest = hashlib.sha256(self.market.encode())
        for frame in (self.hourly, self.quarter):
            subset = frame.loc[frame.delivery_date <= end]
            digest.update(",".join(subset.columns).encode())
            hashes = pd.util.hash_pandas_object(subset, index=False).to_numpy(dtype="<u8")
            digest.update(hashes.tobytes())
        return digest.hexdigest()


def feature_build(conn) -> tuple[int, dict]:
    row = conn.execute(
        "SELECT id, configuration FROM public.feature_builds WHERE feature_version = %s",
        (cfg.FEATURE_VERSION,),
    ).fetchone()
    if row is None:
        raise RuntimeError(f"Missing public feature build {cfg.FEATURE_VERSION!r}")
    build_id, configuration = row
    for name, expected in (
        ("hourly_predictors", HOURLY_FEATURES), ("quarter_hourly_predictors", QUARTER_FEATURES),
    ):
        if configuration.get(name) != list(expected):
            raise RuntimeError(f"Feature build {build_id} has changed {name}")
    if configuration.get("forecast_cutoff") != {
        "day_offset": -1, "hour": cfg.CUTOFF_TIME.hour, "timezone": str(cfg.AUCTION_TIMEZONE),
    }:
        raise RuntimeError(f"Feature build {build_id} has a different forecast cutoff")
    return build_id, configuration


def read_features(conn, build_id: int, market: str, component: str, start: date, end: date):
    columns = COLUMNS[component]
    query = sql.SQL("""
        SELECT {} FROM public.{}
        WHERE build_id = %s AND zone = %s AND delivery_date BETWEEN %s AND %s
        ORDER BY timestamp_utc
    """).format(sql.SQL(", ").join(map(sql.Identifier, columns)),
                sql.Identifier(f"model_features_{component}"))
    frame = pd.DataFrame.from_records(
        conn.execute(query, (build_id, market, start, end)).fetchall(), columns=columns
    )
    for column in (TIMESTAMP, CUTOFF, QUARTER_HOUR):
        if column in frame:
            frame[column] = pd.to_datetime(frame[column], utc=True).dt.as_unit("ns")
    frame["delivery_date"] = pd.to_datetime(frame["delivery_date"]).dt.date
    frame[RELEASE] = pd.to_datetime(frame.delivery_date.map(cfg.published), utc=True)
    return frame


def validate_calendar(frame: pd.DataFrame, market: str, start: date, end: date, minutes: int):
    tz = cfg.MARKET_TIMEZONES[market]
    days = cfg.delivery_days(start, end)
    expected = pd.date_range(start=pd.Timestamp(start, tz=tz),
                             end=pd.Timestamp(end + timedelta(days=1), tz=tz),
                             freq=f"{minutes}min", inclusive="left")
    if minutes == 60:
        expected = expected[expected.date != cfg.TRANSITION_DAY]
    actual = pd.DatetimeIndex(frame[TIMESTAMP])
    if not actual.equals(expected.tz_convert("UTC").as_unit("ns")):
        missing = expected.tz_convert("UTC").difference(actual)
        unexpected = actual.difference(expected.tz_convert("UTC"))
        raise RuntimeError(
            f"{market}/{minutes}min {start}–{end}: expected {len(expected)} timestamps, "
            f"got {len(actual)}; missing {list(missing[:4])}, unexpected {list(unexpected[:4])}"
        )
    if not np.array_equal(frame.delivery_date, expected.date):
        raise RuntimeError(f"{market}/{minutes}min: incorrect local delivery dates")
    cutoffs = pd.to_datetime(frame.delivery_date.map({day: cfg.forecast_cutoff(day) for day in days}), utc=True)
    if not (frame[CUTOFF].eq(cutoffs) & frame[CUTOFF].lt(frame[RELEASE])).all():
        raise RuntimeError(f"{market}/{minutes}min: invalid cutoff or label release")
    # The freshest price/residual inputs can come from D-1 delivery. Its
    # auction is published on D-2, strictly before the D-1 prediction cutoff.
    previous = pd.to_datetime(
        frame.delivery_date.map({day: cfg.published(day - timedelta(days=1)) for day in days}),
        utc=True,
    )
    if not previous.lt(frame[CUTOFF]).all():
        raise RuntimeError(f"{market}/{minutes}min: previous-day lag release exceeds cutoff")


def verify_features(frame, predictors, labels, market, component):
    for column in chain(predictors, labels):
        values = pd.to_numeric(frame[column], errors="raise").astype(float)
        if np.isinf(values).any() or (column in labels and values.isna().any()):
            raise RuntimeError(f"{market}/{component}: invalid values for {column}")
        if column in predictors and values.isna().all():
            raise RuntimeError(f"{market}/{component}: unavailable predictor {column}")
        frame[column] = values


def validate_targets(hourly, quarter, market):
    post = hourly.delivery_date >= cfg.RESIDUAL_START
    if not np.array_equal(hourly.source_resolution_minutes, np.where(post, 15, 60)):
        raise RuntimeError(f"{market}: incorrect hourly target source resolution")
    if not quarter[QUARTER_HOUR].eq(quarter[TIMESTAMP].dt.floor("h")).all():
        raise RuntimeError(f"{market}: incorrect quarter-hour to hour mapping")
    prices = quarter.groupby(QUARTER_HOUR)[PRICE]
    if not prices.size().eq(4).all():
        raise RuntimeError(f"{market}: each UTC hour requires four native quarter-hour rows")
    means = prices.mean()
    post_targets = hourly.loc[post].set_index(TIMESTAMP)[PRICE]
    if not means.index.equals(post_targets.index) or not np.allclose(
        means, post_targets, rtol=0, atol=1e-8
    ):
        raise RuntimeError(f"{market}: hourly targets disagree with native quarter-hour means")
    expected = quarter[PRICE] - quarter[QUARTER_HOUR].map(means)
    if not np.allclose(quarter[RESIDUAL], expected, rtol=0, atol=1e-8):
        raise RuntimeError(f"{market}: residual target disagrees with price minus hourly mean")
    train = quarter.delivery_date <= cfg.TRAIN_END
    if not np.any(np.abs(expected[train]) > 1e-8):
        raise RuntimeError(f"{market}: residual training history has no intra-hour price variation")


def load_market(conn, build_id: int, market: str, end: date) -> MarketData:
    hourly = read_features(conn, build_id, market, "hourly", cfg.HOURLY_START, end)
    quarter = read_features(conn, build_id, market, "quarter_hourly", cfg.RESIDUAL_START, end)
    validate_calendar(hourly, market, cfg.HOURLY_START, end, 60)
    validate_calendar(quarter, market, cfg.RESIDUAL_START, end, 15)
    verify_features(hourly, HOURLY_FEATURES, (PRICE,), market, "hourly")
    verify_features(quarter, QUARTER_FEATURES, (PRICE, RESIDUAL), market, "quarter_hourly")
    validate_targets(hourly, quarter, market)
    # Early historical lags and DST-mismatched lags may legitimately be missing.
    if quarter.loc[quarter.delivery_date >= cfg.WARMUP_START, PERSISTENCE].isna().any():
        raise RuntimeError(f"{market}: missing May or summer D-1 persistence input")
    return MarketData(market, hourly, quarter)
