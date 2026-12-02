"""Dates, release assumptions and fixed experiment settings."""

from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

SCHEMA = "forecasting_adaptation_v2"
EXPERIMENT_ID = "forecasting_agent_adaptation_v2_summer_2026"
VERSION = "v2.0"
FEATURE_VERSION = "v2"  # Version of the existing source feature build.
MARKET_TIMEZONES = {"DE_LU": "Europe/Berlin", "RO": "Europe/Bucharest", "ES": "Europe/Madrid"}
MARKETS = tuple(MARKET_TIMEZONES)

HOURLY_START = date(2022, 1, 1)
RESIDUAL_START = date(2025, 10, 2)
TRANSITION_DAY = RESIDUAL_START - timedelta(days=1)
TRAIN_END = date(2026, 2, 28)
VALIDATION_START, VALIDATION_END = date(2026, 3, 1), date(2026, 4, 30)
WARMUP_START, WARMUP_END = date(2026, 5, 1), date(2026, 5, 31)
EVAL_START, EVAL_END = date(2026, 6, 1), date(2026, 8, 31)

AUCTION_TIMEZONE = ZoneInfo("Europe/Brussels")
CUTOFF_TIME = time(11)
PUBLICATION_TIME = time(17)
ROLLING_DAYS = 30
RECENT_CONTEXT_DAYS = 14
MIN_REFIT_GAP_DAYS = 7
QUARTERS_PER_DAY = 96
TARGET_ALPHA = 1.0 - 0.90
ACI_GAMMA = 0.02
ACI_MIN, ACI_MAX = 0.01, 0.50
HEDGE_ETA, HEDGE_DISCOUNT, HEDGE_SCALE = 1.0, 0.97, 50.0
LOSS_SCALE, COST_PER_SECOND = 100.0, 0.02
LINUCB_RIDGE, LINUCB_BETA = 1.0, 0.75
THREADS = 2
RANDOM_SEED = 42
BOOTSTRAP_DRAWS, BOOTSTRAP_BLOCK_DAYS, BOOTSTRAP_SEED = 2000, 7, 202609

ORIGINAL_ACTIONS = ("keep", "recalibrate", "reweight", "refit_hourly")
POINT_ACTIONS = ("keep", "reweight", "refit_hourly")
CALIBRATION_ACTIONS = ("keep", "recalibrate")
STRATEGIES = (
    "linucb_original", "linucb_rolling_cp", "linucb_always_aci", "linucb_dual",
    "keep", "always_aci", "always_hedge", "weekly_hourly_refit",
    "monthly_hourly_refit", "rule_based",
)
CANDIDATE_POLICIES = STRATEGIES[:4]
COMPARATORS = ("linucb_original", "keep", "always_aci", "monthly_hourly_refit", "rule_based")


def delivery_days(start: date, end: date) -> tuple[date, ...]:
    return tuple(start + timedelta(days=offset) for offset in range((end - start).days + 1))


def auction_time(day: date, local_time: time) -> datetime:
    return datetime.combine(
        day - timedelta(days=1), local_time, tzinfo=AUCTION_TIMEZONE
    ).astimezone(timezone.utc)


def forecast_cutoff(day: date) -> datetime:
    return auction_time(day, CUTOFF_TIME)


def published(day: date) -> datetime:
    return auction_time(day, PUBLICATION_TIME)


EVALUATION_DAYS = delivery_days(EVAL_START, EVAL_END)
EXPECTED_PER_MARKET = len(EVALUATION_DAYS) * QUARTERS_PER_DAY
EXPECTED_TOTAL = EXPECTED_PER_MARKET * len(MARKETS)
