import logging
import os
import time

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg

from dotenv import load_dotenv
from entsoe import EntsoePandasClient
from entsoe.exceptions import NoMatchingDataError

# 1. CONFIGURATION
load_dotenv()
ENTSOE_API_KEY = os.getenv("ENTSOE_API_KEY")
DATABASE_URL = os.getenv("DATABASE_URL")
START_DATE = "2026-10-13"
END_DATE = "2026-11-01"
MARKETS = {
    "DE_LU": "Europe/Berlin",
    "RO": "Europe/Bucharest",
    "ES": "Europe/Madrid",
}
METRICS = {
    "day_ahead_price": (
        "query_day_ahead_prices",
        "EUR/MWh",
    ),
    "load_forecast": (
        "query_load_forecast",
        "MW",
    ),
    "load_actual": (
        "query_load",
        "MW",
    ),
    "wind_solar_forecast": (
        "query_wind_and_solar_forecast",
        "MW",
    ),
    "generation_actual": (
        "query_generation",
        "MW",
    ),
    "generation_forecast": (
        "query_generation_forecast",
        "MW",
    ),
}
SKIP_COMPLETED_IMPORTS = True
REFRESH_EXISTING_DATA = False
MAX_RETRIES = 3
REQUEST_DELAY_SECONDS = 0.8
QUARTER_HOURLY_START = date(2025, 10, 1)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger("entsoe_ingestion")

# 2. DATABASE SCHEMA
SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS entsoe_observations (
    zone TEXT NOT NULL,
    metric TEXT NOT NULL,
    subseries TEXT NOT NULL,

    timestamp_utc TIMESTAMPTZ NOT NULL,
    resolution_minutes INTEGER NOT NULL,

    value DOUBLE PRECISION NOT NULL,
    unit TEXT NOT NULL,

    first_retrieved_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_retrieved_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    PRIMARY KEY (
        zone,
        metric,
        subseries,
        timestamp_utc,
        resolution_minutes
    )
);

CREATE INDEX IF NOT EXISTS idx_entsoe_zone_metric_time
ON entsoe_observations (zone, metric, timestamp_utc);


CREATE TABLE IF NOT EXISTS entsoe_ingestion_logs (
    id BIGSERIAL PRIMARY KEY,

    zone TEXT NOT NULL,
    metric TEXT NOT NULL,

    period_start TIMESTAMPTZ NOT NULL,
    period_end TIMESTAMPTZ NOT NULL,

    status TEXT NOT NULL CHECK (
        status IN ('success', 'partial', 'no_data', 'error')
    ),

    rows_received INTEGER NOT NULL DEFAULT 0,
    elapsed_seconds DOUBLE PRECISION,

    error_message TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_entsoe_import_resume
ON entsoe_ingestion_logs (
    zone,
    metric,
    period_start,
    period_end,
    status
);


CREATE TABLE IF NOT EXISTS entsoe_observation_revisions (
    id BIGSERIAL PRIMARY KEY,

    zone TEXT NOT NULL,
    metric TEXT NOT NULL,
    subseries TEXT NOT NULL,

    timestamp_utc TIMESTAMPTZ NOT NULL,
    resolution_minutes INTEGER NOT NULL,

    old_value DOUBLE PRECISION NOT NULL,
    new_value DOUBLE PRECISION NOT NULL,

    old_unit TEXT NOT NULL,
    new_unit TEXT NOT NULL,

    detected_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);


CREATE OR REPLACE FUNCTION record_entsoe_revision()
RETURNS TRIGGER AS $$
BEGIN
    IF OLD.value IS DISTINCT FROM NEW.value
       OR OLD.unit IS DISTINCT FROM NEW.unit THEN

        INSERT INTO entsoe_observation_revisions (
            zone,
            metric,
            subseries,
            timestamp_utc,
            resolution_minutes,
            old_value,
            new_value,
            old_unit,
            new_unit
        )
        VALUES (
            OLD.zone,
            OLD.metric,
            OLD.subseries,
            OLD.timestamp_utc,
            OLD.resolution_minutes,
            OLD.value,
            NEW.value,
            OLD.unit,
            NEW.unit
        );
    END IF;

    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_entsoe_observation_revision
ON entsoe_observations;

DROP TRIGGER IF EXISTS trg_entsoe_revision
ON entsoe_observations;

CREATE TRIGGER trg_entsoe_revision
AFTER UPDATE OF value, unit
ON entsoe_observations
FOR EACH ROW
EXECUTE FUNCTION record_entsoe_revision();


CREATE TABLE IF NOT EXISTS forecast_runs (
    id BIGSERIAL PRIMARY KEY,

    zone TEXT NOT NULL,
    model_name TEXT NOT NULL,

    trained_until TIMESTAMPTZ,

    parameters JSONB NOT NULL DEFAULT '{}'::jsonb,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);


CREATE TABLE IF NOT EXISTS forecast_predictions (
    id BIGSERIAL PRIMARY KEY,

    run_id BIGINT NOT NULL
        REFERENCES forecast_runs(id)
        ON DELETE CASCADE,

    target_timestamp_utc TIMESTAMPTZ NOT NULL,

    prediction_eur_mwh DOUBLE PRECISION NOT NULL,
    lower_eur_mwh DOUBLE PRECISION,
    upper_eur_mwh DOUBLE PRECISION,

    generated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    UNIQUE (run_id, target_timestamp_utc),

    CHECK (
        lower_eur_mwh IS NULL
        OR upper_eur_mwh IS NULL
        OR lower_eur_mwh <= upper_eur_mwh
    )
);


CREATE TABLE IF NOT EXISTS adaptation_decisions (
    id BIGSERIAL PRIMARY KEY,

    zone TEXT NOT NULL,
    decision_at TIMESTAMPTZ NOT NULL,

    action TEXT NOT NULL CHECK (
        action IN (
            'hold',
            'recalibrate',
            'update_residual',
            'full_retrain'
        )
    ),

    context JSONB NOT NULL DEFAULT '{}'::jsonb,

    model_run_id BIGINT REFERENCES forecast_runs(id),

    estimated_cost DOUBLE PRECISION,
    realized_cost DOUBLE PRECISION,

    reward DOUBLE PRECISION,
    feedback_at TIMESTAMPTZ,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""

# 3. INITIALIZE DATABASE
def initialize_database(conn):
    logger.info("Initializing database schema...")

    with conn.cursor() as cursor:
        cursor.execute(SCHEMA_SQL)

    conn.commit()

    logger.info("Database schema initialized successfully.")

# 4. GENERATE MONTHLY API WINDOWS
def monthly_windows(start_date, end_date, timezone):
    current = pd.Timestamp(start_date, tz=timezone)
    final = pd.Timestamp(end_date, tz=timezone)

    while current < final:
        next_month = current + pd.offsets.MonthBegin(1)
        window_end = min(next_month, final)

        yield current, window_end

        current = window_end

# 5. FETCH ENTSO-E DATA
def fetch_entsoe_data(client, zone, metric, start, end):
    method_name, _ = METRICS[metric]
    query_method = getattr(client, method_name)

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return query_method(
                zone,
                start=start,
                end=end,
            )

        except NoMatchingDataError:
            return None

        except Exception as error:
            if attempt == MAX_RETRIES:
                raise

            delay = 2 ** attempt

            logger.warning(
                "Request failed: %s / %s / %s "
                "(attempt %s/%s, %s). Retrying in %ss.",
                zone,
                metric,
                start.date(),
                attempt,
                MAX_RETRIES,
                type(error).__name__,
                delay,
            )

            time.sleep(delay)

# 6. NORMALIZE ENTSO-E RESPONSE
def normalize_column_name(column):
    if isinstance(column, tuple):
        return " | ".join(map(str, column))

    return str(column)


def infer_resolution(index):
    """
    Estimate cadence from timestamps.

    This is an observed cadence, not authoritative
    ENTSO-E XML resolution metadata.
    """

    if len(index) < 2:
        return 0

    differences = (
        pd.Series(index.sort_values())
        .diff()
        .dt.total_seconds()
        .div(60)
    )

    differences = differences[
        (differences > 0)
        & (differences <= 1440)
    ]

    if differences.empty:
        return 0

    result = float(differences.mode().min())

    if result.is_integer():
        return int(result)

    return 0


def normalize_data(data, zone, metric, start, end):
    """
    Convert ENTSO-E Series/DataFrames to normalized records.

    Returns:
        records: List of PostgreSQL records
        incomplete: Whether validation detected irregularities
    """

    if isinstance(data, pd.Series):
        frame = data.to_frame(name="default")

    elif isinstance(data, pd.DataFrame):
        frame = data.copy()

    else:
        raise TypeError(
            f"Unsupported ENTSO-E result: {type(data)}"
        )

    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError("Expected DatetimeIndex")

    if frame.index.tz is None:
        raise ValueError("Timezone information is missing")

    frame.index = frame.index.tz_convert("UTC")
    frame = frame.sort_index()

    start_utc = start.tz_convert("UTC")
    end_utc = end.tz_convert("UTC")

    frame = frame[
        (frame.index >= start_utc)
        & (frame.index < end_utc)
    ]

    frame.columns = [
        normalize_column_name(col)
        for col in frame.columns
    ]

    if frame.columns.has_duplicates:
        raise ValueError("Duplicate subseries names detected")

    records = []
    incomplete = False

    timezone = MARKETS[zone]
    unit = METRICS[metric][1]

    available_days = set()

    for column in frame.columns:
        series = pd.to_numeric(
            frame[column],
            errors="coerce",
        )

        series = series.replace(
            [np.inf, -np.inf],
            np.nan,
        ).dropna()

        if series.index.has_duplicates:
            raise ValueError(
                f"Duplicate timestamps: {zone}/{metric}/{column}"
            )

        local_dates = series.index.tz_convert(timezone).date

        # Infer the temporal resolution separately each day.
        for local_day, daily in series.groupby(local_dates):
            resolution = infer_resolution(daily.index)

            if metric == "day_ahead_price":
                available_days.add(local_day)

                if resolution not in (15, 30, 60):
                    incomplete = True

                    logger.warning(
                        "Unknown price resolution: %s %s",
                        zone,
                        local_day,
                    )

                    continue

                if (
                    local_day >= QUARTER_HOURLY_START
                    and resolution != 15
                ):
                    incomplete = True

                    logger.warning(
                        "Expected 15-minute prices: %s %s",
                        zone,
                        local_day,
                    )

                # Validate coverage, including DST transitions.
                day_start = pd.Timestamp(
                    local_day,
                    tz=timezone,
                )

                day_end = pd.Timestamp(
                    local_day + timedelta(days=1),
                    tz=timezone,
                )

                expected_index = pd.date_range(
                    start=day_start,
                    end=day_end,
                    freq=f"{resolution}min",
                    inclusive="left",
                ).tz_convert("UTC")

                if zone == "RO" and local_day == date(2025, 10, 1):
                    excluded_intervals = pd.date_range(
                        start=pd.Timestamp(
                            "2025-10-01 00:15",
                            tz="Europe/Bucharest",
                        ),
                        periods=3,
                        freq="15min",
                    ).tz_convert("UTC")

                    expected_index = expected_index.drop(
                        excluded_intervals
                    )

                if not daily.index.equals(expected_index):
                    incomplete = True

                    logger.warning(
                        "Missing or irregular price intervals: %s %s",
                        zone,
                        local_day,
                    )

            elif resolution == 0:
                incomplete = True

                logger.warning(
                    "Unknown resolution: %s %s %s",
                    zone,
                    metric,
                    local_day,
                )

            for timestamp, value in daily.items():
                observation_resolution = resolution

                # Original XML reports PT60M for this observation.
                if (
                    zone == "RO"
                    and metric == "day_ahead_price"
                    and timestamp == pd.Timestamp(
                        "2025-10-01 00:00",
                        tz="Europe/Bucharest",
                    ).tz_convert("UTC")
                ):
                    observation_resolution = 60

                records.append(
                    (
                        zone,
                        metric,
                        column,
                        timestamp.to_pydatetime(),
                        observation_resolution,
                        float(value),
                        unit,
                    )
                )

    # Detect completely missing delivery days.
    if metric == "day_ahead_price":
        expected_days = pd.date_range(
            start=start,
            end=end,
            freq="D",
            inclusive="left",
        )

        for day in expected_days.date:
            if day not in available_days:
                incomplete = True

                logger.warning(
                    "Missing complete price day: %s %s",
                    zone,
                    day,
                )

    return records, incomplete

# 7. CHECK IMPORT HISTORY
def import_completed(conn, zone, metric, start, end):
    query = """
        SELECT EXISTS (
            SELECT 1
            FROM entsoe_ingestion_logs
            WHERE zone = %s
              AND metric = %s
              AND period_start = %s
              AND period_end = %s
              AND status = 'success'
        );
    """

    with conn.cursor() as cursor:
        cursor.execute(
            query,
            (
                zone,
                metric,
                start.to_pydatetime(),
                end.to_pydatetime(),
            ),
        )

        return cursor.fetchone()[0]

# 8. BULK INSERT INTO POSTGRESQL
def save_observations(conn, records):
    with conn.cursor() as cursor:
        cursor.execute(
            """
            CREATE TEMP TABLE entsoe_stage (
                zone TEXT,
                metric TEXT,
                subseries TEXT,
                timestamp_utc TIMESTAMPTZ,
                resolution_minutes INTEGER,
                value DOUBLE PRECISION,
                unit TEXT
            ) ON COMMIT DROP;
            """
        )

        with cursor.copy(
            """
            COPY entsoe_stage (
                zone,
                metric,
                subseries,
                timestamp_utc,
                resolution_minutes,
                value,
                unit
            )
            FROM STDIN
            """
        ) as copy:
            for record in records:
                copy.write_row(record)

        cursor.execute(
            """
            INSERT INTO entsoe_observations (
                zone,
                metric,
                subseries,
                timestamp_utc,
                resolution_minutes,
                value,
                unit
            )
            SELECT
                zone,
                metric,
                subseries,
                timestamp_utc,
                resolution_minutes,
                value,
                unit
            FROM entsoe_stage
            WHERE TRUE

            ON CONFLICT (
                zone,
                metric,
                subseries,
                timestamp_utc,
                resolution_minutes
            )

            DO UPDATE SET
                value = EXCLUDED.value,
                unit = EXCLUDED.unit,
                last_retrieved_at = NOW();
            """
        )

# 9. INGESTION LOGGING
def save_ingestion_log(
    conn,
    zone,
    metric,
    start,
    end,
    status,
    count,
    elapsed,
    error=None,
):
    query = """
        INSERT INTO entsoe_ingestion_logs (
            zone,
            metric,
            period_start,
            period_end,
            status,
            rows_received,
            elapsed_seconds,
            error_message
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s);
    """

    with conn.cursor() as cursor:
        cursor.execute(
            query,
            (
                zone,
                metric,
                start.to_pydatetime(),
                end.to_pydatetime(),
                status,
                count,
                elapsed,
                str(error)[:2000] if error else None,
            ),
        )

    conn.commit()

# 10. INGEST ONE TIME WINDOW
def ingest_window(
    conn,
    client,
    zone,
    metric,
    start,
    end,
):
    logger.info(
        "Fetching %s | %s | %s -> %s",
        zone,
        metric,
        start.date(),
        end.date(),
    )

    started = time.monotonic()

    try:
        data = fetch_entsoe_data(
            client,
            zone,
            metric,
            start,
            end,
        )

        if data is None or data.empty:
            records = []
            status = "no_data"

        else:
            records, incomplete = normalize_data(
                data,
                zone,
                metric,
                start,
                end,
            )

            if not records:
                status = "no_data"

            else:
                status = "partial" if incomplete else "success"
                save_observations(conn, records)

        conn.commit()

        elapsed = time.monotonic() - started

        save_ingestion_log(
            conn,
            zone,
            metric,
            start,
            end,
            status,
            len(records),
            elapsed,
        )

        logger.info(
            "%s | %s | %s | %s rows | %.1fs",
            zone,
            metric,
            status,
            len(records),
            elapsed,
        )

    except Exception as error:
        conn.rollback()

        elapsed = time.monotonic() - started

        save_ingestion_log(
            conn,
            zone,
            metric,
            start,
            end,
            "error",
            0,
            elapsed,
            error,
        )

        logger.exception(
            "Import failed: %s %s %s",
            zone,
            metric,
            start.date(),
        )

# 11. DATABASE SUMMARY
def print_database_summary(conn):
    query = """
        SELECT
            zone,
            metric,
            resolution_minutes,
            COUNT(*) AS observations
        FROM entsoe_observations
        GROUP BY
            zone,
            metric,
            resolution_minutes
        ORDER BY
            zone,
            metric,
            resolution_minutes;
    """

    with conn.cursor() as cursor:
        cursor.execute(query)
        results = cursor.fetchall()

    logger.info("========== DATABASE SUMMARY ==========")

    for zone, metric, resolution, count in results:
        logger.info(
            "%-6s | %-22s | %3s min | %s rows",
            zone,
            metric,
            resolution,
            count,
        )

    logger.info("======================================")

# 12. MAIN PIPELINE
def main():
    if not ENTSOE_API_KEY:
        raise ValueError(
            "ENTSOE_API_KEY is missing from .env"
        )

    if not DATABASE_URL:
        raise ValueError(
            "DATABASE_URL is missing from .env"
        )

    if date.fromisoformat(START_DATE) >= date.fromisoformat(END_DATE):
        raise ValueError("Invalid study period")

    logger.info("Starting ENTSO-E historical ingestion")

    client = EntsoePandasClient(api_key=ENTSOE_API_KEY)

    with psycopg.connect(DATABASE_URL) as conn:
        initialize_database(conn)

        for zone, timezone in MARKETS.items():
            logger.info("Processing bidding zone: %s", zone)

            for metric in METRICS:
                for start, end in monthly_windows(
                    START_DATE,
                    END_DATE,
                    timezone,
                ):
                    if (
                        SKIP_COMPLETED_IMPORTS
                        and not REFRESH_EXISTING_DATA
                        and import_completed(
                            conn,
                            zone,
                            metric,
                            start,
                            end,
                        )
                    ):
                        logger.info(
                            "Skipping completed import: %s %s %s",
                            zone,
                            metric,
                            start.date(),
                        )

                        continue

                    ingest_window(
                        conn,
                        client,
                        zone,
                        metric,
                        start,
                        end,
                    )

                    time.sleep(REQUEST_DELAY_SECONDS)

        print_database_summary(conn)

    logger.info("ENTSO-E ingestion finished")


if __name__ == "__main__":
    main()
