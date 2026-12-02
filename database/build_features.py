import os

# Limit numerical-library CPU usage on the Mac.
for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "2"

import logging
import argparse
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg

from dotenv import load_dotenv
from psycopg import sql
from psycopg.types.json import Jsonb


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv()

DATABASE_URL = os.environ["DATABASE_URL"]

SOURCE_VERSION = "v1"
TARGET_VERSION = "v2"

MARKETS = {
    "DE_LU": "Europe/Berlin",
    "RO": "Europe/Bucharest",
    "ES": "Europe/Madrid",
}

EXPECTED_HOURLY_ROWS = 41_591
EXPECTED_QUARTER_ROWS = 34_944

HOURLY_TABLE = "model_features_hourly"
QUARTER_TABLE = "model_features_quarter_hourly"


# ============================================================
# 2. NEW FEATURE DEFINITIONS
# ============================================================

# Shared between the hourly and quarter-hourly models.

SHARED_FEATURES = (
    "price_lag_2d_same_hour",
    "price_lag_3d_same_hour",
    "price_change_1d_vs_2d_same_hour",
    "price_lag_1d_daily_range",
    "price_lag_1d_daily_std",
    "price_rolling_3d_daily_mean",
    "price_rolling_3d_daily_std",
)

# Additional features only for the quarter-hourly model.

QUARTER_FEATURES = (
    "price_lag_2d_same_quarter",
    "price_lag_3d_same_quarter",
    "price_change_1d_vs_2d_same_quarter",
    "residual_lag_1d_same_quarter",
    "residual_lag_2d_same_quarter",
    "residual_lag_7d_same_quarter",
    "price_lag_1d_quarter_daily_range",
    "price_lag_1d_quarter_daily_std",
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)

logger = logging.getLogger("feature_engineering_v2")


# ============================================================
# 3. DATABASE HELPERS
# ============================================================

def get_feature_build(conn, version):
    return conn.execute(
        """
        SELECT id, configuration
        FROM feature_builds
        WHERE feature_version = %s
        """,
        (version,),
    ).fetchone()


def get_writable_columns(conn, table):
    """
    Discover writable table columns.

    Exclude:
    - Auto-generated identity columns
    - Generated expressions
    - The serial/identity primary key named id
    """

    rows = conn.execute(
        """
        SELECT
            column_name,
            is_identity,
            is_generated
        FROM information_schema.columns
        WHERE table_schema = current_schema()
          AND table_name = %s
        ORDER BY ordinal_position
        """,
        (table,),
    ).fetchall()

    if not rows:
        raise RuntimeError(
            f"Table not found: {table}"
        )

    return [
        name
        for name, is_identity, is_generated in rows
        if (
            name != "id"
            and is_identity == "NO"
            and is_generated == "NEVER"
        )
    ]


def select_dataframe(conn, query, params):
    """
    Read PostgreSQL results into Pandas.

    Only the required columns are fetched.
    """

    with conn.cursor() as cursor:
        cursor.execute(query, params)

        columns = [
            item.name
            for item in cursor.description
        ]

        rows = cursor.fetchall()

    return pd.DataFrame(
        rows,
        columns=columns,
    )


# ============================================================
# 4. ADD NEW POSTGRESQL COLUMNS
# ============================================================

def ensure_feature_columns(conn):
    """
    Add nullable feature columns.

    Existing V1 rows remain unchanged.
    """

    tables = (
        (HOURLY_TABLE, SHARED_FEATURES),
        (
            QUARTER_TABLE,
            SHARED_FEATURES + QUARTER_FEATURES,
        ),
    )

    with conn.cursor() as cursor:
        for table, features in tables:
            for feature in features:

                query = sql.SQL(
                    """
                    ALTER TABLE {}
                    ADD COLUMN IF NOT EXISTS {}
                    DOUBLE PRECISION
                    """
                ).format(
                    sql.Identifier(table),
                    sql.Identifier(feature),
                )

                cursor.execute(query)

    logger.info(
        "Required V2 feature columns are available"
    )


# ============================================================
# 5. CREATE V2 FEATURE CONFIGURATION
# ============================================================

def make_v2_configuration(
    source_configuration,
    source_build_id,
):
    config = dict(source_configuration)

    feature_groups = {
        "hourly_predictors": SHARED_FEATURES,
        "quarter_hourly_predictors": (
            SHARED_FEATURES + QUARTER_FEATURES
        ),
    }

    for key, additional in feature_groups.items():
        current = config.get(key)

        if (
            not isinstance(current, list)
            or not current
            or len(current) != len(set(current))
        ):
            raise ValueError(
                f"Invalid source predictor list: {key}"
            )

        config[key] = list(
            dict.fromkeys(
                current + list(additional)
            )
        )

    config["source_feature_version"] = (
        SOURCE_VERSION
    )

    config["source_feature_build_id"] = (
        source_build_id
    )

    if "feature_version" in config:
        config["feature_version"] = TARGET_VERSION

    config["v2_methodology"] = {
        "source": "validated v1 feature rows",

        "temporal_alignment": (
            "Local delivery dates and local hours"
        ),

        "historical_window": (
            "Only previous delivery days"
        ),

        "dst_fall_handling": (
            "Average repeated historical local-hour "
            "or local-quarter observations"
        ),

        "dst_spring_handling": (
            "Missing historical slots remain NULL"
        ),

        "rolling_window": (
            "Three consecutive previous calendar days"
        ),

        "rolling_missing_policy": (
            "Require all three prior daily means"
        ),

        "rolling_std_definition": (
            "Population standard deviation of "
            "three previous daily means"
        ),

        "daily_std_definition": (
            "Population standard deviation of "
            "all prices in a previous local day"
        ),

        "quarter_residual_definition": (
            "Historical quarter-hour price minus "
            "historical realized hourly mean"
        ),

        "current_target_leakage": False,
    }

    return config


# ============================================================
# 6. REGISTER THE NEW FEATURE BUILD
# ============================================================

def clone_feature_build(
    conn,
    source_build_id,
    configuration,
):
    """
    Clone source metadata while replacing the feature
    version and predictor configuration.

    This accommodates additional metadata columns in
    the existing feature_builds table.
    """

    fields = get_writable_columns(
        conn,
        "feature_builds",
    )

    if not {
        "feature_version",
        "configuration",
    }.issubset(fields):

        raise RuntimeError(
            "Unexpected feature_builds schema"
        )

    expressions = []
    parameters = []

    for field in fields:

        if field in ("created_at", "updated_at"):
            expressions.append(
                sql.SQL("NOW()")
            )

        elif field == "feature_version":
            expressions.append(
                sql.Placeholder()
            )

            parameters.append(
                TARGET_VERSION
            )

        elif field == "configuration":
            expressions.append(
                sql.Placeholder()
            )

            parameters.append(
                Jsonb(configuration)
            )

        else:
            expressions.append(
                sql.SQL("source.{}").format(
                    sql.Identifier(field)
                )
            )

    query = sql.SQL(
        """
        INSERT INTO feature_builds ({})
        SELECT {}
        FROM feature_builds AS source
        WHERE source.id = %s
        RETURNING id
        """
    ).format(
        sql.SQL(", ").join(
            map(sql.Identifier, fields)
        ),
        sql.SQL(", ").join(expressions),
    )

    row = conn.execute(
        query,
        (*parameters, source_build_id),
    ).fetchone()

    if row is None:
        raise RuntimeError(
            "Could not create V2 feature build"
        )

    return row[0]


# ============================================================
# 7. COPY VALIDATED V1 ROWS
# ============================================================

def copy_feature_rows(
    conn,
    table,
    source_build_id,
    target_build_id,
):
    """
    Copy existing V1 rows entirely inside PostgreSQL.

    Only build_id changes. Targets and existing
    predictor values are preserved.
    """

    fields = [
        column
        for column in get_writable_columns(
            conn,
            table,
        )
        if column != "build_id"
    ]

    columns = (
        [sql.Identifier("build_id")]
        + list(map(sql.Identifier, fields))
    )

    expressions = [
        sql.SQL("source.{}").format(
            sql.Identifier(field)
        )
        for field in fields
    ]

    query = sql.SQL(
        """
        INSERT INTO {} ({})
        SELECT {}, {}
        FROM {} AS source
        WHERE source.build_id = %s
        """
    ).format(
        sql.Identifier(table),
        sql.SQL(", ").join(columns),
        sql.Placeholder(),
        sql.SQL(", ").join(expressions),
        sql.Identifier(table),
    )

    with conn.cursor() as cursor:
        cursor.execute(
            query,
            (
                target_build_id,
                source_build_id,
            ),
        )

        return cursor.rowcount


# ============================================================
# 8. READ HISTORICAL MARKET FEATURES
# ============================================================

def load_market(
    conn,
    source_build_id,
    zone,
):
    hourly = select_dataframe(
        conn,
        """
        SELECT
            timestamp_utc,
            delivery_date,
            delivery_hour,
            target_price_eur_mwh,
            price_lag_1d_same_hour

        FROM model_features_hourly
        WHERE build_id = %s
          AND zone = %s

        ORDER BY timestamp_utc
        """,
        (source_build_id, zone),
    )

    quarter = select_dataframe(
        conn,
        """
        SELECT
            timestamp_utc,
            hour_timestamp_utc,
            delivery_date,
            delivery_hour,
            quarter_of_hour,
            target_price_eur_mwh,
            target_residual_eur_mwh,
            price_lag_1d_same_quarter

        FROM model_features_quarter_hourly
        WHERE build_id = %s
          AND zone = %s

        ORDER BY timestamp_utc
        """,
        (source_build_id, zone),
    )

    if len(hourly) != EXPECTED_HOURLY_ROWS:
        raise RuntimeError(
            f"{zone}: expected "
            f"{EXPECTED_HOURLY_ROWS} hourly rows, "
            f"found {len(hourly)}"
        )

    if len(quarter) != EXPECTED_QUARTER_ROWS:
        raise RuntimeError(
            f"{zone}: expected "
            f"{EXPECTED_QUARTER_ROWS} quarter rows, "
            f"found {len(quarter)}"
        )

    for frame in (hourly, quarter):

        frame["timestamp_utc"] = (
            pd.to_datetime(
                frame["timestamp_utc"],
                utc=True,
            )
        )

        frame["delivery_date"] = (
            pd.to_datetime(
                frame["delivery_date"]
            ).dt.normalize()
        )

        if frame["timestamp_utc"].duplicated().any():
            raise RuntimeError(
                f"{zone}: duplicate UTC timestamps"
            )

        local = frame[
            "timestamp_utc"
        ].dt.tz_convert(
            MARKETS[zone]
        )

        if not (
            local.dt.date
            == frame["delivery_date"].dt.date
        ).all():

            raise RuntimeError(
                f"{zone}: invalid local delivery dates"
            )

        if not (
            local.dt.hour
            == frame["delivery_hour"]
        ).all():

            raise RuntimeError(
                f"{zone}: invalid local delivery hours"
            )

    quarter["hour_timestamp_utc"] = (
        pd.to_datetime(
            quarter["hour_timestamp_utc"],
            utc=True,
        )
    )

    if not (
        quarter["timestamp_utc"].dt.floor("h")
        == quarter["hour_timestamp_utc"]
    ).all():

        raise RuntimeError(
            f"{zone}: invalid quarter-hour grouping"
        )

    counts = quarter.groupby(
        "hour_timestamp_utc"
    ).size()

    if not counts.eq(4).all():
        raise RuntimeError(
            f"{zone}: incomplete hourly groups"
        )

    return hourly, quarter


# ============================================================
# 9. HISTORICAL LOOKUP HELPERS
# ============================================================

def hourly_lag(frame, lookup, days):
    """
    Match the same local delivery hour N days earlier.

    The lookup groups repeated historical DST hours
    using their mean, avoiding ambiguous timestamps.
    """

    previous_dates = (
        frame["delivery_date"]
        - pd.Timedelta(days=days)
    )

    keys = pd.MultiIndex.from_arrays(
        [
            previous_dates,
            frame["delivery_hour"],
        ],
        names=lookup.index.names,
    )

    return lookup.reindex(
        keys
    ).to_numpy(dtype="float64")


def quarter_lag(frame, lookup, days):
    """
    Match the same local hour and quarter N days ago.
    """

    previous_dates = (
        frame["delivery_date"]
        - pd.Timedelta(days=days)
    )

    keys = pd.MultiIndex.from_arrays(
        [
            previous_dates,
            frame["delivery_hour"],
            frame["quarter_of_hour"],
        ],
        names=lookup.index.names,
    )

    return lookup.reindex(
        keys
    ).to_numpy(dtype="float64")


def daily_lag(frame, daily_series, days):
    previous_dates = (
        frame["delivery_date"]
        - pd.Timedelta(days=days)
    )

    return daily_series.reindex(
        previous_dates
    ).to_numpy(dtype="float64")


# ============================================================
# 10. CREATE HOURLY FEATURES
# ============================================================

def calculate_hourly_features(hourly):

    historical_prices = (
        hourly["target_price_eur_mwh"]
        .astype("float64")
    )

    # Average prices for the same local hour.
    # Handles repeated autumn DST hours.

    hourly_lookup = (
        hourly.assign(
            price=historical_prices
        )
        .groupby(
            [
                "delivery_date",
                "delivery_hour",
            ]
        )["price"]
        .mean()
    )

    # Historical day-level statistics.

    daily = (
        hourly.assign(
            price=historical_prices
        )
        .groupby("delivery_date")["price"]
    )

    daily_mean = daily.mean()

    daily_std = daily.std(
        ddof=0
    )

    daily_range = (
        daily.max()
        - daily.min()
    )

    result = pd.DataFrame({
        "timestamp_utc": hourly["timestamp_utc"]
    })

    # --------------------------------------------------------
    # Price lags: D-2 and D-3
    # --------------------------------------------------------

    result["price_lag_2d_same_hour"] = (
        hourly_lag(
            hourly,
            hourly_lookup,
            2,
        )
    )

    result["price_lag_3d_same_hour"] = (
        hourly_lag(
            hourly,
            hourly_lookup,
            3,
        )
    )

    # --------------------------------------------------------
    # Short-term price change
    # --------------------------------------------------------

    previous_day = (
        hourly["price_lag_1d_same_hour"]
        .to_numpy(dtype=float)
    )

    result["price_change_1d_vs_2d_same_hour"] = (
        previous_day
        - result[
            "price_lag_2d_same_hour"
        ].to_numpy(dtype=float)
    )

    # --------------------------------------------------------
    # Previous-day price volatility
    # --------------------------------------------------------

    result["price_lag_1d_daily_range"] = (
        daily_lag(
            hourly,
            daily_range,
            1,
        )
    )

    result["price_lag_1d_daily_std"] = (
        daily_lag(
            hourly,
            daily_std,
            1,
        )
    )

    # --------------------------------------------------------
    # Rolling three-day statistics
    #
    # Only D-1, D-2 and D-3 daily means.
    # Require all three days to exist.
    # --------------------------------------------------------

    previous_means = np.stack([
        daily_lag(hourly, daily_mean, 1),
        daily_lag(hourly, daily_mean, 2),
        daily_lag(hourly, daily_mean, 3),
    ])

    complete = np.isfinite(
        previous_means
    ).all(axis=0)

    rolling_mean = np.full(
        len(hourly),
        np.nan,
    )

    rolling_std = np.full(
        len(hourly),
        np.nan,
    )

    rolling_mean[complete] = (
        previous_means[:, complete]
        .mean(axis=0)
    )

    rolling_std[complete] = (
        previous_means[:, complete]
        .std(axis=0, ddof=0)
    )

    result["price_rolling_3d_daily_mean"] = (
        rolling_mean
    )

    result["price_rolling_3d_daily_std"] = (
        rolling_std
    )

    return result


# ============================================================
# 11. CREATE QUARTER-HOURLY FEATURES
# ============================================================

def calculate_quarter_features(quarter):

    prices = (
        quarter["target_price_eur_mwh"]
        .astype("float64")
    )

    residuals = (
        quarter["target_residual_eur_mwh"]
        .astype("float64")
    )

    keys = [
        "delivery_date",
        "delivery_hour",
        "quarter_of_hour",
    ]

    # Same local quarter-hour historical prices.

    price_lookup = (
        quarter.assign(
            price=prices
        )
        .groupby(keys)["price"]
        .mean()
    )

    # Same local quarter-hour historical residuals.

    residual_lookup = (
        quarter.assign(
            residual=residuals
        )
        .groupby(keys)["residual"]
        .mean()
    )

    daily = (
        quarter.assign(
            price=prices
        )
        .groupby("delivery_date")["price"]
    )

    daily_range = (
        daily.max()
        - daily.min()
    )

    daily_std = daily.std(
        ddof=0
    )

    result = pd.DataFrame({
        "timestamp_utc": quarter["timestamp_utc"]
    })

    # --------------------------------------------------------
    # Additional quarter-hourly price lags
    # --------------------------------------------------------

    result["price_lag_2d_same_quarter"] = (
        quarter_lag(
            quarter,
            price_lookup,
            2,
        )
    )

    result["price_lag_3d_same_quarter"] = (
        quarter_lag(
            quarter,
            price_lookup,
            3,
        )
    )

    # --------------------------------------------------------
    # Price change D-1 vs D-2
    # --------------------------------------------------------

    previous_day = (
        quarter["price_lag_1d_same_quarter"]
        .to_numpy(dtype=float)
    )

    result[
        "price_change_1d_vs_2d_same_quarter"
    ] = (
        previous_day
        - result[
            "price_lag_2d_same_quarter"
        ].to_numpy(dtype=float)
    )

    # --------------------------------------------------------
    # Historical intra-hour residual patterns
    # --------------------------------------------------------

    for lag in (1, 2, 7):

        feature = (
            f"residual_lag_{lag}d_same_quarter"
        )

        result[feature] = quarter_lag(
            quarter,
            residual_lookup,
            lag,
        )

    # --------------------------------------------------------
    # Previous-day quarter-price volatility
    # --------------------------------------------------------

    result[
        "price_lag_1d_quarter_daily_range"
    ] = daily_lag(
        quarter,
        daily_range,
        1,
    )

    result[
        "price_lag_1d_quarter_daily_std"
    ] = daily_lag(
        quarter,
        daily_std,
        1,
    )

    return result


# ============================================================
# 12. CREATE TEMPORARY STAGING TABLES
# ============================================================

def create_staging_tables(conn):

    configurations = (
        ("tmp_v2_hour", SHARED_FEATURES),
        ("tmp_v2_quarter", QUARTER_FEATURES),
    )

    with conn.cursor() as cursor:

        for table, columns in configurations:

            definitions = [
                sql.SQL(
                    "timestamp_utc TIMESTAMPTZ PRIMARY KEY"
                )
            ]

            definitions.extend(
                sql.SQL(
                    "{} DOUBLE PRECISION"
                ).format(
                    sql.Identifier(column)
                )
                for column in columns
            )

            query = sql.SQL(
                """
                CREATE TEMP TABLE {} ({})
                ON COMMIT DROP
                """
            ).format(
                sql.Identifier(table),
                sql.SQL(", ").join(definitions),
            )

            cursor.execute(query)


# ============================================================
# 13. COPY CALCULATED FEATURES INTO STAGING
# ============================================================

def stage_features(
    conn,
    table,
    feature_names,
    dataframe,
):
    columns = (
        "timestamp_utc",
        *feature_names,
    )

    if not dataframe[
        "timestamp_utc"
    ].is_unique:

        raise ValueError(
            f"Duplicate staging timestamps: {table}"
        )

    copy_statement = sql.SQL(
        """
        COPY {} ({})
        FROM STDIN
        """
    ).format(
        sql.Identifier(table),
        sql.SQL(", ").join(
            map(sql.Identifier, columns)
        ),
    )

    with conn.cursor() as cursor:

        cursor.execute(
            sql.SQL(
                "TRUNCATE {}"
            ).format(
                sql.Identifier(table)
            )
        )

        with cursor.copy(copy_statement) as copy:

            rows = dataframe[
                list(columns)
            ].itertuples(
                index=False,
                name=None,
            )

            for row in rows:

                timestamp = (
                    row[0].to_pydatetime()
                )

                values = [
                    None if pd.isna(value)
                    else float(value)
                    for value in row[1:]
                ]

                copy.write_row(
                    (timestamp, *values)
                )


# ============================================================
# 14. UPDATE HOURLY V2 RECORDS
# ============================================================

def update_hourly_v2(
    conn,
    zone,
    build_id,
    expected_count,
):
    assignments = [
        sql.SQL(
            "{} = stage.{}"
        ).format(
            sql.Identifier(field),
            sql.Identifier(field),
        )
        for field in SHARED_FEATURES
    ]

    statement = sql.SQL(
        """
        UPDATE model_features_hourly AS dst
        SET {}
        FROM tmp_v2_hour AS stage
        WHERE dst.build_id = %s
          AND dst.zone = %s
          AND dst.timestamp_utc = stage.timestamp_utc
        """
    ).format(
        sql.SQL(", ").join(assignments)
    )

    with conn.cursor() as cursor:

        cursor.execute(
            statement,
            (build_id, zone),
        )

        if cursor.rowcount != expected_count:

            raise RuntimeError(
                f"{zone}: updated "
                f"{cursor.rowcount} hourly records; "
                f"expected {expected_count}"
            )


# ============================================================
# 15. UPDATE QUARTER-HOURLY V2 RECORDS
# ============================================================

def update_quarter_v2(
    conn,
    zone,
    build_id,
    expected_count,
):
    # Shared predictors come from the corresponding
    # V2 hourly feature row.

    shared = [
        sql.SQL(
            "{} = hour.{}"
        ).format(
            sql.Identifier(field),
            sql.Identifier(field),
        )
        for field in SHARED_FEATURES
    ]

    # Quarter-specific predictors come from staging.

    quarter_specific = [
        sql.SQL(
            "{} = stage.{}"
        ).format(
            sql.Identifier(field),
            sql.Identifier(field),
        )
        for field in QUARTER_FEATURES
    ]

    assignments = (
        shared + quarter_specific
    )

    statement = sql.SQL(
        """
        UPDATE model_features_quarter_hourly AS dst
        SET {}
        FROM tmp_v2_quarter AS stage,
             model_features_hourly AS hour

        WHERE dst.build_id = %s
          AND dst.zone = %s

          AND dst.timestamp_utc = stage.timestamp_utc

          AND hour.build_id = dst.build_id
          AND hour.zone = dst.zone

          AND hour.timestamp_utc = dst.hour_timestamp_utc
        """
    ).format(
        sql.SQL(", ").join(assignments)
    )

    with conn.cursor() as cursor:

        cursor.execute(
            statement,
            (build_id, zone),
        )

        if cursor.rowcount != expected_count:

            raise RuntimeError(
                f"{zone}: updated "
                f"{cursor.rowcount} quarter records; "
                f"expected {expected_count}"
            )


# ============================================================
# 16. VALIDATE THE NEW FEATURE BUILD
# ============================================================

def validate_market(
    conn,
    zone,
    source_build_id,
    target_build_id,
):
    configurations = (
        (
            HOURLY_TABLE,
            EXPECTED_HOURLY_ROWS,
            SHARED_FEATURES,
        ),
        (
            QUARTER_TABLE,
            EXPECTED_QUARTER_ROWS,
            SHARED_FEATURES + QUARTER_FEATURES,
        ),
    )

    for table, expected, features in configurations:

        count_query = sql.SQL(
            """
            SELECT COUNT(*)
            FROM {}
            WHERE build_id = %s
              AND zone = %s
            """
        ).format(
            sql.Identifier(table)
        )

        count = conn.execute(
            count_query,
            (target_build_id, zone),
        ).fetchone()[0]

        if count != expected:
            raise RuntimeError(
                f"{zone}/{table}: unexpected row count"
            )

        # Verify copied target prices against v1.

        target_query = sql.SQL(
            """
            SELECT COUNT(*)
            FROM {} AS dst
            JOIN {} AS src
              ON src.zone = dst.zone
             AND src.timestamp_utc = dst.timestamp_utc
             AND src.build_id = %s

            WHERE dst.build_id = %s
              AND dst.zone = %s

              AND dst.target_price_eur_mwh
                  IS DISTINCT FROM
                  src.target_price_eur_mwh
            """
        ).format(
            sql.Identifier(table),
            sql.Identifier(table),
        )

        differences = conn.execute(
            target_query,
            (
                source_build_id,
                target_build_id,
                zone,
            ),
        ).fetchone()[0]

        if differences:
            raise RuntimeError(
                f"{zone}/{table}: source target mismatch"
            )

        # Check all added predictors contain values
        # somewhere in the historical dataset.

        expressions = sql.SQL(", ").join(
            sql.SQL(
                "COUNT({})"
            ).format(
                sql.Identifier(feature)
            )
            for feature in features
        )

        coverage_query = sql.SQL(
            """
            SELECT {}
            FROM {}
            WHERE build_id = %s
              AND zone = %s
            """
        ).format(
            expressions,
            sql.Identifier(table),
        )

        non_null_counts = conn.execute(
            coverage_query,
            (target_build_id, zone),
        ).fetchone()

        for feature, non_null in zip(
            features,
            non_null_counts,
        ):
            if non_null == 0:
                raise RuntimeError(
                    f"{zone}: entirely missing "
                    f"feature {feature}"
                )

        logger.info(
            "%s | %s | rows=%d | validation passed",
            zone,
            table,
            count,
        )



# ============================================================
# 16A. SAFE APPEND INTO EXISTING V2 FEATURE BUILD
# ============================================================

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Create v2 once, or append new complete delivery days to the existing v2 build."
    )
    parser.add_argument("--append", action="store_true", help="Append complete v1 source days to existing v2; never alter old v2 rows")
    parser.add_argument("--start", type=date.fromisoformat, help="Inclusive local delivery date (YYYY-MM-DD)")
    parser.add_argument("--end", type=date.fromisoformat, help="EXCLUSIVE local delivery date (YYYY-MM-DD)")
    parser.add_argument("--dry-run", action="store_true", help="Check availability and print planned days; write nothing (append only)")
    args = parser.parse_args()
    if args.append:
        if args.start is None or args.end is None:
            parser.error("--append requires both --start and --end")
        if args.end <= args.start:
            parser.error("--end must be after --start (exclusive end)")
    elif any(v is not None for v in (args.start, args.end)) or args.dry_run:
        parser.error("--start, --end and --dry-run may only be used with --append")
    return args


def expected_date_slots(zone, delivery_date):
    """Calculate correct local-time hourly/quarter counts, including DST."""
    tz = ZoneInfo(MARKETS[zone])
    midnight_a = datetime.combine(delivery_date, time.min, tzinfo=tz)
    midnight_b = datetime.combine(delivery_date + timedelta(days=1), time.min, tzinfo=tz)
    hours = (midnight_b.astimezone(timezone.utc) - midnight_a.astimezone(timezone.utc)).total_seconds() / 3600
    if hours not in (23, 24, 25):
        raise RuntimeError(f"Invalid timezone length for {zone}/{delivery_date}: {hours}")
    return int(hours), int(hours * 4)


def day_counts(conn, table, build_id, zone, start, end):
    """Load counts, duplicate timestamps, missing targets and source lags."""
    extras = (
        "COUNT(*) FILTER (WHERE price_lag_1d_same_hour IS NULL) AS missing_lag"
        if table == HOURLY_TABLE else
        "COUNT(*) FILTER (WHERE target_residual_eur_mwh IS NULL) AS missing_residual, "
        "COUNT(*) FILTER (WHERE price_lag_1d_same_quarter IS NULL) AS missing_lag"
    )
    query = sql.SQL("""
        SELECT delivery_date, COUNT(*) AS n,
               COUNT(DISTINCT timestamp_utc) AS distinct_timestamps,
               COUNT(*) FILTER (WHERE target_price_eur_mwh IS NULL) AS missing_prices,
               {}
        FROM {}
        WHERE build_id = %s AND zone = %s
          AND delivery_date >= %s AND delivery_date < %s
        GROUP BY delivery_date
    """).format(sql.SQL(extras), sql.Identifier(table))
    records = conn.execute(query, (build_id, zone, start, end)).fetchall()
    return {row[0]: row[1:] for row in records}


def verify_existing_v2_source_match(conn, table, source_id, target_id, zone, start, end):
    """Check existing target values, without modifying them."""
    comparison = sql.SQL(" OR v2.target_residual_eur_mwh IS DISTINCT FROM v1.target_residual_eur_mwh") \
        if table == QUARTER_TABLE else sql.SQL("")
    query = sql.SQL("""
        SELECT COUNT(*)
        FROM {} AS v2
        LEFT JOIN {} AS v1
          ON v1.build_id = %s AND v1.zone = v2.zone
         AND v1.timestamp_utc = v2.timestamp_utc
        WHERE v2.build_id = %s AND v2.zone = %s
          AND v2.delivery_date >= %s AND v2.delivery_date < %s
          AND (v1.timestamp_utc IS NULL
               OR v2.target_price_eur_mwh IS DISTINCT FROM v1.target_price_eur_mwh
               {})
    """).format(sql.Identifier(table), sql.Identifier(table), comparison)
    mismatches = conn.execute(query, (source_id, target_id, zone, start, end)).fetchone()[0]
    if mismatches:
        raise RuntimeError(f"{zone}/{table}: {mismatches} pre-existing v2 rows differ from v1. Aborting without changes.")


def verify_v2_metadata(v1_id, v1_config, v2_id, v2_config):
    expected = make_v2_configuration(v1_config, v1_id)
    for key in ("hourly_predictors", "quarter_hourly_predictors"):
        if v2_config.get(key) != expected.get(key):
            raise RuntimeError(f"Existing v2 id={v2_id}: {key} differs from original v2 feature order. Do not append.")
    if v2_config.get("source_feature_build_id") != v1_id:
        raise RuntimeError(f"Existing v2 id={v2_id}: registered v1 source build differs from current v1 id={v1_id}.")
    if v2_config.get("v2_methodology") != expected.get("v2_methodology"):
        raise RuntimeError("Existing v2 methodology differs from this script. Use the original exact feature builder.")


def preflight_append(conn, source_id, target_id, start, end):
    """Require complete V1 days for all three markets; refuse partial V2 days."""
    zone_new_dates = {}
    for zone in MARKETS:
        h_source = day_counts(conn, HOURLY_TABLE, source_id, zone, start, end)
        q_source = day_counts(conn, QUARTER_TABLE, source_id, zone, start, end)
        h_target = day_counts(conn, HOURLY_TABLE, target_id, zone, start, end)
        q_target = day_counts(conn, QUARTER_TABLE, target_id, zone, start, end)
        new_dates = []
        d = start
        while d < end:
            expected_h, expected_q = expected_date_slots(zone, d)
            for table, present, expected in ((HOURLY_TABLE, h_source, expected_h), (QUARTER_TABLE, q_source, expected_q)):
                r = present.get(d)
                if r is None:
                    raise RuntimeError(
                        f"{zone} {d} missing from source V1 (build_id={source_id}), table {table}. "
                        "Extend the original V1 feature pipeline first; v2 cannot derive missing V1 rows."
                    )
                n, unique, missing_prices, *other = r
                if n != expected or unique != expected or missing_prices:
                    raise RuntimeError(
                        f"{zone} {d} incomplete source V1 {table}: rows={n}/{expected}, "
                        f"distinct={unique}, missing_prices={missing_prices}. Aborting."
                    )
                if any(x for x in other):
                    raise RuntimeError(
                        f"{zone} {d} source V1 {table} has missing residuals or D-1 lag(s): {other}. Aborting."
                    )
            ht = h_target.get(d)
            qt = q_target.get(d)
            hn, qn = ht[0] if ht else 0, qt[0] if qt else 0
            if (hn, qn) == (0, 0):
                new_dates.append(d)
            elif (hn, qn) == (expected_h, expected_q):
                for table, stats in ((HOURLY_TABLE, ht), (QUARTER_TABLE, qt)):
                    if stats[1] != stats[0] or stats[2] or any(stats[3:]):
                        raise RuntimeError(f"{zone} {d} pre-existing V2 rows incomplete: {table} {stats}")
                logger.info("%s %s already complete in v2; skip", zone, d)
            else:
                raise RuntimeError(f"{zone} {d}: partially populated v2 rows (hourly={hn}, quarter={qn}); refusing overwrite")
            d += timedelta(days=1)
        verify_existing_v2_source_match(conn, HOURLY_TABLE, source_id, target_id, zone, start, end)
        verify_existing_v2_source_match(conn, QUARTER_TABLE, source_id, target_id, zone, start, end)
        logger.info("%s: %d day(s) to append, %d already complete", zone, len(new_dates), (end-start).days-len(new_dates))
        zone_new_dates[zone] = new_dates
    return zone_new_dates


def load_market_for_append(conn, source_id, zone, until):
    """Read historical V1 rows through holdout end; old days provide lag context."""
    hourly = select_dataframe(conn, """
        SELECT timestamp_utc, delivery_date, delivery_hour,
               target_price_eur_mwh, price_lag_1d_same_hour
        FROM model_features_hourly
        WHERE build_id=%s AND zone=%s AND delivery_date < %s
        ORDER BY timestamp_utc
    """, (source_id, zone, until))
    quarter = select_dataframe(conn, """
        SELECT timestamp_utc, hour_timestamp_utc, delivery_date,
               delivery_hour, quarter_of_hour, target_price_eur_mwh,
               target_residual_eur_mwh, price_lag_1d_same_quarter
        FROM model_features_quarter_hourly
        WHERE build_id=%s AND zone=%s AND delivery_date < %s
        ORDER BY timestamp_utc
    """, (source_id, zone, until))
    for table, frame in ((HOURLY_TABLE, hourly), (QUARTER_TABLE, quarter)):
        frame["timestamp_utc"] = pd.to_datetime(frame["timestamp_utc"], utc=True)
        frame["delivery_date"] = pd.to_datetime(frame["delivery_date"]).dt.normalize()
        if frame["timestamp_utc"].duplicated().any():
            raise RuntimeError(f"{zone} duplicate UTC timestamps in source V1 {table}")
        local = frame["timestamp_utc"].dt.tz_convert(MARKETS[zone])
        if not (local.dt.date == frame["delivery_date"].dt.date).all():
            raise RuntimeError(f"{zone} inconsistent local delivery dates in source V1 {table}")
        if not (local.dt.hour == frame["delivery_hour"]).all():
            raise RuntimeError(f"{zone} inconsistent local delivery hours in source V1 {table}")
    quarter["hour_timestamp_utc"] = pd.to_datetime(quarter["hour_timestamp_utc"], utc=True)
    if not (quarter["timestamp_utc"].dt.floor("h") == quarter["hour_timestamp_utc"]).all():
        raise RuntimeError(f"{zone} invalid V1 quarter-hour grouping")
    if not quarter.groupby("hour_timestamp_utc").size().eq(4).all():
        raise RuntimeError(f"{zone} incomplete V1 quarter-to-hour groups")
    return hourly, quarter


def stage_new_dates(conn, dates):
    conn.execute("""CREATE TEMP TABLE tmp_append_days (
        delivery_date DATE PRIMARY KEY
    ) ON COMMIT DROP""")
    with conn.cursor() as cur:
        cur.executemany("INSERT INTO tmp_append_days (delivery_date) VALUES (%s)", [(d,) for d in dates])


def copy_append_rows(conn, table, source_id, target_id, zone):
    """Insert only new local delivery dates. No pre-existing V2 rows updated."""
    writable = [c for c in get_writable_columns(conn, table) if c != "build_id"]
    columns = [sql.Identifier("build_id")] + list(map(sql.Identifier, writable))
    expr = [sql.SQL("v1.{}").format(sql.Identifier(c)) for c in writable]
    statement = sql.SQL("""
        INSERT INTO {} ({})
        SELECT %s, {}
        FROM {} AS v1
        INNER JOIN tmp_append_days AS d ON d.delivery_date = v1.delivery_date
        WHERE v1.build_id = %s AND v1.zone = %s
    """).format(sql.Identifier(table), sql.SQL(", ").join(columns),
                sql.SQL(", ").join(expr), sql.Identifier(table))
    with conn.cursor() as cur:
        cur.execute(statement, (target_id, source_id, zone))
        return cur.rowcount


def validate_new_rows(conn, table, source_id, target_id, zone, dates, expected_count):
    feature_set = SHARED_FEATURES if table == HOURLY_TABLE else SHARED_FEATURES + QUARTER_FEATURES
    query = sql.SQL("""
        SELECT COUNT(*), COUNT(*) FILTER (
            WHERE v1.timestamp_utc IS NULL OR
                  v2.target_price_eur_mwh IS DISTINCT FROM v1.target_price_eur_mwh
                  {})
        FROM {} v2
        JOIN tmp_append_days d ON d.delivery_date = v2.delivery_date
        LEFT JOIN {} v1 ON v1.zone=v2.zone AND v1.timestamp_utc=v2.timestamp_utc
                            AND v1.build_id=%s
        WHERE v2.build_id=%s AND v2.zone=%s
    """).format(sql.SQL(" OR v2.target_residual_eur_mwh IS DISTINCT FROM v1.target_residual_eur_mwh") if table == QUARTER_TABLE else sql.SQL(""),
                sql.Identifier(table),sql.Identifier(table))
    total, mismatches = conn.execute(query, (source_id, target_id, zone)).fetchone()
    if (total, mismatches) != (expected_count, 0):
        raise RuntimeError(f"{zone} {table}: appended {total}/{expected_count}, price mismatches={mismatches}")
    # Report missing newly engineered predictors but do not impute or fabricate them.
    null_expr = sql.SQL(", ").join(
        sql.SQL("COUNT(*) FILTER (WHERE f.{} IS NULL)").format(sql.Identifier(col))
        for col in feature_set
    )
    nulls = conn.execute(sql.SQL("""
        SELECT {} FROM {} f
        JOIN tmp_append_days d ON d.delivery_date = f.delivery_date
        WHERE f.build_id=%s AND f.zone=%s
    """).format(null_expr, sql.Identifier(table)), (target_id, zone)).fetchone()
    missing = {feature: num for feature, num in zip(feature_set, nulls) if num}
    if missing:
        logger.warning("%s %s appended V2 feature NULL counts: %s (never imputed)", zone, table, missing)
    else:
        logger.info("%s %s %d new observations validated (all additional predictors present)", zone, table, total)


def append_v2_features(start, end, dry_run=False):
    logger.info("Safe V2 append requested: [%s, %s) local delivery dates", start, end)
    with psycopg.connect(DATABASE_URL) as conn:
        source = get_feature_build(conn, SOURCE_VERSION)
        target = get_feature_build(conn, TARGET_VERSION)
        if source is None or target is None:
            raise RuntimeError("Append requires both existing feature builds v1 and v2; run original initialization first")
        source_id, source_config = source
        target_id, target_config = target
        verify_v2_metadata(source_id, source_config, target_id, target_config)
        # Conclude the metadata-read transaction before the atomic append transaction.
        conn.commit()
        with conn.transaction():
            plan = preflight_append(conn, source_id, target_id, start, end)
            if dry_run:
                logger.info("DRY RUN ONLY: no writes; planned days per market: %s", {k: [str(d) for d in v] for k,v in plan.items()})
                return
            create_staging_tables(conn)
            for zone, dates in plan.items():
                if not dates:
                    logger.info("%s: nothing new to append", zone)
                    continue
                stage_new_dates(conn, dates)
                # PostgreSQL rolls this entire transaction back if any validation fails.
                # A temporary date table is dropped on success, or automatically on rollback.
                new_hour, new_quarter = [sum(expected_date_slots(zone, d)[i] for d in dates) for i in (0, 1)]
                n_hour = copy_append_rows(conn, HOURLY_TABLE, source_id, target_id, zone)
                n_quarter = copy_append_rows(conn, QUARTER_TABLE, source_id, target_id, zone)
                if (n_hour, n_quarter) != (new_hour, new_quarter):
                    raise RuntimeError(f"{zone}: V1 copied counts {n_hour}/{new_hour} hour, {n_quarter}/{new_quarter} quarter")
                hourly, quarter = load_market_for_append(conn, source_id, zone, end)
                hf = calculate_hourly_features(hourly)
                qf = calculate_quarter_features(quarter)
                wanted_h = hourly["delivery_date"].dt.date.isin(dates).to_numpy()
                wanted_q = quarter["delivery_date"].dt.date.isin(dates).to_numpy()
                new_hf = hf.loc[wanted_h].copy()
                new_qf = qf.loc[wanted_q].copy()
                if len(new_hf) != new_hour or len(new_qf) != new_quarter:
                    raise RuntimeError(f"{zone}: computed predictor counts don't match source V1 dates")
                stage_features(conn, "tmp_v2_hour", SHARED_FEATURES, new_hf)
                update_hourly_v2(conn, zone, target_id, new_hour)
                stage_features(conn, "tmp_v2_quarter", QUARTER_FEATURES, new_qf)
                update_quarter_v2(conn, zone, target_id, new_quarter)
                validate_new_rows(conn, HOURLY_TABLE, source_id, target_id, zone, dates, new_hour)
                validate_new_rows(conn, QUARTER_TABLE, source_id, target_id, zone, dates, new_quarter)
                logger.info("%s: appended %d hourly and %d quarter-hourly V2 rows", zone, new_hour, new_quarter)
                conn.execute("DROP TABLE tmp_append_days")
        logger.info("Safe V2 append committed (build_id=%s); prior dates unchanged", target_id)


# ============================================================
# 17. MAIN EXECUTION
# ============================================================

def main():

    args = parse_arguments()
    if args.append:
        append_v2_features(args.start, args.end, dry_run=args.dry_run)
        return

    logger.info(
        "Starting feature engineering %s",
        TARGET_VERSION,
    )

    with psycopg.connect(DATABASE_URL) as conn:

        source = get_feature_build(
            conn,
            SOURCE_VERSION,
        )

        if source is None:
            raise RuntimeError(
                "Source feature version v1 not found"
            )

        source_build_id, source_config = source

        existing = get_feature_build(
            conn,
            TARGET_VERSION,
        )

        if existing is not None:
            raise RuntimeError(
                f"Feature version {TARGET_VERSION} "
                f"already exists with id={existing[0]}. "
                "The script will not overwrite it."
            )

        configuration = make_v2_configuration(
            source_config,
            source_build_id,
        )

        # Create columns without changing existing
        # V1 feature values.

        ensure_feature_columns(conn)
        conn.commit()

        # All data modifications are atomic.
        # On failure, the new V2 rows are rolled back.

        with conn.transaction():

            build_id = clone_feature_build(
                conn,
                source_build_id,
                configuration,
            )

            create_staging_tables(conn)

            logger.info(
                "Created v2 feature build id=%s",
                build_id,
            )

            copied_hourly = copy_feature_rows(
                conn,
                HOURLY_TABLE,
                source_build_id,
                build_id,
            )

            copied_quarter = copy_feature_rows(
                conn,
                QUARTER_TABLE,
                source_build_id,
                build_id,
            )

            logger.info(
                "Copied %d hourly and %d "
                "quarter-hourly observations",
                copied_hourly,
                copied_quarter,
            )

            # Process markets sequentially.

            for zone in MARKETS:

                logger.info(
                    "Processing market: %s",
                    zone,
                )

                hourly, quarter = load_market(
                    conn,
                    source_build_id,
                    zone,
                )

                hourly_features = (
                    calculate_hourly_features(
                        hourly
                    )
                )

                quarter_features = (
                    calculate_quarter_features(
                        quarter
                    )
                )

                # Save new hourly features.

                stage_features(
                    conn,
                    "tmp_v2_hour",
                    SHARED_FEATURES,
                    hourly_features,
                )

                update_hourly_v2(
                    conn,
                    zone,
                    build_id,
                    len(hourly),
                )

                # Save new quarter-hourly features.

                stage_features(
                    conn,
                    "tmp_v2_quarter",
                    QUARTER_FEATURES,
                    quarter_features,
                )

                update_quarter_v2(
                    conn,
                    zone,
                    build_id,
                    len(quarter),
                )

                validate_market(
                    conn,
                    zone,
                    source_build_id,
                    build_id,
                )

                del (
                    hourly,
                    quarter,
                    hourly_features,
                    quarter_features,
                )

        logger.info(
            "Feature version v2 created successfully"
        )

        logger.info(
            "Source version v1 preserved"
        )

        logger.info(
            "New feature build id: %s",
            build_id,
        )


if __name__ == "__main__":
    main()
