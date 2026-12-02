"""Command line for the standalone summer 2026 experimental pipeline."""

import argparse
import logging
import os
from pathlib import Path

from . import config as cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "migrate", "select", "initialize", "evaluate", "analyze"),
                        help="check is read-only; each other command commits one V2 stage")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(cfg.THREADS)

    import psycopg
    from dotenv import load_dotenv

    from . import pipeline, storage

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    url = os.environ.get("DATABASE_URL")
    if not url:
        parser.error("set DATABASE_URL in the environment or repository .env")

    with psycopg.connect(
        url, connect_timeout=5, application_name=cfg.EXPERIMENT_ID, client_encoding="UTF8",
    ) as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
        if args.stage == "check":
            conn.execute("SET TRANSACTION READ ONLY")
            pipeline.check_source(conn)
        elif args.stage == "migrate":
            storage.migrate(conn)
        else:
            pipeline.run_stage(conn, args.stage)
    logging.info("%s complete for %s", args.stage, cfg.EXPERIMENT_ID)


if __name__ == "__main__":
    main()
