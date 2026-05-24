"""Snowflake connection helpers using SQLAlchemy."""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from urllib.parse import quote_plus

import pandas as pd
from dotenv import load_dotenv
from langchain_community.utilities import SQLDatabase
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

load_dotenv()

logger = logging.getLogger(__name__)

DATABASE = "MARKET_EXPANSION_AGENT"
SCHEMA = "AGENT"

ALLOWED_VIEWS = [
    "VW_MARKET_EXPANSION_RECOMMENDATIONS",
    "VW_COUNTY_EXPANSION_SUMMARY",
    "VW_MA_ZIP_REFERENCE",
]

CONNECTION_TEST_QUERY = """
SELECT
    COUNTY,
    TOTAL_MARKETS,
    AVG_EXPANSION_SCORE,
    STRONG_MARKETS
FROM MARKET_EXPANSION_AGENT.AGENT.VW_COUNTY_EXPANSION_SUMMARY
ORDER BY STRONG_MARKETS DESC, AVG_EXPANSION_SCORE DESC
LIMIT 5
"""


class SnowflakeConfigurationError(ValueError):
    """Raised when required Snowflake environment variables are missing or invalid."""


class SnowflakeQueryError(RuntimeError):
    """Raised when a Snowflake query fails to execute."""


def _require_env(name: str) -> str:
    """Return a required environment variable or raise a clear configuration error."""
    value = os.getenv(name, "").strip()
    if not value:
        raise SnowflakeConfigurationError(
            f"Missing required environment variable: {name}"
        )
    return value


def build_snowflake_url() -> str:
    """
    Build a Snowflake SQLAlchemy connection URL from environment variables.

    Credentials are read from the environment — never hard-code secrets here.
    """
    account = _require_env("SNOWFLAKE_ACCOUNT")
    user = _require_env("SNOWFLAKE_USER")
    password = quote_plus(_require_env("SNOWFLAKE_PASSWORD"))
    warehouse = quote_plus(_require_env("SNOWFLAKE_WAREHOUSE"))
    role = os.getenv("SNOWFLAKE_ROLE", "").strip()
    database = os.getenv("SNOWFLAKE_DATABASE", DATABASE).strip() or DATABASE
    schema = os.getenv("SNOWFLAKE_SCHEMA", SCHEMA).strip() or SCHEMA

    url = (
        f"snowflake://{user}:{password}@{account}/"
        f"{database}/{schema}?warehouse={warehouse}"
    )
    if role:
        url += f"&role={quote_plus(role)}"
    return url


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """
    Create and cache a SQLAlchemy engine for Snowflake.

    Uses pool_pre_ping to drop stale connections before use.
    """
    try:
        return create_engine(build_snowflake_url(), pool_pre_ping=True)
    except SnowflakeConfigurationError:
        raise
    except Exception as exc:
        logger.exception("Failed to create Snowflake engine")
        raise SnowflakeConfigurationError(
            "Unable to initialize Snowflake engine. Check your .env configuration."
        ) from exc


def run_query(sql: str) -> pd.DataFrame:
    """
    Execute a read-only SQL statement and return results as a DataFrame.

    Args:
        sql: Snowflake-compatible SQL query.

    Returns:
        Query results as a pandas DataFrame.

    Raises:
        ValueError: If the SQL string is empty.
        SnowflakeQueryError: If the query fails at execution time.
    """
    if not sql or not sql.strip():
        raise ValueError("SQL query must not be empty.")

    try:
        with get_engine().connect() as conn:
            return pd.read_sql(text(sql), conn)
    except SnowflakeConfigurationError:
        raise
    except SQLAlchemyError as exc:
        logger.exception("Snowflake query failed")
        raise SnowflakeQueryError(f"Snowflake query failed: {exc}") from exc
    except Exception as exc:
        logger.exception("Unexpected error while running Snowflake query")
        raise SnowflakeQueryError(
            f"Unexpected error while running query: {exc}"
        ) from exc


def test_connection() -> pd.DataFrame:
    """
    Verify Snowflake connectivity by querying county expansion summary data.

    Returns:
        Top 5 counties ordered by strong markets and average expansion score.

    Raises:
        SnowflakeConfigurationError: If connection settings are invalid.
        SnowflakeQueryError: If the test query fails.
    """
    logger.info("Running Snowflake connection test query")
    return run_query(CONNECTION_TEST_QUERY)


def get_sql_database() -> SQLDatabase:
    """
    Return a LangChain SQLDatabase scoped to the allowed agent views.

    Restricting include_tables limits what the agent can introspect and query.
    """
    return SQLDatabase(
        engine=get_engine(),
        schema=SCHEMA,
        include_tables=ALLOWED_VIEWS,
        sample_rows_in_table_info=3,
    )
