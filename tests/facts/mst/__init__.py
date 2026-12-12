"""Source-free UNIT checks for the market-state canonical data contract.

Every value here is UNIT/TEST-ONLY: timestamps, XNYS calendar sessions, schema structures
and receipt records. No price, volume or bar-shaped value series exists in these tests;
source doubles expose a schema and a timestamp column only.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Never, cast

import polars as pl

from liq.data.market_state_tokenizer import SourceReceipt, StampLabel

MINUTE = timedelta(minutes=1)

# UNIT schema structure (no rows): the declared one-minute source contract.
SOURCE_SCHEMA = pl.Schema(
    {
        "timestamp": pl.Datetime("us", "UTC"),
        "open": pl.Float64(),
        "high": pl.Float64(),
        "low": pl.Float64(),
        "close": pl.Float64(),
        "volume": pl.Float64(),
    }
)


def utc(year: int, month: int, day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=UTC)


def minutes(first: datetime, count: int) -> list[datetime]:
    """UNIT: ``count`` consecutive one-minute timestamps from ``first``."""
    return [first + index * MINUTE for index in range(count)]


def receipt(**changes: object) -> SourceReceipt:
    """UNIT/TEST-ONLY receipt over XNYS 2024-03-08 (pre-DST) and 2024-03-11 (post-DST)."""
    base = SourceReceipt(
        manifest_id="UNIT-MANIFEST",
        manifest_sha256="1" * 64,
        guard_dataset="UNIT-DATASET",
        ledger_version="UNIT-LEDGER",
        purpose="UNIT-PURPOSE",
        arm_id="UNIT-ARM",
        permission_sha256="2" * 64,
        symbol="UNIT",
        adjustment_basis="unknown",
        stamp_label=StampLabel.BAR_END,
        period_start=utc(2024, 3, 8, 14, 30),
        period_end=utc(2024, 3, 11, 20, 0),
    )
    return replace(base, **changes)


class Untouchable:
    """A source double whose every attribute access fails the test."""

    def __getattribute__(self, name: str) -> Never:
        raise AssertionError(f"source touched before refusal: {name}")


class SchemaOnly:
    """A source double exposing only its schema; decoding any column fails the test."""

    def __init__(self, schema: pl.Schema) -> None:
        self._schema = schema

    @property
    def schema(self) -> pl.Schema:
        return self._schema

    def get_column(self, name: str) -> Never:
        raise AssertionError(f"column decoded before schema refusal: {name}")


class TimestampProjection(SchemaOnly):
    """A source double that decodes the timestamp column only; value columns fail the test."""

    def __init__(self, stamps: Sequence[datetime | None], schema: pl.Schema = SOURCE_SCHEMA):
        super().__init__(schema)
        self._stamps = pl.Series("timestamp", list(stamps), dtype=pl.Datetime("us", "UTC"))

    def get_column(self, name: str) -> pl.Series:  # type: ignore[override]
        if name != "timestamp":
            raise AssertionError(f"value column decoded: {name}")
        return self._stamps


def source(double: object) -> pl.DataFrame:
    """Present a UNIT double where the API expects a frame."""
    return cast(pl.DataFrame, double)
