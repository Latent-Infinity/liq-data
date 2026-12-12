"""EV-MST-FR-27-UNIT: receipt and schema refusal before any observation is decoded.

Source-free subclaims of MST.FR27.C1/C2 only; UNIT timestamps, schemas and receipts.
"""

from __future__ import annotations

from dataclasses import fields
from datetime import UTC, datetime, timedelta, timezone

import polars as pl
import pytest

from liq.data.market_state_tokenizer import (
    CanonicalDataRefused,
    Refusal,
    StampLabel,
    admit_five_minute_slots,
    receipt_sha256,
)

from . import (
    SOURCE_SCHEMA,
    SchemaOnly,
    TimestampProjection,
    Untouchable,
    minutes,
    receipt,
    source,
    utc,
)


def _refusal(double: object, bound: object, expected: str) -> Refusal:
    with pytest.raises(CanonicalDataRefused) as refused:
        admit_five_minute_slots(
            source(double),
            bound,  # type: ignore[arg-type]
            expected_receipt_sha256=expected,
        )
    return refused.value.reason


def test_absent_receipt_refuses_without_touching_the_source() -> None:
    assert _refusal(Untouchable(), None, "0" * 64) is Refusal.RECEIPT_ABSENT


def test_receipt_identity_mismatch_refuses_without_touching_the_source() -> None:
    expected = receipt_sha256(receipt(purpose="UNIT-OTHER-PURPOSE"))
    assert _refusal(Untouchable(), receipt(), expected) is Refusal.RECEIPT_MISMATCH


@pytest.mark.parametrize(
    "field",
    [field.name for field in fields(receipt()) if field.name not in {"stamp_label"}],
)
def test_every_receipt_field_is_part_of_its_identity(field: str) -> None:
    changed: dict[str, object] = {
        "manifest_sha256": "3" * 64,
        "permission_sha256": "4" * 64,
        "period_start": utc(2024, 3, 8, 15, 0),
        "period_end": utc(2024, 3, 11, 19, 0),
    }
    value = changed.get(field, f"UNIT-CHANGED-{field}")
    assert receipt_sha256(receipt(**{field: value})) != receipt_sha256(receipt())


def test_receipt_identity_is_deterministic_and_covers_stamp_meaning() -> None:
    assert receipt_sha256(receipt()) == receipt_sha256(receipt())
    assert len(receipt_sha256(receipt())) == 64
    assert receipt_sha256(receipt(stamp_label=StampLabel.BAR_START)) != receipt_sha256(receipt())


@pytest.mark.parametrize(
    "changes",
    [
        {"permission_sha256": ""},
        {"permission_sha256": "not-a-digest"},
        {"manifest_sha256": "A" * 64},
        {"manifest_id": ""},
        {"guard_dataset": "  "},
        {"ledger_version": None},
        {"adjustment_basis": ""},
        {"symbol": ""},
        {"stamp_label": "bar_end"},
    ],
)
def test_incomplete_receipt_refuses_before_decode(changes: dict[str, object]) -> None:
    bound = receipt(**changes)
    assert _refusal(Untouchable(), bound, "0" * 64) is Refusal.RECEIPT_INCOMPLETE


@pytest.mark.parametrize(
    "changes",
    [
        {"period_start": datetime(2024, 3, 8, 14, 30)},
        {"period_end": datetime(2024, 3, 11, 20, 0, tzinfo=timezone(timedelta(hours=-4)))},
        {"period_start": utc(2024, 3, 11, 20, 0), "period_end": utc(2024, 3, 8, 14, 30)},
        {"period_end": utc(2024, 3, 8, 14, 30)},
        {"period_start": utc(2024, 3, 8, 14, 31)},
        {"period_end": datetime(2024, 3, 11, 19, 55, 30, tzinfo=UTC)},
    ],
)
def test_non_utc_reversed_or_off_grid_period_refuses_before_decode(
    changes: dict[str, object],
) -> None:
    assert _refusal(Untouchable(), receipt(**changes), "0" * 64) is Refusal.PERIOD_INVALID


def test_unverified_stamp_meaning_refuses_before_decode() -> None:
    bound = receipt(stamp_label=StampLabel.UNVERIFIED)
    assert _refusal(Untouchable(), bound, receipt_sha256(bound)) is Refusal.STAMP_UNVERIFIED


@pytest.mark.parametrize(
    "schema",
    [
        pl.Schema({name: dtype for name, dtype in SOURCE_SCHEMA.items() if name != "timestamp"}),
        pl.Schema({**SOURCE_SCHEMA, "timestamp": pl.Datetime("us")}),
        pl.Schema({**SOURCE_SCHEMA, "timestamp": pl.Datetime("us", "America/New_York")}),
        pl.Schema({**SOURCE_SCHEMA, "timestamp": pl.String()}),
        pl.Schema({name: dtype for name, dtype in SOURCE_SCHEMA.items() if name != "volume"}),
        pl.Schema({**SOURCE_SCHEMA, "close": pl.String()}),
    ],
)
def test_schema_mismatch_refuses_before_any_column_is_decoded(schema: pl.Schema) -> None:
    bound = receipt()
    assert _refusal(SchemaOnly(schema), bound, receipt_sha256(bound)) is Refusal.SCHEMA_MISMATCH


def test_extra_source_columns_do_not_refuse_and_are_never_decoded() -> None:
    bound = receipt()
    schema = pl.Schema({**SOURCE_SCHEMA, "unit_extra": pl.String()})
    double = TimestampProjection([], schema)
    admission = admit_five_minute_slots(
        source(double), bound, expected_receipt_sha256=receipt_sha256(bound)
    )
    assert admission.admitted == ()


def test_null_timestamp_refuses() -> None:
    bound = receipt()
    double = TimestampProjection([utc(2024, 3, 8, 14, 31), None])
    assert _refusal(double, bound, receipt_sha256(bound)) is Refusal.NULL_TIMESTAMP


def test_row_before_receipt_period_refuses_rather_than_supplying_a_bucket() -> None:
    # UNIT: a bar-end stamp equal to period_start covers the minute before the receipt.
    bound = receipt()
    double = TimestampProjection([utc(2024, 3, 8, 14, 30)])
    assert _refusal(double, bound, receipt_sha256(bound)) is Refusal.ROW_OUTSIDE_RECEIPT


def test_row_after_receipt_period_refuses_rather_than_supplying_a_bucket() -> None:
    bound = receipt(stamp_label=StampLabel.BAR_START)
    double = TimestampProjection([utc(2024, 3, 11, 20, 0)])
    assert _refusal(double, bound, receipt_sha256(bound)) is Refusal.ROW_OUTSIDE_RECEIPT


def test_rows_on_both_receipt_bounds_are_inside_the_receipt() -> None:
    bound = receipt()
    stamps = [*minutes(utc(2024, 3, 8, 14, 31), 5), *minutes(utc(2024, 3, 11, 19, 56), 5)]
    admission = admit_five_minute_slots(
        source(TimestampProjection(stamps)), bound, expected_receipt_sha256=receipt_sha256(bound)
    )
    assert [bucket.start for bucket in admission.admitted] == [
        utc(2024, 3, 8, 14, 30),
        utc(2024, 3, 11, 19, 55),
    ]


def test_admission_retains_receipt_and_session_clock_identity() -> None:
    bound = receipt()
    admission = admit_five_minute_slots(
        source(TimestampProjection([])), bound, expected_receipt_sha256=receipt_sha256(bound)
    )
    assert admission.receipt == bound
    assert admission.receipt_sha256 == receipt_sha256(bound)
    assert admission.clock_id.startswith("exchange_calendars==")
    assert admission.clock_id.endswith(":XNYS")
