"""The bounded extended-hours backfill driver (E8, E9, E14). No market data."""

from __future__ import annotations

import json
import os
from datetime import UTC, date, datetime
from pathlib import Path
from unittest.mock import MagicMock

import polars as pl
import pytest

from liq.data.exceptions import ProviderError
from liq.data.extended_backfill import (
    BACKFILL_ARM,
    RETRY_WAITS_S,
    backfill_symbol,
    hash_changes,
    ledger_start,
    month_chunks,
    pre_2026_hashes,
    symbol_window,
)
from liq.data.extended_hours import (
    DuplicateStampConflictError,
    ExtendedOverlapMismatchError,
    OverlapCounts,
)
from liq.data.lockbox import INTRADAY_CAMPAIGN_LEDGER_V1, LockboxLedger

# 14:00 ET on a Tuesday: the last completed session is Monday 2026-11-23.
NOW = datetime(2026, 11, 24, 19, 0, tzinfo=UTC)


def test_month_chunks_are_calendar_months_clipped_to_the_range() -> None:
    assert month_chunks(date(2024, 11, 15), date(2025, 1, 10), now=NOW) == [
        (date(2024, 11, 15), date(2024, 11, 30)),
        (date(2024, 12, 1), date(2024, 12, 31)),
        (date(2025, 1, 1), date(2025, 1, 10)),
    ]


def test_runs_through_the_last_completed_session() -> None:
    assert month_chunks(date(2026, 11, 1), date(2026, 11, 23), now=NOW)[-1][1] == date(2026, 11, 23)


def test_never_requests_an_incomplete_session() -> None:
    with pytest.raises(ValueError, match="last completed session"):
        month_chunks(date(2026, 11, 1), date(2026, 11, 24), now=NOW)


def _ds(*outcomes: object) -> MagicMock:
    ds = MagicMock()
    ds.last_extended_counts = None
    ds.fetch.side_effect = [
        o if isinstance(o, BaseException) else pl.DataFrame({"timestamp": [0] * int(o)})  # type: ignore[call-overload]
        for o in outcomes
    ]
    return ds


CHUNKS = month_chunks(date(2024, 1, 1), date(2024, 3, 31), now=NOW)


def test_every_chunk_is_a_declared_append_on_the_extended_key(tmp_path: Path) -> None:
    ds = _ds(3, 0, 2)

    result = backfill_symbol(ds, "SPY", CHUNKS, free_gib=lambda: 100.0, progress=tmp_path / "p")

    assert (result.chunks_written, result.chunks_empty, result.rows_written) == (2, 1, 5)
    assert result.stopped is None
    args, kwargs = ds.fetch.call_args
    assert args[:2] == ("tradestation_extended", "SPY")
    assert kwargs == {
        "timeframe": "1m",
        "save": True,
        "mode": "append",
        "purpose": "dev_smoke",
        "arm_id": BACKFILL_ARM,
    }


MISMATCH = OverlapCounts(
    matched=7,
    price_differing=2,
    volume_only_differing=1,
    store_only=3,
    fetch_only=4,
    hold="differing",
)


def test_overlap_mismatch_stops_the_symbol_and_records_its_counts(tmp_path: Path) -> None:
    ds = _ds(3, ExtendedOverlapMismatchError("differing=3", MISMATCH), 2)

    result = backfill_symbol(ds, "SPY", CHUNKS, free_gib=lambda: 100.0, progress=tmp_path / "p")

    assert result.stopped == "overlap_mismatch"
    assert result.anomalies == [
        "overlap_mismatch 2024-02-01: matched=7 price_differing=2 volume_only_differing=1 "
        "store_only=3 fetch_only=4 hold=differing"
    ]
    assert ds.fetch.call_count == 2
    stop = json.loads((tmp_path / "p").read_text().splitlines()[-1])
    assert (stop["chunk_start"], stop["outcome"]) == ("2024-02-01", "overlap_mismatch")
    assert stop["counts"] == {
        "matched": 7,
        "price_differing": 2,
        "volume_only_differing": 1,
        "store_only": 3,
        "fetch_only": 4,
        "unverified_extended": 0,
        "hold": "differing",
    }


def test_a_stopped_chunk_is_fetched_again_on_resume(tmp_path: Path) -> None:
    progress = tmp_path / "p"
    backfill_symbol(
        _ds(3, ExtendedOverlapMismatchError("x", MISMATCH)),
        "SPY",
        CHUNKS,
        free_gib=lambda: 100.0,
        progress=progress,
    )
    ds = _ds(2, 1)

    result = backfill_symbol(ds, "SPY", CHUNKS, free_gib=lambda: 100.0, progress=progress)

    assert ds.fetch.call_count == 2, "the stopped month is not recorded as done"
    assert result.stopped is None


def test_duplicate_conflict_skips_only_that_chunk(tmp_path: Path) -> None:
    ds = _ds(3, DuplicateStampConflictError("x"), 2)

    result = backfill_symbol(ds, "SPY", CHUNKS, free_gib=lambda: 100.0, progress=tmp_path / "p")

    assert result.stopped is None
    assert result.anomalies == ["duplicate_conflict 2024-02-01"]
    assert result.chunks_written == 2


def test_other_errors_stop_the_symbol_by_type(tmp_path: Path) -> None:
    ds = _ds(RuntimeError("boom"))

    result = backfill_symbol(ds, "SPY", CHUNKS, free_gib=lambda: 100.0, progress=tmp_path / "p")

    assert result.stopped == "error:RuntimeError"


def test_low_disk_stops_before_fetching(tmp_path: Path) -> None:
    ds = _ds(3, 3, 3)

    result = backfill_symbol(ds, "SPY", CHUNKS, free_gib=lambda: 49.9, progress=tmp_path / "p")

    assert result.stopped == "disk_below_50_gib"
    assert ds.fetch.call_count == 0


def test_resumes_after_recorded_chunks(tmp_path: Path) -> None:
    progress = tmp_path / "p"
    backfill_symbol(_ds(3, 0, 2), "SPY", CHUNKS[:2], free_gib=lambda: 100.0, progress=progress)
    ds = _ds(2)

    result = backfill_symbol(ds, "SPY", CHUNKS, free_gib=lambda: 100.0, progress=progress)

    assert ds.fetch.call_count == 1
    assert result.chunks_written == 1
    lines = [json.loads(x) for x in progress.read_text().splitlines()]
    assert [line["chunk_start"] for line in lines] == ["2024-01-01", "2024-02-01", "2024-03-01"]


def test_pre_2026_hashes_cover_1m_and_1d_and_skip_2026(tmp_path: Path) -> None:
    base = tmp_path / "tradestation" / "SPY" / "bars"
    for rel in [
        "1m/year=2025/month=12/a.parquet",
        "1m/year=2026/month=01/b.parquet",
        "1d/year=2019/c.parquet",
        "5m/year=2019/d.parquet",
    ]:
        (base / rel).parent.mkdir(parents=True, exist_ok=True)
        (base / rel).write_bytes(rel.encode())

    hashes = pre_2026_hashes(tmp_path)

    assert sorted(hashes) == [
        "tradestation/SPY/bars/1d/year=2019/c.parquet",
        "tradestation/SPY/bars/1m/year=2025/month=12/a.parquet",
    ]


def test_pre_2026_hashes_see_a_same_bytes_rewrite(tmp_path: Path) -> None:
    """MST pins (size, mtime, inode), so an identical-bytes rewrite must still show (E14)."""
    path = (
        tmp_path / "tradestation" / "SPY" / "bars" / "1m" / "year=2025" / "month=12" / "a.parquet"
    )
    path.parent.mkdir(parents=True)
    path.write_bytes(b"x")
    before = pre_2026_hashes(tmp_path)

    path.unlink()
    path.write_bytes(b"x")
    os.utime(path, ns=(1, 1))

    assert pre_2026_hashes(tmp_path) != before


# --- the per-symbol write window ------------------------------------------------------------


def _months(root: Path, symbol: str, *months: str) -> None:
    for ym in months:
        year, month = ym.split("-")
        (root / "tradestation" / symbol / "bars" / "1m" / f"year={year}" / f"month={month}").mkdir(
            parents=True
        )


S = date(2010, 1, 15)


class TestWindow:
    def test_starts_at_the_first_stored_month_when_after_s(self, tmp_path: Path) -> None:
        _months(tmp_path, "AAPL", "2019-10", "2020-01", "2025-12")
        assert symbol_window(tmp_path, "AAPL", S, now=NOW) == (
            date(2019, 10, 1),
            date(2025, 12, 31),
        )

    def test_starts_at_s_when_s_is_inside_the_first_month(self, tmp_path: Path) -> None:
        _months(tmp_path, "OLD", "2010-01", "2010-02")
        assert symbol_window(tmp_path, "OLD", S, now=NOW) == (S, date(2010, 2, 28))

    def test_ends_at_the_last_stored_month(self, tmp_path: Path) -> None:
        _months(tmp_path, "AAPL", "2026-07", "2026-08")
        assert symbol_window(tmp_path, "AAPL", S, now=NOW) == (date(2026, 7, 1), date(2026, 8, 31))

    def test_ends_at_the_last_completed_session(self, tmp_path: Path) -> None:
        _months(tmp_path, "AAPL", "2026-10", "2026-11")
        assert symbol_window(tmp_path, "AAPL", S, now=NOW) == (
            date(2026, 10, 1),
            date(2026, 11, 23),
        )

    def test_no_month_directories_is_none(self, tmp_path: Path) -> None:
        (tmp_path / "tradestation" / "AAPL" / "bars" / "1m").mkdir(parents=True)
        assert symbol_window(tmp_path, "AAPL", S, now=NOW) is None

    def test_chunks_differ_per_symbol(self, tmp_path: Path) -> None:
        _months(tmp_path, "A", "2025-11", "2025-12")
        _months(tmp_path, "B", "2025-12")
        a, b = (symbol_window(tmp_path, s, S, now=NOW) for s in ("A", "B"))
        assert a and b
        assert len(month_chunks(*a, now=NOW)) == 2
        assert len(month_chunks(*b, now=NOW)) == 1


def test_s_comes_from_the_ledger() -> None:
    assert ledger_start() == S


def test_refuses_without_the_ledger_entry() -> None:
    bare = LockboxLedger(
        version="x",
        datasets={
            k: v
            for k, v in INTRADAY_CAMPAIGN_LEDGER_V1.datasets.items()
            if k != "tradestation_extended_hours"
        },
    )
    with pytest.raises(ValueError, match="tradestation_extended_hours"):
        ledger_start(bare)


def test_unverified_counts_are_carried_per_symbol(tmp_path: Path) -> None:
    ds = _ds(3, 0, 2)
    counts = iter(
        [
            OverlapCounts(1, 0, 0, 0, 0, unverified_extended=4),
            OverlapCounts(1, 0, 0, 0, 0, unverified_extended=0),
            OverlapCounts(1, 0, 0, 0, 0, unverified_extended=7),
        ]
    )
    ds.fetch.side_effect = _with_counts(ds, ds.fetch.side_effect, counts)

    result = backfill_symbol(ds, "SPY", CHUNKS, free_gib=lambda: 100.0, progress=tmp_path / "p")

    assert (result.unverified_rows, result.unverified_chunks) == (11, 2)
    outcomes = [json.loads(x)["outcome"] for x in (tmp_path / "p").read_text().splitlines()]
    assert outcomes == ["rows=3 unverified=4", "rows=0 unverified=0", "rows=2 unverified=7"]


def _with_counts(ds: MagicMock, frames: object, counts: object):  # noqa: ANN202
    frames_iter = iter(list(frames))  # type: ignore[call-overload]

    def fetch(*_: object, **__: object) -> pl.DataFrame:
        ds.last_extended_counts = next(counts)  # type: ignore[call-overload]
        return next(frames_iter)

    return fetch


def test_a_transient_provider_error_is_retried(tmp_path: Path) -> None:
    ds = _ds(3, ProviderError("TradeStation API error: 502"), 2, 1)
    waits: list[float] = []

    result = backfill_symbol(
        ds, "SPY", CHUNKS, free_gib=lambda: 100.0, progress=tmp_path / "p", sleep=waits.append
    )

    assert result.stopped is None
    assert (result.chunks_written, result.rows_written) == (3, 6)
    assert waits == [5.0]


def test_repeated_provider_errors_stop_the_symbol_with_a_reason(tmp_path: Path) -> None:
    errors = [
        ProviderError(f"TradeStation API error: 50{i} - busy")
        for i in range(len(RETRY_WAITS_S) + 1)
    ]
    ds = _ds(3, *errors)
    waits: list[float] = []

    result = backfill_symbol(
        ds, "SPY", CHUNKS, free_gib=lambda: 100.0, progress=tmp_path / "p", sleep=waits.append
    )

    assert result.stopped == "error:ProviderError"
    last = len(RETRY_WAITS_S)
    assert result.anomalies == [
        f"provider_error 2024-02-01: TradeStation API error: 50{last} - busy"
    ]
    assert waits == list(RETRY_WAITS_S)
    assert ds.fetch.call_count == 1 + len(RETRY_WAITS_S) + 1


class TestHashChanges:
    """Pre-2026 byte comparison: additions are reported apart and are not changes."""

    BEFORE = {"a": "1", "b": "2", "c": "3"}

    def test_an_added_file_is_not_a_change(self) -> None:
        assert hash_changes(self.BEFORE, {**self.BEFORE, "d": "4"}) == {
            "checked": 3,
            "changed": 0,
            "missing": 0,
            "added": 1,
        }

    def test_a_changed_file_counts(self) -> None:
        assert hash_changes(self.BEFORE, {**self.BEFORE, "b": "9"})["changed"] == 1

    def test_a_missing_file_counts(self) -> None:
        after = {"a": "1", "b": "2"}
        assert hash_changes(self.BEFORE, after) == {
            "checked": 3,
            "changed": 0,
            "missing": 1,
            "added": 0,
        }
