"""A bounded tail append of stored 1m bars (Oracle record 2026-11-24, I1–I3, I11).

Store mechanics only: hand-built frames, as the store tests elsewhere in this
suite use, never market evidence.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, date, datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import polars as pl
import pytest

from liq.data.service import DataService
from liq.data.tail_append import Overlap, append_tail, compare_session
from liq.store import key_builder
from liq.store.parquet import ParquetStore

ARM = "liq_alert_store_ingest"
#: Thursday 2023-06-08, after the close: the last completed session is the 8th.
NOW = datetime(2023, 6, 8, 22, 0, tzinfo=UTC)


def _bars(*stamps: datetime, close: float = 1.1) -> pl.DataFrame:
    n = len(stamps)
    return pl.DataFrame(
        {
            "timestamp": list(stamps),
            "open": [1.0] * n,
            "high": [1.2] * n,
            "low": [0.9] * n,
            "close": [close] * n,
            "volume": [100] * n,
        }
    )


def _stored(root: Path) -> None:
    """May (an untouched month) and the session of Monday 2023-06-05."""
    ParquetStore(str(root)).write(
        f"tradestation/{key_builder.bars('AAPL', '1m')}",
        _bars(
            datetime(2023, 5, 31, 19, 59, tzinfo=UTC),
            datetime(2023, 5, 31, 20, 0, tzinfo=UTC),
            datetime(2023, 6, 5, 19, 59, tzinfo=UTC),
            datetime(2023, 6, 5, 20, 0, tzinfo=UTC),
        ),
    )


def _venue(probe_close: float = 1.1) -> MagicMock:
    """Serves the stored Monday exactly (or not), and one bar per later session."""

    def fetch_bars(
        symbol: str, start: date, end: date, *, timeframe: str, sessiontemplate: str
    ) -> pl.DataFrame:
        assert sessiontemplate == "Default"  # the regular key only ever sends Default
        if start == end == date(2023, 6, 5):
            return _bars(
                datetime(2023, 6, 5, 19, 59, tzinfo=UTC),
                datetime(2023, 6, 5, 20, 0, tzinfo=UTC),
                close=probe_close,
            )
        days = [d for d in (6, 7, 8) if start <= date(2023, 6, d) <= end]
        return _bars(*(datetime(2023, 6, d, 20, 0, tzinfo=UTC) for d in days))

    venue = MagicMock()
    venue.fetch_bars.side_effect = fetch_bars
    venue.name = "tradestation"
    return venue


def _digests(root: Path, month: str) -> dict[str, str]:
    files = sorted((root / "tradestation").rglob(f"{month}/*.parquet"))
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def _run(root: Path, venue: MagicMock, *, through: date = date(2023, 6, 8), now: datetime = NOW):
    ds = DataService(data_root=root)
    with patch.object(ds, "_get_provider", return_value=venue):
        return ds, append_tail(ds, "AAPL", through=through, now=now, arm_id=ARM)


def test_appends_only_the_sessions_after_the_stored_end_and_leaves_old_partitions_untouched(
    tmp_path: Path,
) -> None:
    _stored(tmp_path)
    may = _digests(tmp_path, "month=05")
    venue = _venue()

    ds, result = _run(tmp_path, venue)

    assert (result.status, result.sessions, result.rows) == ("appended", 3, 3)
    asked = [(c.args[1], c.args[2]) for c in venue.fetch_bars.call_args_list]
    assert asked == [
        (date(2023, 6, 5), date(2023, 6, 5)),
        (date(2023, 6, 6), date(2023, 6, 8)),
    ], "the probe of the last stored session, then the tail; nothing earlier"
    assert _digests(tmp_path, "month=05") == may, "an untouched partition changed"
    stored = ds.load("tradestation", "AAPL", "1m", purpose="dev_smoke", arm_id=ARM)
    assert stored["timestamp"].max() == datetime(2023, 6, 8, 20, 0, tzinfo=UTC)
    assert stored.height == 7


def test_a_probe_that_disagrees_with_the_store_writes_nothing(tmp_path: Path) -> None:
    _stored(tmp_path)
    before = _digests(tmp_path, "month=*")
    venue = _venue(probe_close=1.15)

    _, result = _run(tmp_path, venue)

    assert (result.status, result.sessions, result.rows) == ("probe_mismatch", 0, 0)
    assert venue.fetch_bars.call_count == 1, "no tail is fetched after a mismatch"
    assert _digests(tmp_path, "month=*") == before


def test_a_current_store_fetches_nothing_after_the_probe(tmp_path: Path) -> None:
    _stored(tmp_path)
    venue = _venue()
    _, result = _run(tmp_path, venue, through=date(2023, 6, 5))
    assert (result.status, result.sessions, result.rows) == ("current", 0, 0)
    assert venue.fetch_bars.call_count == 0


def test_a_symbol_with_no_stored_series_is_never_seeded(tmp_path: Path) -> None:
    venue = _venue()
    _, result = _run(tmp_path, venue)
    assert result.status == "no_store"
    assert venue.fetch_bars.call_count == 0


def test_never_past_the_last_completed_session(tmp_path: Path) -> None:
    _stored(tmp_path)
    venue = _venue()
    during = datetime(2023, 6, 8, 15, 0, tzinfo=UTC)
    with pytest.raises(ValueError, match="last completed session"):
        _run(tmp_path, venue, through=date(2023, 6, 8), now=during)
    assert venue.fetch_bars.call_count == 0


def test_every_read_is_a_declared_dev_smoke_read_in_the_usage_log(tmp_path: Path) -> None:
    _stored(tmp_path)
    _run(tmp_path, _venue())
    log = tmp_path / "lockbox_usage_log.jsonl"
    entries = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    assert entries and {(e["purpose"], e["arm_id"]) for e in entries} == {("dev_smoke", ARM)}


def test_the_append_leaves_non_1m_keys_untouched_or_absent(tmp_path: Path) -> None:
    """T3 (Oracle record 2026-11-24, aggregate rewrite on read): 1m only."""
    _stored(tmp_path)
    ParquetStore(str(tmp_path)).write(
        f"tradestation/{key_builder.bars('AAPL', '1d')}",
        _bars(datetime(2023, 5, 31, 20, 0, tzinfo=UTC)),
    )
    daily = _digests(tmp_path, "year=*")
    daily = {k: v for k, v in daily.items() if "/1d/" in k}

    _run(tmp_path, _venue())

    after = {k: v for k, v in _digests(tmp_path, "year=*").items() if "/1d/" in k}
    assert after == daily, "a stored 1d file changed"
    keys = {p.name for p in (tmp_path / "tradestation" / "AAPL" / "bars").iterdir()}
    assert keys == {"1m", "1d"}, "the append created a non-1m key"


# --- I2': the overlap rule for the last stored session -------------------------------------

S1 = datetime(2023, 6, 5, 19, 58, tzinfo=UTC)
S2 = datetime(2023, 6, 5, 19, 59, tzinfo=UTC)
S3 = datetime(2023, 6, 5, 20, 0, tzinfo=UTC)


def _rows(*rows: tuple[datetime, float, int]) -> pl.DataFrame:
    """(stamp, close, volume) rows; open/high/low fixed."""
    return pl.DataFrame(
        {
            "timestamp": [r[0] for r in rows],
            "open": [1.0] * len(rows),
            "high": [1.2] * len(rows),
            "low": [0.9] * len(rows),
            "close": [r[1] for r in rows],
            "volume": [r[2] for r in rows],
        }
    )


STORED = _rows((S1, 1.1, 100), (S2, 1.1, 100), (S3, 1.1, 100), (S3, 1.1, 100))


class TestCompareSession:
    def test_identical_after_dropping_exact_duplicates(self) -> None:
        got = compare_session(STORED, _rows((S1, 1.1, 100), (S2, 1.1, 100), (S3, 1.1, 100)))
        assert got == Overlap(compared=3, price_differing=0, volume_only_differing=0, hold=None)

    def test_counts_price_and_volume_only_differences(self) -> None:
        got = compare_session(STORED, _rows((S1, 1.2, 100), (S2, 1.1, 150), (S3, 1.1, 100)))
        assert got == Overlap(compared=3, price_differing=1, volume_only_differing=1, hold="basis")

    def test_a_row_differing_in_price_and_volume_counts_as_price(self) -> None:
        got = compare_session(STORED, _rows((S1, 1.2, 150), (S2, 1.1, 100), (S3, 1.1, 100)))
        assert (got.price_differing, got.volume_only_differing) == (1, 0)

    def test_below_half_differing_is_not_held(self) -> None:
        got = compare_session(STORED, _rows((S1, 1.1, 120), (S2, 1.1, 100), (S3, 1.1, 100)))
        assert got == Overlap(compared=3, price_differing=0, volume_only_differing=1, hold=None)

    def test_exactly_half_differing_is_held(self) -> None:
        stored = _rows((S1, 1.1, 100), (S2, 1.1, 100))
        got = compare_session(stored, _rows((S1, 1.1, 100), (S2, 1.3, 100)))
        assert got.hold == "basis"

    @pytest.mark.parametrize("side", ["stored", "fresh"])
    def test_an_empty_side_is_held(self, side: str) -> None:
        empty = STORED.clear()
        got = compare_session(empty, STORED) if side == "stored" else compare_session(STORED, empty)
        assert got.hold == "empty"

    def test_differing_stamp_sets_are_held(self) -> None:
        got = compare_session(STORED, _rows((S1, 1.1, 100), (S2, 1.1, 100)))
        assert got.hold == "stamps"

    @pytest.mark.parametrize("side", ["stored", "fresh"])
    def test_a_repeated_stamp_with_differing_values_is_held(self, side: str) -> None:
        clean = _rows((S1, 1.1, 100), (S2, 1.1, 100), (S3, 1.1, 100))
        dup = _rows((S1, 1.1, 100), (S2, 1.1, 100), (S3, 1.1, 100), (S3, 1.1, 101))
        got = compare_session(dup, clean) if side == "stored" else compare_session(clean, dup)
        assert got.hold == "duplicate_stamp"

    def test_a_null_against_a_value_differs(self) -> None:
        fresh = _rows((S1, 1.1, 100), (S2, 1.1, 100), (S3, 1.1, 100)).with_columns(
            pl.when(pl.col("timestamp") == S1).then(None).otherwise(pl.col("close")).alias("close")
        )
        assert compare_session(STORED, fresh).price_differing == 1


def test_a_below_half_revision_appends_and_keeps_the_stored_session(tmp_path: Path) -> None:
    """The stored Monday has three minutes; the venue now revises one minute's volume."""
    ParquetStore(str(tmp_path)).write(
        f"tradestation/{key_builder.bars('AAPL', '1m')}",
        _rows((S1, 1.1, 100), (S2, 1.1, 100), (S3, 1.1, 100)),
    )
    june = _digests(tmp_path, "month=06")
    revised = _rows((S1, 1.1, 999), (S2, 1.1, 100), (S3, 1.1, 100))

    def fetch_bars(symbol: str, start: date, end: date, **_: object) -> pl.DataFrame:
        if start == end == date(2023, 6, 5):
            return revised
        return _bars(*(datetime(2023, 6, d, 20, 0, tzinfo=UTC) for d in (6, 7, 8)))

    venue = MagicMock()
    venue.fetch_bars.side_effect = fetch_bars
    venue.name = "tradestation"

    ds, result = _run(tmp_path, venue)

    assert (result.status, result.rows) == ("appended", 3)
    assert (result.probe_session, result.compared, result.volume_only_differing) == (
        date(2023, 6, 5),
        3,
        1,
    )
    monday = ds.load(
        "tradestation",
        "AAPL",
        "1m",
        date(2023, 6, 5),
        date(2023, 6, 5),
        purpose="dev_smoke",
        arm_id=ARM,
    )
    assert monday.get_column("volume").to_list() == [100, 100, 100], (
        "the stored seam is never repaired"
    )
    assert june != _digests(tmp_path, "month=06")  # the tail was written to June


def test_a_held_symbol_reports_its_counts(tmp_path: Path) -> None:
    _stored(tmp_path)

    _, result = _run(tmp_path, _venue(probe_close=1.15))

    assert (result.status, result.hold, result.compared, result.price_differing) == (
        "probe_mismatch",
        "basis",
        2,
        2,
    )
