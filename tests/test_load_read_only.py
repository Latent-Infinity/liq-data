"""`DataService` reads never write the store.

Oracle record `oracle-liq-data-aggregate-rewrite-on-read-2026-11-24.md`, F1-F5. A
read of a stored aggregate used to rebuild and overwrite it from the 1m series when
the 1m series was newer, and a read of an absent aggregate saved the derived slice
as if it were stored data. Both are gone: an absent aggregate is derived on read
and not stored (with a warning saying so), and a stored one is returned as stored.

Store mechanics on hand-built frames, as the rest of this suite uses; no market data.
"""

from __future__ import annotations

import hashlib
import logging
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl
import pytest

from liq.data.service import DataService
from liq.store import key_builder
from liq.store.parquet import ParquetStore

SMOKE = {"purpose": "dev_smoke", "arm_id": "liq_data_read_only_tests"}


def _bars(*stamps: datetime, close: float = 1.1) -> pl.DataFrame:
    n = len(stamps)
    return pl.DataFrame(
        {
            "timestamp": list(stamps),
            "open": [1.0] * n,
            "high": [1.2] * n,
            "low": [0.9] * n,
            "close": [close] * n,
            "volume": [100.0] * n,
        }
    )


def _write(root: Path, timeframe: str, frame: pl.DataFrame) -> None:
    ParquetStore(str(root)).write(f"tradestation/{key_builder.bars('SPY', timeframe)}", frame)


def _minutes(root: Path) -> None:
    """1m bars on two sessions in 2020."""
    _write(
        root,
        "1m",
        _bars(
            datetime(2020, 1, 2, 14, 31, tzinfo=UTC),
            datetime(2020, 1, 2, 21, 0, tzinfo=UTC),
            datetime(2020, 1, 3, 14, 31, tzinfo=UTC),
            datetime(2020, 1, 3, 21, 0, tzinfo=UTC),
        ),
    )


def _stored_daily(root: Path) -> None:
    """A stored 1d series that ends before the 1m series does (the refresh trigger)."""
    _write(root, "1d", _bars(datetime(2020, 1, 2, 21, 0, tzinfo=UTC), close=9.9))


def _tree(root: Path) -> dict[str, tuple[str, int]]:
    return {
        str(p.relative_to(root)): (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.name != "lockbox_usage_log.jsonl"
    }


BOUNDS = [
    pytest.param({}, id="unbounded"),
    pytest.param({"start": date(2020, 1, 1), "end": date(2020, 1, 31)}, id="bounded"),
]


@pytest.mark.parametrize("bounds", BOUNDS)
@pytest.mark.parametrize("timeframe", ["1d", "1h", "5m"])
def test_an_absent_aggregate_is_derived_on_read_and_never_stored(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, bounds: dict, timeframe: str
) -> None:
    _minutes(tmp_path)
    before = _tree(tmp_path)
    ds = DataService(data_root=tmp_path)

    with caplog.at_level(logging.WARNING):
        result = ds.load("tradestation", "SPY", timeframe, **bounds, **SMOKE)

    assert result.height > 0
    assert _tree(tmp_path) == before, "a read changed the store"
    assert not ds.store.exists(f"tradestation/{key_builder.bars('SPY', timeframe)}")
    assert "derived from 1m on read and not stored" in caplog.text


@pytest.mark.parametrize("bounds", BOUNDS)
def test_a_stored_aggregate_is_returned_as_stored_even_when_1m_is_newer(
    tmp_path: Path, bounds: dict
) -> None:
    _minutes(tmp_path)
    _stored_daily(tmp_path)
    before = _tree(tmp_path)

    result = DataService(data_root=tmp_path).load("tradestation", "SPY", "1d", **bounds, **SMOKE)

    assert result["close"].to_list() == [9.9], "stored bars were replaced by 1m aggregates"
    assert _tree(tmp_path) == before, "a read changed the store"


def test_a_1m_read_is_unchanged(tmp_path: Path) -> None:
    _minutes(tmp_path)
    before = _tree(tmp_path)
    result = DataService(data_root=tmp_path).load("tradestation", "SPY", "1m", **SMOKE)
    assert result.height == 4
    assert _tree(tmp_path) == before


@pytest.mark.parametrize("stored", [True, False], ids=["stored-1d", "absent-1d"])
@pytest.mark.parametrize("method", ["info", "stats", "validate", "gaps"])
def test_the_derived_read_apis_never_write(tmp_path: Path, stored: bool, method: str) -> None:
    """F3: every read API inherits the read-only load."""
    _minutes(tmp_path)
    if stored:
        _stored_daily(tmp_path)
    before = _tree(tmp_path)
    ds = DataService(data_root=tmp_path)
    try:
        extra = {"expected_minutes": 1440} if method == "gaps" else {}
        getattr(ds, method)("tradestation", "SPY", "1d", **extra, **SMOKE)
    except (FileNotFoundError, ValueError):
        pass  # an API that refuses a derived series has still written nothing
    assert _tree(tmp_path) == before, f"{method} changed the store"


def test_batched_reads_never_write(tmp_path: Path) -> None:
    _minutes(tmp_path)
    _stored_daily(tmp_path)
    before = _tree(tmp_path)
    ds = DataService(data_root=tmp_path)
    batches = list(ds.iter_batches("tradestation", "SPY", "1d", batch_size=1, **SMOKE))
    assert sum(b.height for b in batches) == 1
    assert _tree(tmp_path) == before
