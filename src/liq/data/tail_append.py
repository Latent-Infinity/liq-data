"""Extend a stored 1m series by the sessions after its end, and nothing else.

`DataService.backfill` re-scans the whole stored series for gaps and rewrites
every range it re-fetches, so it is never the way to keep a pinned store
current. This appends only the completed sessions after the stored end, after
re-fetching the last stored session and comparing it with the store
(:func:`compare_session`): an empty side, differing stamps, a repeated stamp
with differing values, or a basis-scale difference writes nothing and is the
caller's to report. A smaller revision is counted and the tail appended; the
stored session itself is never repaired. Interior gaps are
never repaired, a symbol with no stored series is never seeded, and nothing
past the last completed session is fetched.

Every read goes through `DataService` under the caller's declared `dev_smoke`
purpose and arm id, so each one reaches the lockbox usage log.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta

import polars as pl

from liq.data.calendar import last_completed_session, regular_sessions
from liq.data.overlap import basis_signature, flag_differences
from liq.data.service import DataService

PURPOSE = "dev_smoke"


@dataclass(frozen=True)
class TailAppend:
    """What one symbol's append did: counts and a status, never values."""

    symbol: str
    status: str  # appended | current | probe_mismatch | no_store
    sessions: int = 0
    rows: int = 0
    probe_session: date | None = None
    compared: int = 0
    price_differing: int = 0
    volume_only_differing: int = 0
    hold: str | None = None


@dataclass(frozen=True)
class Overlap:
    """The last stored session against its re-fetch: counts and a hold reason only."""

    compared: int
    price_differing: int
    volume_only_differing: int
    hold: str | None  # empty | duplicate_stamp | stamps | basis


_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]


def compare_session(stored: pl.DataFrame, fresh: pl.DataFrame) -> Overlap:
    """Compare one session after dropping exact duplicate rows on both sides.

    Held when either side is empty, a stamp repeats with differing values, the
    stamp sets differ, or at least half the rows differ in any of OHLCV (the
    signature a split or re-basing leaves). Otherwise not held, whatever the
    count of smaller revisions.
    """
    a = stored.select(_COLUMNS).unique()
    b = fresh.select(_COLUMNS).unique()
    if a.is_empty() or b.is_empty():
        return Overlap(0, 0, 0, "empty")
    if a["timestamp"].is_duplicated().any() or b["timestamp"].is_duplicated().any():
        return Overlap(0, 0, 0, "duplicate_stamp")
    if not a["timestamp"].sort().equals(b["timestamp"].sort()):
        return Overlap(0, 0, 0, "stamps")
    joined = flag_differences(a.join(b, on="timestamp", suffix="_f"), "_f")
    price, volume_only = joined.select(
        pl.col("price_differs").sum(), pl.col("volume_only_differs").sum()
    ).row(0)
    hold = "basis" if basis_signature(price + volume_only, a.height) else None
    return Overlap(a.height, price, volume_only, hold)


def append_tail(
    service: DataService,
    symbol: str,
    *,
    through: date,
    now: datetime,
    arm_id: str,
    provider: str = "tradestation",
    timeframe: str = "1m",
) -> TailAppend:
    """Append `symbol`'s completed sessions after its stored end, through `through`."""
    if through > last_completed_session(now):
        raise ValueError(f"{through} is after the last completed session; never fetched")
    if not service.exists(provider, symbol, timeframe):
        return TailAppend(symbol, "no_store")
    stored_end = service.info(provider, symbol, timeframe, purpose=PURPOSE, arm_id=arm_id)["end"]
    tail = regular_sessions(stored_end + timedelta(days=1), through)
    if not tail:
        return TailAppend(symbol, "current")

    stored = service.load(
        provider, symbol, timeframe, stored_end, stored_end, purpose=PURPOSE, arm_id=arm_id
    )
    fresh = service.fetch(
        provider,
        symbol,
        stored_end,
        stored_end,
        timeframe=timeframe,
        save=False,
        purpose=PURPOSE,
        arm_id=arm_id,
    )
    overlap = compare_session(stored, fresh)
    held = TailAppend(
        symbol,
        "probe_mismatch",
        probe_session=stored_end,
        compared=overlap.compared,
        price_differing=overlap.price_differing,
        volume_only_differing=overlap.volume_only_differing,
        hold=overlap.hold,
    )
    if overlap.hold is not None:
        return held

    appended = service.fetch(
        provider,
        symbol,
        tail[0],
        tail[-1],
        timeframe=timeframe,
        mode="append",
        purpose=PURPOSE,
        arm_id=arm_id,
    )
    return replace(held, status="appended", sessions=len(tail), rows=appended.height)
