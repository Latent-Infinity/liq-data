"""Bounded backfill of TradeStation extended-hours minutes (E8, E9, E14).

Writes only the ``tradestation_extended`` key, one calendar month per
``DataService.fetch(save=True, mode="append")`` call, through the last completed
XNYS session (operator direction 2026-11-24: one pass to the current date
instead of E10's separate 2026 tail; writing grants no research read).
``DataService.backfill`` is never used. Each chunk's outcome is appended to a
progress file so an interrupted run resumes where it stopped.

Each symbol's window runs from the later of S (the start of the dataset's
ledger characterization window) and its first stored regular month, to the
earlier of the last completed session and the end of its last stored month.

Run: ``uv run python -m liq.data.extended_backfill --out-dir DIR``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from liq.data.calendar import last_completed_session
from liq.data.exceptions import ProviderError
from liq.data.extended_depth_probe import store_symbols
from liq.data.extended_hours import (
    DuplicateStampConflictError,
    ExtendedOverlapMismatchError,
    OverlapCounts,
)
from liq.data.lockbox import INTRADAY_CAMPAIGN_LEDGER_V1, LockboxLedger
from liq.data.providers.tradestation import TradeStationProvider

BACKFILL_ARM = "tradestation_ext_backfill"
EXTENDED_DATASET = "tradestation_extended_hours"
MIN_FREE_GIB = 50.0
RETRY_WAITS_S = (5.0, 15.0, 30.0, 60.0, 120.0)


@dataclass
class SymbolResult:
    """Counts for one symbol's run; no values."""

    symbol: str
    chunks_written: int = 0
    chunks_empty: int = 0
    rows_written: int = 0
    unverified_rows: int = 0
    unverified_chunks: int = 0
    stopped: str | None = None
    anomalies: list[str] = field(default_factory=list)


def month_chunks(start: date, end: date, *, now: datetime) -> list[tuple[date, date]]:
    """Calendar-month ``(first, last)`` chunks clipped to ``[start, end]``."""
    if end > last_completed_session(now):
        raise ValueError(f"{end} is after the last completed session; never fetched")
    chunks = []
    cursor = start
    while cursor <= end:
        next_month = (cursor.replace(day=1) + timedelta(days=32)).replace(day=1)
        chunks.append((cursor, min(next_month - timedelta(days=1), end)))
        cursor = next_month
    return chunks


def ledger_start(ledger: LockboxLedger = INTRADAY_CAMPAIGN_LEDGER_V1) -> date:
    """S: the start of the extended dataset's characterization window in the ledger."""
    windows = ledger.datasets.get(EXTENDED_DATASET)
    if windows is None or windows.characterization is None:
        raise ValueError(f"the ledger has no {EXTENDED_DATASET} entry; the backfill refuses to run")
    return windows.characterization[0]


def symbol_window(
    data_root: Path, symbol: str, s: date, *, now: datetime
) -> tuple[date, date] | None:
    """``[max(S, first stored month), min(last completed session, end of last stored
    month)]`` from the regular tree's ``year=/month=`` directory names; ``None`` when
    the symbol has no stored month. No file is opened."""
    months = sorted(
        (int(m.parent.name.removeprefix("year=")), int(m.name.removeprefix("month=")))
        for m in (data_root / "tradestation" / symbol / "bars" / "1m").glob("year=*/month=*")
        if m.is_dir()
    )
    if not months:
        return None
    first = date(months[0][0], months[0][1], 1)
    year, month = months[-1]
    last = (date(year, month, 1) + timedelta(days=32)).replace(day=1) - timedelta(days=1)
    return max(s, first), min(last_completed_session(now), last)


def backfill_universe(listed: Sequence[str]) -> list[str]:
    """Store symbols minus ``@`` futures and the refused bare futures labels."""
    refused = TradeStationProvider.AMBIGUOUS_BARE_FUTURES_ROOTS
    return [s for s in listed if not s.startswith("@") and s.upper() not in refused]


def _done(progress: Path, symbol: str) -> set[str]:
    """Chunks recorded with an outcome; a stopped chunk is not done."""
    if not progress.exists():
        return set()
    return {
        row["chunk_start"]
        for row in map(json.loads, progress.read_text().splitlines())
        if row["symbol"] == symbol and row["outcome"] != "overlap_mismatch"
    }


def count_text(counts: OverlapCounts) -> str:
    """The overlap counts as ``name=value`` pairs; counts and a hold reason only."""
    return " ".join(f"{k}={v}" for k, v in asdict(counts).items() if k != "unverified_extended")


def _record(
    progress: Path, symbol: str, first: date, outcome: str, counts: OverlapCounts | None
) -> None:
    row: dict[str, object] = {
        "symbol": symbol,
        "chunk_start": first.isoformat(),
        "outcome": outcome,
    }
    if counts is not None:
        row["counts"] = asdict(counts)
    with progress.open("a") as fh:
        fh.write(json.dumps(row) + "\n")


def backfill_symbol(
    ds: Any,
    symbol: str,
    chunks: Sequence[tuple[date, date]],
    *,
    free_gib: Callable[[], float],
    progress: Path,
    sleep: Callable[[float], None] = time.sleep,
) -> SymbolResult:
    """Fetch-and-append each chunk not already recorded in ``progress``."""
    result = SymbolResult(symbol)
    done = _done(progress, symbol)
    for first, last in chunks:
        if first.isoformat() in done:
            continue
        if free_gib() < MIN_FREE_GIB:
            result.stopped = "disk_below_50_gib"
            break
        outcome: str
        try:
            frame = _fetch_with_retry(ds, symbol, first, last, sleep)
        except ProviderError as exc:
            result.anomalies.append(f"provider_error {first.isoformat()}: {str(exc)[:80]}")
            result.stopped = "error:ProviderError"
            break
        except ExtendedOverlapMismatchError as exc:
            result.anomalies.append(
                f"overlap_mismatch {first.isoformat()}: {count_text(exc.counts)}"
            )
            result.stopped = "overlap_mismatch"
            _record(progress, symbol, first, "overlap_mismatch", exc.counts)
            break
        except DuplicateStampConflictError:
            result.anomalies.append(f"duplicate_conflict {first.isoformat()}")
            outcome = "duplicate_conflict"
        except Exception as exc:  # noqa: BLE001 -- stop the symbol, keep the run going
            result.stopped = f"error:{type(exc).__name__}"
            break
        else:
            rows = frame.height
            counts = getattr(ds, "last_extended_counts", None)
            unverified = counts.unverified_extended if counts is not None else 0
            result.rows_written += rows
            result.unverified_rows += unverified
            result.unverified_chunks += bool(unverified)
            if rows:
                result.chunks_written += 1
            else:
                result.chunks_empty += 1
            outcome = f"rows={rows} unverified={unverified}"
        _record(progress, symbol, first, outcome, getattr(ds, "last_extended_counts", None))
    return result


def _fetch_with_retry(
    ds: Any, symbol: str, first: date, last: date, sleep: Callable[[float], None]
) -> Any:
    """One chunk's fetch, retried with backoff after a transient provider error."""
    for wait in (*RETRY_WAITS_S, None):
        try:
            return ds.fetch(
                "tradestation_extended",
                symbol,
                first,
                last,
                timeframe="1m",
                save=True,
                mode="append",
                purpose="dev_smoke",
                arm_id=BACKFILL_ARM,
            )
        except ProviderError:
            if wait is None:
                raise
            sleep(wait)
    raise AssertionError("unreachable")  # pragma: no cover


def pre_2026_hashes(
    data_root: Path,
    *,
    key: str = "tradestation",
    timeframes: Sequence[str] = ("1m", "1d"),
    pin_stat: bool = True,
) -> dict[str, str]:
    """SHA-256 plus size of every pre-2026 file under ``<key>/*/bars/{timeframes}``.

    With ``pin_stat`` (E14) mtime and inode are included too: MST's
    ``store_metadata`` pins the stat fields, so an identical-bytes rewrite is a
    change.
    """
    hashes = {}
    for timeframe in timeframes:
        for path in sorted((data_root / key).glob(f"*/bars/{timeframe}/year=*/**/*")):
            year = next(p for p in path.parts if p.startswith("year="))
            if path.is_file() and int(year.removeprefix("year=")) < 2026:
                rel = path.relative_to(data_root).as_posix()
                st = path.stat()
                sha = hashlib.sha256(path.read_bytes()).hexdigest()
                stat = f":{st.st_mtime_ns}:{st.st_ino}" if pin_stat else ""
                hashes[rel] = f"{sha}:{st.st_size}{stat}"
    return hashes


def hash_changes(before: Mapping[str, str], after: Mapping[str, str]) -> dict[str, int]:
    """Files checked, changed and missing among ``before``'s entries, and files added.

    A file absent from ``before`` is an addition, never a change (A18, B15).
    """
    return {
        "checked": len(before),
        "changed": sum(k in after and after[k] != v for k, v in before.items()),
        "missing": len(before.keys() - after.keys()),
        "added": len(after.keys() - before.keys()),
    }


def main(argv: Sequence[str] | None = None) -> int:  # pragma: no cover -- live ingest entry point
    from liq.data.service import DataService

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--symbols", nargs="*", help="limit to these symbols (default: universe)")
    args = parser.parse_args(argv)
    ds = DataService()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    before = args.out_dir / "hashes-before.json"
    if not before.exists():
        before.write_text(json.dumps(pre_2026_hashes(ds.data_root)))

    def free_gib() -> float:
        return shutil.disk_usage(ds.data_root).free / 2**30

    s = ledger_start()
    now = datetime.now(UTC)
    universe = args.symbols or backfill_universe(store_symbols(ds.data_root))
    with (args.out_dir / "results.jsonl").open("a") as out:
        for symbol in universe:
            window = symbol_window(ds.data_root, symbol, s, now=now)
            if window is None:
                result = SymbolResult(symbol, stopped="no_stored_regular")
            else:
                chunks = month_chunks(*window, now=now)
                result = backfill_symbol(
                    ds, symbol, chunks, free_gib=free_gib, progress=args.out_dir / "progress.jsonl"
                )
                result.anomalies.insert(0, f"window {window[0]}..{window[1]}")
            out.write(json.dumps(asdict(result)) + "\n")
            out.flush()
            print(
                f"{symbol}: written={result.chunks_written} rows={result.rows_written} "
                f"unverified={result.unverified_rows} stopped={result.stopped}",
                flush=True,
            )
            if result.stopped == "disk_below_50_gib":
                break
    report = hash_changes(json.loads(before.read_text()), pre_2026_hashes(ds.data_root))
    print("E14: " + " ".join(f"files_{k}={v}" for k, v in report.items()))
    return 3 if report["changed"] or report["missing"] else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
