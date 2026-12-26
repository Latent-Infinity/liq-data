"""Append TradeStation extended-hours minutes after the extended key's stored end.

Oracle record ``oracle-tradestation-extended-backfill-e19-disposition-2026-11-29.md``
(the 2026 extended tail), mirroring the store daily-context record's I1-I13.
Writes only the ``tradestation_extended`` key, one calendar month per
``DataService.fetch(save=True, mode="append")`` call; ``DataService.backfill``
is never used. Each symbol runs from the New York session after the later of
its last stored extended session and the last session this tail recorded as
appended in its own progress file, to the earlier of the last completed session
and the symbol's last stored regular session. A stored extended session is
therefore never fetched again, interior gaps are never filled, a symbol without
an extended tree is never seeded, and the regular store is never written.

It runs only between 21:00 and 03:45 New York time, after the regular store
job's completion line on a night that job is loaded, with refresh-token
persistence off. What it reports is counts, holds and dates, never a value.

Run::

    uv run python -m liq.data.extended_tail --data-root ROOT --out-dir DIR \\
        --progress FILE --token-file FILE [--store-job-log FILE] [--symbols SYM ...]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import subprocess
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import polars as pl

from liq.data.calendar import last_completed_session, regular_sessions
from liq.data.extended_backfill import (
    MIN_FREE_GIB,
    backfill_universe,
    hash_changes,
    month_chunks,
    pre_2026_hashes,
)
from liq.data.extended_depth_probe import store_symbols
from liq.data.extended_hours import (
    DuplicateStampConflictError,
    ExtendedOverlapMismatchError,
    OverlapCounts,
)
from liq.data.service import DataService
from liq.data.settings import create_tradestation_provider, get_settings

ARM = "tradestation_ext_tail"
PURPOSE = "dev_smoke"
EXTENDED_KEY = "tradestation_extended"
NEW_YORK = ZoneInfo("America/New_York")
#: E10's window cut at the EH13 pre-market pause. No regular session falls inside it.
WINDOW_OPENS = time(21, 0)
WINDOW_CLOSES = time(3, 45)
STORE_JOB = "com.latentinfinity.liq-alert.tradestation.store"
STORE_JOB_LOG = Path("~/liq-alert-tradestation/logs/store.out.log")
USAGE_LOG = "lockbox_usage_log.jsonl"
#: Statuses that stop the whole run, not only the symbol.
RUN_STOPS = ("disk_below_50_gib", "window_closed")


class TailRefused(RuntimeError):
    """The tail refuses to start or to continue; nothing further is fetched."""


# --- preconditions --------------------------------------------------------------------------


def in_window(now: datetime) -> bool:
    clock = now.astimezone(NEW_YORK).time()
    return clock >= WINDOW_OPENS or clock < WINDOW_CLOSES


def check_window(now: datetime) -> None:
    if not in_window(now):
        raise TailRefused("the extended tail runs only from 21:00 to 03:45 New York time")


def store_job_loaded() -> bool:
    """Whether launchd has the regular store job loaded (read only)."""
    listed = subprocess.run(["launchctl", "list", STORE_JOB], capture_output=True, check=False)
    return listed.returncode == 0


def check_store_job(now: datetime, *, loaded: bool, log: Path) -> None:
    """On a night the regular store job is loaded, start only after its log shows that
    night's completion: the ``store-append through <last completed session>`` line."""
    if not loaded:
        return
    line = f"store-append through {last_completed_session(now).isoformat()}"
    text = log.read_text(encoding="utf-8") if log.is_file() else ""
    if line not in text:
        raise TailRefused(f"the store job is loaded and its log has no '{line}' line yet")


def check_root(root: Path) -> Path:
    """The store root, named explicitly and holding a TradeStation tree."""
    if not (root / "tradestation").is_dir():
        raise TailRefused(f"{root} holds no tradestation/ tree")
    return root


def check_token_file(path: Path) -> None:
    """Refuse unless the refresh-token file is the running user's alone (mode 0600).

    Only its metadata is read; the credentials reach the provider by env-var name.
    """
    try:
        info = path.stat()
    except OSError:
        info = None
    if (
        info is None
        or not stat.S_ISREG(info.st_mode)
        or info.st_uid != os.getuid()
        or info.st_mode & 0o077
    ):
        raise TailRefused(
            "the TradeStation token file must exist, belong to the user running this "
            "process, and be mode 0600"
        )


def watched_provider() -> Any:
    """liq-data's TradeStation provider, refused unless token persistence is off, so a
    rotated refresh token stops the run instead of being written to a ``.env``."""
    settings = get_settings()
    if settings.tradestation_persist_refresh_token:
        raise TailRefused("TRADESTATION_PERSIST_REFRESH_TOKEN must be false for the tail")
    return create_tradestation_provider(settings)


class WatchedService(DataService):
    """A ``DataService`` whose TradeStation provider is the one instance the run
    watches for a refresh-token rotation."""

    def __init__(self, data_root: Path, venue: Any) -> None:
        super().__init__(data_root=data_root)
        self.venue = venue

    def _get_provider(self, provider_name: str) -> Any:
        if provider_name.lower() != "tradestation":
            raise TailRefused(f"the extended tail reads TradeStation only, not {provider_name}")
        return self.venue


def tail_hashes(root: Path) -> dict[str, str]:
    """SHA-256 and size of every pre-2026 file under ``tradestation_extended/*/bars/1m``
    and ``tradestation/*/bars/{1m,1d}``; a swap's identical-bytes rewrite is no change."""
    regular = pre_2026_hashes(root, pin_stat=False)
    return regular | pre_2026_hashes(root, key=EXTENDED_KEY, timeframes=("1m",), pin_stat=False)


def usage_entries(root: Path) -> int:
    """Usage-log entries under this tail's arm."""
    log = root / USAGE_LOG
    if not log.is_file():
        return 0
    return sum(
        json.loads(line).get("arm_id") == ARM
        for line in log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )


# --- one symbol -----------------------------------------------------------------------------


@dataclass
class SymbolTail:
    """One symbol's run: counts, holds and dates, never a value."""

    symbol: str
    status: str = "current"
    first: str | None = None
    last: str | None = None
    sessions: int = 0
    rows: int = 0
    unverified: int = 0
    hold: str | None = None
    chunks: list[dict[str, Any]] = field(default_factory=list)


_NY_DATE = pl.col("timestamp").dt.convert_time_zone("America/New_York").dt.date()


def _last_session(service: DataService, key: str, symbol: str) -> date:
    """The New York bar-end date of the key's last stored minute."""
    frame = service.load(key, symbol, "1m", purpose=PURPOSE, arm_id=ARM)
    return frame.select(_NY_DATE.max()).item()


def _appended_through(progress: Path, symbol: str) -> date | None:
    if not progress.exists():
        return None
    ends = [
        row["chunk_end"]
        for row in map(json.loads, progress.read_text().splitlines())
        if row["symbol"] == symbol and row["outcome"] == "appended"
    ]
    return date.fromisoformat(max(ends)) if ends else None


def tail_span(
    service: DataService, symbol: str, *, now: datetime, progress: Path
) -> tuple[date, date] | str:
    """The sessions to append, or ``no_extended_tree`` / ``current``."""
    if not service.exists(EXTENDED_KEY, symbol, "1m"):
        return "no_extended_tree"
    stored = _last_session(service, EXTENDED_KEY, symbol)
    after = max(stored, _appended_through(progress, symbol) or stored)
    end = min(last_completed_session(now), _last_session(service, "tradestation", symbol))
    sessions = regular_sessions(after + timedelta(days=1), end)
    return (sessions[0], end) if sessions else "current"


def _chunk(first: date, last: date, outcome: str, counts: OverlapCounts, **extra: int) -> dict:
    return {
        "chunk_start": first.isoformat(),
        "chunk_end": last.isoformat(),
        "outcome": outcome,
        **extra,
        **asdict(counts),
    }


def tail_symbol(
    service: DataService,
    symbol: str,
    *,
    now: datetime,
    progress: Path,
    free_gib: Callable[[], float],
    clock: Callable[[], datetime],
) -> SymbolTail:
    """Append one symbol's sessions month by month; a hold or a failure ends it."""
    result = SymbolTail(symbol)
    try:
        span = tail_span(service, symbol, now=now, progress=progress)
        if isinstance(span, str):
            result.status = span
            return result
        result.status, result.first, result.last = "appended", *(d.isoformat() for d in span)
        for first, last in month_chunks(*span, now=now):
            if free_gib() < MIN_FREE_GIB:
                result.status = "disk_below_50_gib"
                break
            if not in_window(clock()):
                result.status = "window_closed"
                break
            try:
                frame = service.fetch(
                    EXTENDED_KEY,
                    symbol,
                    first,
                    last,
                    timeframe="1m",
                    save=True,
                    mode="append",
                    purpose=PURPOSE,
                    arm_id=ARM,
                )
            except (ExtendedOverlapMismatchError, DuplicateStampConflictError) as held:
                result.status, result.hold = "held", held.counts.hold
                result.chunks.append(_chunk(first, last, "held", held.counts))
                _record(progress, symbol, result.chunks[-1])
                break
            counts = service.last_extended_counts
            assert counts is not None  # set by every extended-key fetch
            sessions = frame.select(_NY_DATE.n_unique()).item()
            result.sessions += sessions
            result.rows += frame.height
            result.unverified += counts.unverified_extended
            result.chunks.append(
                _chunk(first, last, "appended", counts, rows=frame.height, sessions=sessions)
            )
            _record(progress, symbol, result.chunks[-1])
    except Exception as exc:  # noqa: BLE001 -- skip the symbol for this run, counted, no retry
        result.status = f"failed:{type(exc).__name__}"
    return result


def _record(progress: Path, symbol: str, chunk: dict[str, Any]) -> None:
    with progress.open("a") as fh:
        fh.write(json.dumps({"symbol": symbol, **chunk}) + "\n")


# --- the run --------------------------------------------------------------------------------


def run_tail(
    service: WatchedService,
    symbols: Sequence[str],
    *,
    now: datetime,
    progress: Path,
    results: Path,
    free_gib: Callable[[], float],
    clock: Callable[[], datetime],
) -> dict[str, int]:
    """Tail each symbol in turn; returns status counts and the usage-log entries gained."""
    token = service.venue.refresh_token
    logged = usage_entries(service.data_root)
    statuses: Counter[str] = Counter()
    with results.open("a") as out:
        for symbol in symbols:
            result = tail_symbol(
                service, symbol, now=now, progress=progress, free_gib=free_gib, clock=clock
            )
            statuses[result.status] += 1
            out.write(json.dumps(asdict(result)) + "\n")
            out.flush()
            print(
                f"{symbol}: status={result.status} sessions={result.sessions} rows={result.rows} "
                f"unverified={result.unverified} hold={result.hold} "
                f"first={result.first} last={result.last}",
                flush=True,
            )
            if service.venue.refresh_token != token:
                raise TailRefused(
                    "the TradeStation refresh token rotated during the tail. Persistence is "
                    "off, so the run stops; the operator must log in again."
                )
            if result.status in RUN_STOPS:
                break
    gained = usage_entries(service.data_root) - logged
    if gained <= 0 and statuses.keys() & {"appended", "current", "held"}:
        raise TailRefused("the tail's reads were not recorded in the lockbox usage log")
    return {**statuses, "usage_log_entries": gained}


def main(argv: Sequence[str] | None = None) -> int:  # pragma: no cover -- live ingest entry point
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--progress", type=Path, required=True)
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--store-job-log", type=Path, default=STORE_JOB_LOG)
    parser.add_argument("--symbols", nargs="*", help="limit to these symbols (default: universe)")
    args = parser.parse_args(argv)
    root = args.data_root

    def free_gib() -> float:
        return shutil.disk_usage(root).free / 2**30

    now = datetime.now(UTC)
    try:
        check_window(now)
        check_root(root)
        check_store_job(now, loaded=store_job_loaded(), log=args.store_job_log.expanduser())
        check_token_file(args.token_file)
        if free_gib() < MIN_FREE_GIB:
            raise TailRefused(f"free disk is below {MIN_FREE_GIB:.0f} GiB")
        service = WatchedService(root, watched_provider())
    except TailRefused as exc:
        print(f"refused: {exc}")
        return 2
    args.out_dir.mkdir(parents=True, exist_ok=True)
    before = tail_hashes(root)
    (args.out_dir / "hashes-before.json").write_text(json.dumps(before))
    print(f"free_gib={free_gib():.1f}", flush=True)
    code = 0
    try:
        summary = run_tail(
            service,
            args.symbols or backfill_universe(store_symbols(root)),
            now=now,
            progress=args.progress,
            results=args.out_dir / "results.jsonl",
            free_gib=free_gib,
            clock=lambda: datetime.now(UTC),
        )
        print("summary: " + " ".join(f"{k}={v}" for k, v in sorted(summary.items())))
    except TailRefused as exc:
        print(f"stopped: {exc}")
        code = 2
    after = tail_hashes(root)
    (args.out_dir / "hashes-after.json").write_text(json.dumps(after))
    report = hash_changes(before, after)
    print("bytes: " + " ".join(f"files_{k}={v}" for k, v in report.items()))
    return 3 if report["changed"] or report["missing"] else code


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
