"""The 2026 extended-hours tail append (Oracle record 2026-11-29, E19 disposition, B11-B14).

Store mechanics on hand-built frames in a temporary store, as the store tests
elsewhere in this suite use; never market evidence, and no network.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import polars as pl
import pytest

from liq.data import extended_tail
from liq.data.calendar import regular_sessions
from liq.data.exceptions import ProviderError
from liq.data.extended_tail import (
    ARM,
    SymbolTail,
    TailRefused,
    WatchedService,
    check_root,
    check_store_job,
    check_token_file,
    check_window,
    run_tail,
    tail_hashes,
    tail_symbol,
    watched_provider,
)
from liq.store import key_builder
from liq.store.parquet import ParquetStore

ET = ZoneInfo("America/New_York")
SYMBOL = "AAPL"
#: Sunday 2026-11-29, 23:00 New York: the last completed session is Friday the 27th.
NOW = datetime(2026, 11, 29, 23, 0, tzinfo=ET).astimezone(UTC)
EXTENDED_END = date(2026, 6, 1)  # a Monday
REGULAR_END = date(2026, 8, 12)


def _at(day: date, hh: int, mm: int = 0) -> datetime:
    return datetime(day.year, day.month, day.day, hh, mm, tzinfo=ET).astimezone(UTC)


def _bars(stamps: list[datetime], close: float = 1.1) -> pl.DataFrame:
    n = len(stamps)
    return pl.DataFrame(
        {
            "timestamp": stamps,
            "open": [1.0] * n,
            "high": [1.2] * n,
            "low": [0.9] * n,
            "close": [close] * n,
            "volume": [100.0] * n,
        },
        schema_overrides={"timestamp": pl.Datetime("us", "UTC")},
    )


def _regular(days: list[date]) -> list[datetime]:
    return [_at(d, 10) for d in days]


def _extended(days: list[date]) -> list[datetime]:
    """A pre-market minute and the last post-market minute (20:00 New York, the next
    UTC day) of each session."""
    return [s for d in days for s in (_at(d, 8), _at(d, 20))]


def _store(
    root: Path,
    symbol: str = SYMBOL,
    *,
    extended_end: date | None = EXTENDED_END,
    regular_end: date = REGULAR_END,
) -> None:
    store = ParquetStore(str(root))
    regular_days = regular_sessions(date(2026, 5, 26), regular_end)
    store.write(f"tradestation/{key_builder.bars(symbol, '1m')}", _bars(_regular(regular_days)))
    if extended_end is not None:
        days = regular_sessions(date(2026, 5, 26), extended_end)
        store.write(
            f"tradestation_extended/{key_builder.bars(symbol, '1m')}", _bars(_extended(days))
        )


class _Venue:
    """Serves the stored regular minute of each session (``revised`` close for the
    sessions in ``revise``) and its extended minutes; records every request."""

    name = "tradestation"

    def __init__(self, *, revise: frozenset[date] = frozenset(), fail: bool = False) -> None:
        self.revise = revise
        self.fail = fail
        self.calls: list[tuple[str, date, date]] = []
        self.refresh_token: str | None = "rt"

    def fetch_bars(
        self, symbol: str, start: date, end: date, *, timeframe: str, sessiontemplate: str
    ) -> pl.DataFrame:
        assert (timeframe, sessiontemplate) == ("1m", "USEQPreAndPost")
        self.calls.append((symbol, start, end))
        if self.fail:
            raise ProviderError("TradeStation API error: 503")
        days = regular_sessions(start - timedelta(days=1), end)
        frames = [_bars(_extended(days))]
        for d in days:
            frames.append(_bars(_regular([d]), close=1.15 if d in self.revise else 1.1))
        frame = pl.concat(frames)
        lo = datetime(start.year, start.month, start.day, tzinfo=UTC)
        hi = datetime(end.year, end.month, end.day, tzinfo=UTC) + timedelta(days=1)
        return frame.filter((pl.col("timestamp") >= lo) & (pl.col("timestamp") < hi)).sort(
            "timestamp"
        )


def _service(root: Path, venue: _Venue) -> WatchedService:
    return WatchedService(root, venue)  # type: ignore[arg-type]


def _tail(root: Path, venue: _Venue, *, now: datetime = NOW, **kw: object) -> SymbolTail:
    return tail_symbol(
        _service(root, venue),
        kw.pop("symbol", SYMBOL),  # type: ignore[arg-type]
        now=now,
        progress=root / "progress.jsonl",
        free_gib=kw.pop("free_gib", lambda: 100.0),  # type: ignore[arg-type]
        clock=kw.pop("clock", lambda: NOW),  # type: ignore[arg-type]
    )


def _extended_rows(root: Path, symbol: str = SYMBOL) -> pl.DataFrame:
    return ParquetStore(str(root)).read(f"tradestation_extended/{key_builder.bars(symbol, '1m')}")


# --- where each symbol starts and ends ------------------------------------------------------


class TestStart:
    def test_starts_the_session_after_the_last_stored_extended_session(
        self, tmp_path: Path
    ) -> None:
        """The stored 2026-06-01 post-market minute ends 00:00 UTC on 06-02; its session is 06-01."""
        _store(tmp_path)
        venue = _Venue()

        result = _tail(tmp_path, venue)

        assert venue.calls[0][1] == date(2026, 6, 2)
        assert result.first == "2026-06-02"

    def test_a_stored_extended_session_is_never_written_again(self, tmp_path: Path) -> None:
        _store(tmp_path)
        before = _extended_rows(tmp_path)

        _tail(tmp_path, _Venue())

        after = _extended_rows(tmp_path)
        old = after.filter(pl.col("timestamp") <= before.get_column("timestamp").max())
        assert old.equals(before)

    def test_starts_after_the_last_session_recorded_in_the_progress_file(
        self, tmp_path: Path
    ) -> None:
        _store(tmp_path)
        rows = [
            {
                "symbol": SYMBOL,
                "chunk_start": "2026-06-02",
                "chunk_end": "2026-06-30",
                "outcome": "appended",
            },
            {
                "symbol": SYMBOL,
                "chunk_start": "2026-07-01",
                "chunk_end": "2026-07-31",
                "outcome": "held",
            },
            {
                "symbol": "MSFT",
                "chunk_start": "2026-07-01",
                "chunk_end": "2026-07-31",
                "outcome": "appended",
            },
        ]
        (tmp_path / "progress.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        venue = _Venue()

        _tail(tmp_path, venue)

        assert venue.calls[0][1:] == (date(2026, 7, 1), date(2026, 7, 31))

    def test_a_current_symbol_fetches_nothing(self, tmp_path: Path) -> None:
        _store(tmp_path, extended_end=REGULAR_END)
        venue = _Venue()

        result = _tail(tmp_path, venue)

        assert result.status == "current"
        assert venue.calls == []


class TestEnd:
    def test_ends_at_the_last_stored_regular_session_not_its_month_end(
        self, tmp_path: Path
    ) -> None:
        _store(tmp_path)
        venue = _Venue()

        result = _tail(tmp_path, venue)

        assert [c[1:] for c in venue.calls] == [
            (date(2026, 6, 2), date(2026, 6, 30)),
            (date(2026, 7, 1), date(2026, 7, 31)),
            (date(2026, 8, 1), date(2026, 8, 12)),
        ]
        assert (result.status, result.last) == ("appended", "2026-08-12")

    def test_ends_at_the_last_completed_session_when_earlier(self, tmp_path: Path) -> None:
        _store(tmp_path)
        venue = _Venue()
        now = datetime(2026, 7, 15, 23, 0, tzinfo=ET).astimezone(UTC)

        _tail(tmp_path, venue, now=now)

        assert venue.calls[-1][2] == date(2026, 7, 15)


def test_a_symbol_without_an_extended_tree_is_skipped(tmp_path: Path) -> None:
    _store(tmp_path, extended_end=None)
    venue = _Venue()

    result = _tail(tmp_path, venue)

    assert result.status == "no_extended_tree"
    assert venue.calls == []
    assert not (tmp_path / "tradestation_extended").exists()


# --- what a run writes and records -----------------------------------------------------------


def test_appends_counts_and_progress(tmp_path: Path) -> None:
    _store(tmp_path)

    result = _tail(tmp_path, _Venue())

    sessions = len(regular_sessions(date(2026, 6, 2), REGULAR_END))
    assert (result.sessions, result.rows) == (sessions, 2 * sessions - 3)  # one per chunk end
    assert result.unverified == 3  # each chunk's first minute is the previous session's post
    assert result.chunks[0]["matched"] == len(regular_sessions(date(2026, 6, 2), date(2026, 6, 30)))
    assert {c["hold"] for c in result.chunks} == {None}
    progress = [json.loads(x) for x in (tmp_path / "progress.jsonl").read_text().splitlines()]
    assert [(p["chunk_end"], p["outcome"]) for p in progress] == [
        ("2026-06-30", "appended"),
        ("2026-07-31", "appended"),
        ("2026-08-12", "appended"),
    ]
    assert not any(isinstance(v, float) for c in result.chunks for v in c.values())


def test_a_basis_signature_holds_the_symbol_and_writes_nothing(tmp_path: Path) -> None:
    _store(tmp_path)
    before = _extended_rows(tmp_path)
    july = frozenset(regular_sessions(date(2026, 7, 1), date(2026, 7, 31)))
    venue = _Venue(revise=july)

    result = _tail(tmp_path, venue)

    assert (result.status, result.hold) == ("held", "basis")
    assert len(venue.calls) == 2, "no later month is fetched"
    held = result.chunks[-1]
    assert (held["outcome"], held["price_differing"], held["matched"]) == ("held", len(july), 0)
    june = _extended_rows(tmp_path)
    assert june.filter(pl.col("timestamp") >= _at(date(2026, 7, 1), 0)).is_empty()
    assert june.height > before.height  # June was written before the hold


def test_a_sub_majority_revision_is_written_and_counted(tmp_path: Path) -> None:
    _store(tmp_path)
    venue = _Venue(revise=frozenset({date(2026, 6, 2)}))

    result = _tail(tmp_path, venue)

    assert result.status == "appended"
    assert result.chunks[0]["price_differing"] == 1


def test_a_provider_failure_skips_the_symbol_without_a_retry(tmp_path: Path) -> None:
    _store(tmp_path)
    venue = _Venue(fail=True)

    result = _tail(tmp_path, venue)

    assert result.status == "failed:ProviderError"
    assert len(venue.calls) == 1


def test_low_disk_stops_before_fetching(tmp_path: Path) -> None:
    _store(tmp_path)
    venue = _Venue()

    result = _tail(tmp_path, venue, free_gib=lambda: 49.9)

    assert result.status == "disk_below_50_gib"
    assert venue.calls == []


def test_the_window_closing_stops_before_the_next_chunk(tmp_path: Path) -> None:
    _store(tmp_path)
    venue = _Venue()
    closing = iter([NOW, datetime(2026, 11, 30, 3, 45, tzinfo=ET)])

    result = _tail(tmp_path, venue, clock=lambda: next(closing))

    assert result.status == "window_closed"
    assert len(venue.calls) == 1


class TestRun:
    def _run(self, root: Path, venue: _Venue, symbols: list[str]) -> dict[str, int]:
        return run_tail(
            _service(root, venue),
            symbols,
            now=NOW,
            progress=root / "progress.jsonl",
            results=root / "results.jsonl",
            free_gib=lambda: 100.0,
            clock=lambda: NOW,
        )

    def test_counts_statuses_and_usage_log_entries(self, tmp_path: Path) -> None:
        _store(tmp_path)
        _store(tmp_path, "COST", extended_end=None)

        summary = self._run(tmp_path, _Venue(), [SYMBOL, "COST"])

        assert summary["appended"] == summary["no_extended_tree"] == 1
        log = (tmp_path / "lockbox_usage_log.jsonl").read_text().splitlines()
        assert summary["usage_log_entries"] == len(log) > 0
        assert {json.loads(x)["arm_id"] for x in log} == {ARM}
        results = [json.loads(x) for x in (tmp_path / "results.jsonl").read_text().splitlines()]
        assert [r["symbol"] for r in results] == [SYMBOL, "COST"]

    def test_a_rotated_refresh_token_stops_the_run(self, tmp_path: Path) -> None:
        _store(tmp_path)
        _store(tmp_path, "MSFT")
        venue = _Venue()
        fetch = venue.fetch_bars

        def rotating(*args: object, **kwargs: object) -> pl.DataFrame:
            venue.refresh_token = "rotated"
            return fetch(*args, **kwargs)  # type: ignore[arg-type]

        venue.fetch_bars = rotating  # type: ignore[method-assign]

        with pytest.raises(TailRefused, match="rotated"):
            self._run(tmp_path, venue, [SYMBOL, "MSFT"])
        assert {c[0] for c in venue.calls} == {SYMBOL}

    def test_reads_missing_from_the_usage_log_are_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _store(tmp_path)
        monkeypatch.setattr(extended_tail, "usage_entries", lambda _root: 0)

        with pytest.raises(TailRefused, match="usage log"):
            self._run(tmp_path, _Venue(), [SYMBOL])

    def test_low_disk_stops_the_run(self, tmp_path: Path) -> None:
        _store(tmp_path)
        _store(tmp_path, "MSFT")
        venue = _Venue()

        summary = run_tail(
            _service(tmp_path, venue),
            [SYMBOL, "MSFT"],
            now=NOW,
            progress=tmp_path / "progress.jsonl",
            results=tmp_path / "results.jsonl",
            free_gib=lambda: 10.0,
            clock=lambda: NOW,
        )

        assert summary["disk_below_50_gib"] == 1
        assert "MSFT" not in (tmp_path / "results.jsonl").read_text()


def test_the_watched_service_reads_tradestation_only(tmp_path: Path) -> None:
    with pytest.raises(TailRefused, match="oanda"):
        _service(tmp_path, _Venue())._get_provider("oanda")


# --- when it may run ------------------------------------------------------------------------


def _ny(y: int, m: int, d: int, hh: int, mm: int) -> datetime:
    return datetime(y, m, d, hh, mm, tzinfo=ET).astimezone(UTC)


#: Evening and next morning of an ordinary night and of both 2026 DST transition nights.
NIGHTS = [
    ((2026, 6, 9), (2026, 6, 10)),
    ((2026, 3, 7), (2026, 3, 8)),
    ((2026, 10, 31), (2026, 11, 1)),
]


@pytest.mark.parametrize(("evening", "morning"), NIGHTS)
class TestWindow:
    def test_refused_at_2059(self, evening: tuple[int, int, int], morning: object) -> None:
        with pytest.raises(TailRefused, match="21:00"):
            check_window(_ny(*evening, 20, 59))

    def test_admitted_at_2100(self, evening: tuple[int, int, int], morning: object) -> None:
        check_window(_ny(*evening, 21, 0))

    def test_admitted_at_0344(self, evening: object, morning: tuple[int, int, int]) -> None:
        check_window(_ny(*morning, 3, 44))

    def test_refused_at_0345(self, evening: object, morning: tuple[int, int, int]) -> None:
        with pytest.raises(TailRefused, match="03:45"):
            check_window(_ny(*morning, 3, 45))


class TestStoreJob:
    """On a night the regular store job is loaded, the tail waits for its completion line."""

    LINE = "store-append through 2026-11-27: appended 32  rows 12345  failed 0\n"

    def test_not_loaded_needs_no_log(self, tmp_path: Path) -> None:
        check_store_job(NOW, loaded=False, log=tmp_path / "absent.log")

    def test_loaded_without_tonights_line_is_refused(self, tmp_path: Path) -> None:
        log = tmp_path / "store.out.log"
        log.write_text(self.LINE.replace("11-27", "11-26"))
        with pytest.raises(TailRefused, match="store job"):
            check_store_job(NOW, loaded=True, log=log)

    def test_loaded_without_a_log_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(TailRefused, match="store job"):
            check_store_job(NOW, loaded=True, log=tmp_path / "absent.log")

    def test_loaded_with_tonights_line_is_admitted(self, tmp_path: Path) -> None:
        log = tmp_path / "store.out.log"
        log.write_text("other\n" + self.LINE)
        check_store_job(NOW, loaded=True, log=log)

    def test_loaded_is_read_from_launchctl(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen: list[list[str]] = []

        def run(cmd: list[str], **_: object) -> SimpleNamespace:
            seen.append(cmd)
            return SimpleNamespace(returncode=113)

        monkeypatch.setattr(extended_tail.subprocess, "run", run)
        assert extended_tail.store_job_loaded() is False
        assert seen == [["launchctl", "list", extended_tail.STORE_JOB]]


def test_the_store_root_must_hold_a_tradestation_tree(tmp_path: Path) -> None:
    with pytest.raises(TailRefused, match="tradestation"):
        check_root(tmp_path)
    (tmp_path / "tradestation").mkdir()
    assert check_root(tmp_path) == tmp_path


# --- credentials ----------------------------------------------------------------------------


class TestCredentials:
    def test_a_0600_token_file_of_this_user_is_accepted(self, tmp_path: Path) -> None:
        token = tmp_path / "token"
        token.write_text("")
        token.chmod(0o600)
        check_token_file(token)

    @pytest.mark.parametrize("mode", [0o640, 0o604])
    def test_a_group_or_world_readable_token_file_is_refused(
        self, tmp_path: Path, mode: int
    ) -> None:
        token = tmp_path / "token"
        token.write_text("")
        token.chmod(mode)
        with pytest.raises(TailRefused, match="0600"):
            check_token_file(token)

    def test_a_missing_token_file_or_a_directory_is_refused(self, tmp_path: Path) -> None:
        for path in (tmp_path / "absent", tmp_path):
            with pytest.raises(TailRefused, match="0600"):
                check_token_file(path)

    def test_another_users_token_file_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        token = tmp_path / "token"
        token.write_text("")
        token.chmod(0o600)
        other = os.getuid() + 1
        monkeypatch.setattr(extended_tail.os, "getuid", lambda: other)
        with pytest.raises(TailRefused, match="0600"):
            check_token_file(token)

    def test_token_persistence_must_be_off(self, monkeypatch: pytest.MonkeyPatch) -> None:
        settings = SimpleNamespace(tradestation_persist_refresh_token=True)
        monkeypatch.setattr(extended_tail, "get_settings", lambda: settings)
        monkeypatch.setattr(
            extended_tail, "create_tradestation_provider", lambda _s: pytest.fail("created")
        )
        with pytest.raises(TailRefused, match="TRADESTATION_PERSIST_REFRESH_TOKEN"):
            watched_provider()

    def test_with_persistence_off_the_provider_comes_from_settings(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings = SimpleNamespace(tradestation_persist_refresh_token=False)
        monkeypatch.setattr(extended_tail, "get_settings", lambda: settings)
        monkeypatch.setattr(extended_tail, "create_tradestation_provider", lambda s: ("venue", s))
        assert watched_provider() == ("venue", settings)


# --- the byte check -------------------------------------------------------------------------


def test_tail_hashes_cover_pre_2026_extended_and_regular_files_by_bytes_and_size(
    tmp_path: Path,
) -> None:
    for rel in [
        "tradestation_extended/SPY/bars/1m/year=2025/month=12/a.parquet",
        "tradestation_extended/SPY/bars/1m/year=2026/month=01/b.parquet",
        "tradestation/SPY/bars/1m/year=2025/month=12/c.parquet",
        "tradestation/SPY/bars/1d/year=2019/d.parquet",
        "tradestation/SPY/bars/5m/year=2019/e.parquet",
    ]:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(rel.encode())

    before = tail_hashes(tmp_path)

    assert sorted(before) == [
        "tradestation/SPY/bars/1d/year=2019/d.parquet",
        "tradestation/SPY/bars/1m/year=2025/month=12/c.parquet",
        "tradestation_extended/SPY/bars/1m/year=2025/month=12/a.parquet",
    ]
    for rel in [
        "tradestation/SPY/bars/1m/year=2025/month=12/c.parquet",
        "tradestation_extended/SPY/bars/1m/year=2025/month=12/a.parquet",
    ]:
        path = tmp_path / rel
        data = path.read_bytes()
        path.unlink()
        path.write_bytes(data)  # a swap's identical-bytes rewrite: new inode and mtime
        os.utime(path, ns=(1, 1))
    assert tail_hashes(tmp_path) == before
    path.write_bytes(data + b"x")
    assert tail_hashes(tmp_path) != before
