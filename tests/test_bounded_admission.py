"""Guarded exact-datetime admission of one pinned parquet read.

Every value here is UNIT: neutral paths, an all-zero digest, one-row
declarations, integer nanosecond bounds, TEST-ONLY limits and a TEST-ONLY
terminal window. No bar, price or volume series is built, settings never read
a ``.env``, and the store root is an empty temporary directory that must stay
empty.
"""

import errno
import inspect
import json
from collections.abc import Callable
from dataclasses import fields
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from pydantic_settings import SettingsConfigDict

from liq.data.exceptions import (
    LockboxViolationError,
    UndeclaredReadError,
)
from liq.data.service import DataService
from liq.data.settings import LiqDataSettings
from liq.store import key_builder
from liq.store.bounded_parquet import ParquetProjection, PinnedReadLimits, PinnedReadRefused
from liq.store.timestamp_metadata import (
    PinnedParquetFile,
    TimestampFileMetadata,
    TimestampRowGroupMetadata,
)

ADAPTER = "read_pinned_window"
ARM = "unit-bounded-admission"
GOVERNED = "tradestation"  # UNIT resolves to the existing campaign cohort dataset
UNCLASSIFIED = "kraken"  # outside the ledger mapping and the ungoverned allow-list
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
LIMITS = PinnedReadLimits(*[1] * len(fields(PinnedReadLimits)))  # TEST-ONLY
TERMINAL = (datetime(2022, 1, 3, tzinfo=UTC), datetime(2022, 1, 4, tzinfo=UTC))  # TEST-ONLY
SENTINEL = object()
SESSION = (datetime(2024, 3, 8, 14, 30, tzinfo=UTC), datetime(2024, 3, 8, 21, tzinfo=UTC))
US = timedelta(microseconds=1)
HOUR = timedelta(hours=1)
# The adapter classifies once for its lockbox check and the guard classifies again.
GUARDED = ["classify_read", "classify_read", "assert_period_allowed"]


class _NoDotenvSettings(LiqDataSettings):
    model_config = SettingsConfigDict(env_file=None, extra="ignore")


def _ns(moment: datetime) -> int:
    return (moment - EPOCH) // US * 1_000


def _key_path(provider: str, name: str = "unit.parquet") -> str:
    return f"{provider}/{key_builder.bars('UNIT', '1m')}/{name}"


def _expected(lo_ns: int, hi_ns: int, path: str) -> TimestampFileMetadata:
    """UNIT one-row declaration whose single row group spans ``[lo_ns, hi_ns]``."""
    return TimestampFileMetadata(
        PinnedParquetFile(path, "0" * 64), 1, (TimestampRowGroupMetadata(0, 1, lo_ns, hi_ns),)
    )


def _at(start: datetime, provider: str = GOVERNED) -> TimestampFileMetadata:
    return _expected(_ns(start), _ns(start), _key_path(provider))


def _ledger(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _adapter(service: DataService) -> Callable[..., Any]:
    adapter = getattr(service, ADAPTER, None)
    assert callable(adapter), "DataService exposes no guarded exact-datetime admission adapter"
    return adapter


class _Trace:
    """Neutral callback recorder for guard, ledger, clock and source events."""

    def __init__(self, service: DataService, monkeypatch: pytest.MonkeyPatch) -> None:
        self.events: list[str] = []
        self.sources: list[dict[str, Any]] = []
        self.log_path = service.lockbox_guard.usage_log_path
        guard = service.lockbox_guard
        for name in (
            "classify_read",
            "assert_period_allowed",
            "record_ungoverned_read",
            "_append_log_entry",
        ):
            monkeypatch.setattr(guard, name, self._recording(name, getattr(guard, name)))
        monkeypatch.setattr("liq.data.service.read_pinned_parquet", self._source, raising=False)
        self.clock = self._clock

    def _recording(self, name: str, method: Callable[..., Any]) -> Callable[..., Any]:
        def record(*args: Any, **kwargs: Any) -> Any:
            self.events.append(name)
            return method(*args, **kwargs)

        return record

    def _clock(self) -> int:
        self.events.append("clock")
        return 0

    def _source(
        self,
        root: Path,
        expected: TimestampFileMetadata,
        projection: ParquetProjection,
        limits: PinnedReadLimits,
        *,
        clock_ns: Callable[[], int],
    ) -> object:
        self.events.append("source")
        self.sources.append(
            {
                "root": root,
                "expected": expected,
                "projection": projection,
                "limits": limits,
                "clock_ns": clock_ns,
                "ledger": _ledger(self.log_path),
            }
        )
        return SENTINEL

    def read(
        self,
        service: DataService,
        provider: str,
        expected: Any,
        projection: Any,
        *,
        purpose: str | None,
        arm_id: str = ARM,
        limits: Any = LIMITS,
        clock_ns: Any = None,
        terminal_window: Any = TERMINAL,
    ) -> Any:
        return _adapter(service)(
            provider,
            "UNIT",
            "1m",
            expected=expected,
            projection=projection,
            limits=limits,
            clock_ns=self.clock if clock_ns is None else clock_ns,
            terminal_window=terminal_window,
            purpose=purpose,
            arm_id=arm_id,
        )


@pytest.fixture
def service(tmp_path: Path) -> DataService:
    root = tmp_path / "root"
    root.mkdir()
    settings = _NoDotenvSettings(data_root=root)
    return DataService(settings=settings, data_root=root, research_log_root=tmp_path / "audit")


@pytest.fixture
def trace(service: DataService, monkeypatch: pytest.MonkeyPatch) -> _Trace:
    return _Trace(service, monkeypatch)


def _session_projection() -> ParquetProjection:
    return ParquetProjection(("timestamp",), *SESSION)


def _assert_nothing_reached(service: DataService, trace: _Trace, events: list[str]) -> None:
    assert trace.events == events
    assert trace.sources == []
    assert not trace.log_path.exists()
    assert list(service.data_root.iterdir()) == []


def test_guard_and_ledger_precede_the_only_source_call(service: DataService, trace: _Trace) -> None:
    projection = _session_projection()
    expected = _expected(_ns(SESSION[0]), _ns(SESSION[1]) - 1, _key_path(GOVERNED))

    result = trace.read(service, GOVERNED, expected, projection, purpose="discovery")

    assert result is SENTINEL
    assert trace.events == [*GUARDED, "_append_log_entry", "source"]
    (call,) = trace.sources
    assert call["root"] == service.data_root
    assert call["expected"] is expected
    assert call["projection"] is projection
    assert call["limits"] is LIMITS
    assert call["clock_ns"] is trace.clock
    (entry,) = call["ledger"]
    assert {key: entry[key] for key in ("dataset", "start", "end", "purpose", "arm_id")} == {
        "dataset": "tradestation_cohort_1m",
        "start": "2024-03-08",
        "end": "2024-03-08",
        "purpose": "discovery",
        "arm_id": ARM,
    }
    assert entry["final_portfolio_review"] is False
    assert "unbounded" not in entry
    assert list(service.data_root.iterdir()) == []


_MIDNIGHT_2026 = datetime(2026, 1, 1, tzinfo=UTC)  # existing campaign lockbox_start
_MIDNIGHT_2025 = datetime(2025, 1, 1, tzinfo=UTC)  # existing discovery/validation boundary


@pytest.mark.parametrize(
    ("purpose", "start", "end", "logged", "refused_events"),
    [
        # A half-open end at midnight excludes that midnight's date.
        ("validation", _MIDNIGHT_2026 - 3 * HOUR, _MIDNIGHT_2026, "2025-12-31", None),
        ("validation", _MIDNIGHT_2026 - 3 * HOUR, _MIDNIGHT_2026 + US, None, ["classify_read"]),
        ("discovery", _MIDNIGHT_2025 - 4 * HOUR, _MIDNIGHT_2025, "2024-12-31", None),
        ("discovery", _MIDNIGHT_2025 - 4 * HOUR, _MIDNIGHT_2025 + US, None, GUARDED),
        # An inclusive start keeps its own date.
        ("validation", _MIDNIGHT_2025, _MIDNIGHT_2025 + HOUR, "2025-01-01", None),
        ("validation", _MIDNIGHT_2025 - US, _MIDNIGHT_2025 + HOUR, None, GUARDED),
        # dev_smoke is refused from the program lockbox like every other purpose.
        ("dev_smoke", _MIDNIGHT_2026 - HOUR, _MIDNIGHT_2026, "2025-12-31", None),
        ("dev_smoke", _MIDNIGHT_2026, _MIDNIGHT_2026 + HOUR, None, ["classify_read"]),
        ("dev_smoke", _MIDNIGHT_2026 - HOUR, _MIDNIGHT_2026 + US, None, ["classify_read"]),
    ],
)
def test_exact_half_open_bounds_meet_existing_campaign_windows(
    service: DataService,
    trace: _Trace,
    purpose: str,
    start: datetime,
    end: datetime,
    logged: str | None,
    refused_events: list[str] | None,
) -> None:
    projection = ParquetProjection(("timestamp",), start, end)

    if refused_events is not None:
        with pytest.raises(LockboxViolationError):
            trace.read(service, GOVERNED, _at(start), projection, purpose=purpose)
        _assert_nothing_reached(service, trace, refused_events)
        return

    assert trace.read(service, GOVERNED, _at(start), projection, purpose=purpose) is SENTINEL
    (call,) = trace.sources
    assert call["projection"] is projection
    assert (projection.start_inclusive, projection.end_exclusive) == (start, end)
    (entry,) = call["ledger"]
    assert (entry["start"], entry["end"], entry["purpose"]) == (
        start.date().isoformat(),
        logged,
        purpose,
    )


@pytest.mark.parametrize("purpose", ["discovery", "dev_smoke"])
@pytest.mark.parametrize(
    ("start", "end", "admitted"),
    [
        (TERMINAL[0] - HOUR, TERMINAL[0], True),  # ends exactly where the terminal window starts
        (TERMINAL[0] - HOUR, TERMINAL[0] + US, False),
        (TERMINAL[0] + HOUR, TERMINAL[0] + 2 * HOUR, False),
        (TERMINAL[1] - US, TERMINAL[1] + HOUR, False),
        (TERMINAL[1], TERMINAL[1] + HOUR, True),  # starts exactly where it ends
    ],
)
def test_terminal_window_is_refused_for_every_purpose(
    service: DataService,
    trace: _Trace,
    purpose: str,
    start: datetime,
    end: datetime,
    admitted: bool,
) -> None:
    projection = ParquetProjection(("timestamp",), start, end)

    if admitted:
        assert trace.read(service, GOVERNED, _at(start), projection, purpose=purpose) is SENTINEL
        assert trace.events[-1] == "source"
        return

    with pytest.raises(LockboxViolationError):
        trace.read(service, GOVERNED, _at(start), projection, purpose=purpose)
    _assert_nothing_reached(service, trace, [])


@pytest.mark.parametrize("purpose", ["discovery", "dev_smoke"])
@pytest.mark.parametrize(
    "terminal_window",
    [
        None,
        (TERMINAL[0].replace(tzinfo=None), TERMINAL[1]),
        (TERMINAL[1], TERMINAL[0]),
        (TERMINAL[0], TERMINAL[0]),
        list(TERMINAL),
        (*TERMINAL, TERMINAL[1]),
    ],
    ids=["unbound", "naive", "reversed", "empty", "list", "three-bounds"],
)
def test_unbound_or_malformed_terminal_window_refuses_before_guard(
    service: DataService, trace: _Trace, purpose: str, terminal_window: Any
) -> None:
    with pytest.raises(PinnedReadRefused) as refused:
        trace.read(
            service,
            GOVERNED,
            _at(SESSION[0]),
            _session_projection(),
            purpose=purpose,
            terminal_window=terminal_window,
        )

    assert refused.value.reason_code == "invalid_contract"
    _assert_nothing_reached(service, trace, [])


_START_NS, _END_NS = _ns(SESSION[0]), _ns(SESSION[1])


@pytest.mark.parametrize("purpose", ["discovery", "dev_smoke"])
@pytest.mark.parametrize(
    ("lo", "hi", "admitted"),
    [
        (_START_NS, _END_NS - 1, True),  # first and last nanoseconds of [start, end)
        (_START_NS - 1, _START_NS, False),  # one nanosecond before the inclusive start
        (_START_NS, _END_NS, False),  # the exclusive end itself
    ],
)
def test_declared_row_groups_must_lie_inside_the_exact_interval(
    service: DataService,
    trace: _Trace,
    purpose: str,
    lo: int,
    hi: int,
    admitted: bool,
) -> None:
    expected = _expected(lo, hi, _key_path(GOVERNED))

    if admitted:
        assert (
            trace.read(service, GOVERNED, expected, _session_projection(), purpose=purpose)
            is SENTINEL
        )
        assert trace.events[-1] == "source"
        return

    with pytest.raises(PinnedReadRefused) as refused:
        trace.read(service, GOVERNED, expected, _session_projection(), purpose=purpose)
    assert refused.value.reason_code == "invalid_contract"
    _assert_nothing_reached(service, trace, [])


def test_undeclared_read_refuses_before_any_guard_or_source(
    service: DataService, trace: _Trace
) -> None:
    with pytest.raises(UndeclaredReadError):
        trace.read(service, GOVERNED, _at(SESSION[0]), _session_projection(), purpose=None)

    _assert_nothing_reached(service, trace, [])


def _tampered_projection() -> ParquetProjection:
    projection = _session_projection()
    object.__setattr__(projection, "end_exclusive", SESSION[1].replace(tzinfo=None))
    return projection


def _tampered_limits() -> PinnedReadLimits:
    limits = PinnedReadLimits(*[1] * len(fields(PinnedReadLimits)))
    object.__setattr__(limits, "deadline_ns", 0)
    return limits


@pytest.mark.parametrize("purpose", ["discovery", "dev_smoke"])
@pytest.mark.parametrize(
    "substitute",
    [
        {"expected": object()},
        {"projection": object()},
        {"projection": _tampered_projection()},
        {"limits": object()},
        {"limits": _tampered_limits()},
        {"clock_ns": 0},
    ],
    ids=["expected", "projection", "tampered-projection", "limits", "tampered-limits", "clock"],
)
def test_invalid_records_refuse_before_guard_ledger_or_source(
    service: DataService, trace: _Trace, purpose: str, substitute: dict[str, Any]
) -> None:
    request: dict[str, Any] = {
        "expected": _at(SESSION[0]),
        "projection": _session_projection(),
        **substitute,
    }

    with pytest.raises(PinnedReadRefused) as refused:
        trace.read(
            service,
            GOVERNED,
            request.pop("expected"),
            request.pop("projection"),
            purpose=purpose,
            **request,
        )

    assert refused.value.reason_code == "invalid_contract"
    _assert_nothing_reached(service, trace, [])


@pytest.mark.parametrize("purpose", ["discovery", "dev_smoke"])
@pytest.mark.parametrize(
    "path",
    [
        _key_path(UNCLASSIFIED),
        _key_path(GOVERNED, f"../../../../{_key_path(UNCLASSIFIED)}"),
        _key_path(GOVERNED, "./unit.parquet"),
        _key_path(GOVERNED, "/unit.parquet"),
        _key_path(GOVERNED, "sub\\unit.parquet"),
        f"{GOVERNED}/{key_builder.bars('UNIT', '1m')}x/unit.parquet",
    ],
    ids=["other-key", "traversal", "dot", "empty-segment", "backslash", "key-prefix"],
)
def test_file_outside_the_declared_key_refuses_before_guard(
    service: DataService, trace: _Trace, purpose: str, path: str
) -> None:
    expected = _expected(_ns(SESSION[0]), _ns(SESSION[0]), path)

    with pytest.raises(PinnedReadRefused) as refused:
        trace.read(service, GOVERNED, expected, _session_projection(), purpose=purpose)

    assert refused.value.reason_code == "invalid_contract"
    _assert_nothing_reached(service, trace, [])


@pytest.mark.parametrize(
    ("provider", "purpose", "arm_id", "error", "events"),
    [
        (UNCLASSIFIED, "discovery", ARM, LockboxViolationError, ["classify_read"]),
        (GOVERNED, "discovery", "", ValueError, ["classify_read"]),
        (GOVERNED, "unit", ARM, ValueError, GUARDED),
        ("fred", "dev_smoke", ARM, LockboxViolationError, ["classify_read"]),
        ("fred", "discovery", ARM, LockboxViolationError, ["classify_read"]),
    ],
    ids=[
        "unclassified-research",
        "empty-arm",
        "unknown-purpose",
        "ungoverned-dev-smoke",
        "ungoverned-research",
    ],
)
def test_guard_refusals_leave_no_ledger_entry_and_no_source_call(
    service: DataService,
    trace: _Trace,
    provider: str,
    purpose: str,
    arm_id: str,
    error: type[Exception],
    events: list[str],
) -> None:
    with pytest.raises(error):
        trace.read(
            service,
            provider,
            _at(SESSION[0], provider),
            _session_projection(),
            purpose=purpose,
            arm_id=arm_id,
        )

    _assert_nothing_reached(service, trace, events)


def test_dev_smoke_of_unclassified_provider_is_refused_before_ledger_or_source(
    service: DataService, trace: _Trace
) -> None:
    expected = _at(SESSION[0], UNCLASSIFIED)

    with pytest.raises(LockboxViolationError):
        trace.read(service, UNCLASSIFIED, expected, _session_projection(), purpose="dev_smoke")

    _assert_nothing_reached(service, trace, ["classify_read"])


def test_store_refusal_propagates_after_the_logged_guard(service: DataService) -> None:
    with pytest.raises(PinnedReadRefused):
        _adapter(service)(
            GOVERNED,
            "UNIT",
            "1m",
            expected=_at(SESSION[0]),
            projection=_session_projection(),
            limits=LIMITS,
            clock_ns=lambda: 0,
            terminal_window=TERMINAL,
            purpose="discovery",
            arm_id=ARM,
        )

    (entry,) = _ledger(service.lockbox_guard.usage_log_path)
    assert (entry["dataset"], entry["start"], entry["end"]) == (
        "tradestation_cohort_1m",
        "2024-03-08",
        "2024-03-08",
    )
    assert list(service.data_root.iterdir()) == []


def test_contract_inputs_are_required_keywords_without_defaults(service: DataService) -> None:
    parameters = inspect.signature(_adapter(service)).parameters

    for name in (
        "expected",
        "projection",
        "limits",
        "clock_ns",
        "terminal_window",
        "purpose",
        "arm_id",
    ):
        assert parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
        assert parameters[name].default is inspect.Parameter.empty


def test_generic_date_load_keeps_inclusive_date_semantics(service: DataService) -> None:
    with pytest.raises(LockboxViolationError):
        service.load(
            GOVERNED,
            "UNIT",
            "1m",
            date(2025, 12, 31),
            date(2026, 1, 1),
            purpose="validation",
            arm_id=ARM,
        )
    with pytest.raises(FileNotFoundError):
        service.load(
            GOVERNED,
            "UNIT",
            "1m",
            date(2025, 12, 31),
            date(2025, 12, 31),
            purpose="validation",
            arm_id=ARM,
        )

    (entry,) = _ledger(service.lockbox_guard.usage_log_path)
    assert (entry["start"], entry["end"]) == ("2025-12-31", "2025-12-31")


# Path-bound variant: one explicitly bound source path under an explicit root.

PATH_ADAPTER = "read_pinned_path"
UNIT_PATH = "unit/one.parquet"  # neutral relative path; names no fixture
# TEST-ONLY limits generous enough that the store reaches its anchored open.
WIDE_LIMITS = PinnedReadLimits(*[10**6] * len(fields(PinnedReadLimits)))


def _path_adapter(service: DataService) -> Callable[..., Any]:
    adapter = getattr(service, PATH_ADAPTER, None)
    assert callable(adapter), "DataService exposes no guarded path-bound admission adapter"
    return adapter


def _source_root(tmp_path: Path) -> Path:
    root = tmp_path / "bound-root"
    root.mkdir()
    return root


def _read_path(
    trace: _Trace,
    service: DataService,
    source_root: Any,
    source_path: Any,
    *,
    purpose: str | None,
    provider: str = GOVERNED,
    expected: Any = None,
    projection: Any = None,
    terminal_window: Any = TERMINAL,
) -> Any:
    return _path_adapter(service)(
        provider,
        "UNIT",
        source_root=source_root,
        source_path=source_path,
        expected=(
            _expected(_ns(SESSION[0]), _ns(SESSION[0]), source_path)
            if expected is None
            else expected
        ),
        projection=_session_projection() if projection is None else projection,
        limits=LIMITS,
        clock_ns=trace.clock,
        terminal_window=terminal_window,
        purpose=purpose,
        arm_id=ARM,
    )


def _assert_path_untouched(
    service: DataService, trace: _Trace, root: Path, events: list[str]
) -> None:
    _assert_nothing_reached(service, trace, events)
    assert list(root.iterdir()) == []


def test_path_bound_read_runs_the_guard_sequence_before_its_only_source_call(
    service: DataService, trace: _Trace, tmp_path: Path
) -> None:
    root = _source_root(tmp_path)
    expected = _expected(_ns(SESSION[0]), _ns(SESSION[1]) - 1, UNIT_PATH)
    projection = _session_projection()

    result = _read_path(
        trace,
        service,
        root,
        UNIT_PATH,
        purpose="discovery",
        expected=expected,
        projection=projection,
    )

    assert result is SENTINEL
    assert trace.events == [*GUARDED, "_append_log_entry", "source"]
    (call,) = trace.sources
    assert call["root"] == root
    assert call["expected"] is expected
    assert call["projection"] is projection
    assert call["limits"] is LIMITS
    assert call["clock_ns"] is trace.clock
    (entry,) = call["ledger"]
    assert (entry["dataset"], entry["start"], entry["end"], entry["purpose"]) == (
        "tradestation_cohort_1m",
        "2024-03-08",
        "2024-03-08",
        "discovery",
    )
    assert list(root.iterdir()) == []
    assert list(service.data_root.iterdir()) == []


@pytest.mark.parametrize("purpose", ["discovery", "dev_smoke"])
@pytest.mark.parametrize("provider", [UNCLASSIFIED, "fred"], ids=["unclassified", "ungoverned"])
def test_path_bound_read_refuses_providers_without_a_ledger_dataset(
    service: DataService, trace: _Trace, tmp_path: Path, purpose: str, provider: str
) -> None:
    root = _source_root(tmp_path)

    with pytest.raises(LockboxViolationError):
        _read_path(trace, service, root, UNIT_PATH, purpose=purpose, provider=provider)

    _assert_path_untouched(service, trace, root, ["classify_read"])


@pytest.mark.parametrize("purpose", ["discovery", "dev_smoke"])
@pytest.mark.parametrize(
    "source_path",
    [
        "/abs/one.parquet",
        "../one.parquet",
        "unit/../one.parquet",
        "unit//one.parquet",
        "unit/./one.parquet",
        "unit\\one.parquet",
        Path(UNIT_PATH),
    ],
    ids=["absolute", "parent", "inner-parent", "empty-segment", "dot", "backslash", "not-str"],
)
def test_path_bound_source_path_must_be_canonical_and_relative(
    service: DataService, trace: _Trace, tmp_path: Path, purpose: str, source_path: Any
) -> None:
    root = _source_root(tmp_path)
    expected = _expected(_ns(SESSION[0]), _ns(SESSION[0]), str(source_path))

    with pytest.raises(PinnedReadRefused) as refused:
        _read_path(trace, service, root, source_path, purpose=purpose, expected=expected)

    assert refused.value.reason_code == "invalid_contract"
    _assert_path_untouched(service, trace, root, [])


@pytest.mark.parametrize("purpose", ["discovery", "dev_smoke"])
def test_path_bound_identity_must_equal_the_bound_path(
    service: DataService, trace: _Trace, tmp_path: Path, purpose: str
) -> None:
    root = _source_root(tmp_path)
    expected = _expected(_ns(SESSION[0]), _ns(SESSION[0]), "unit/other.parquet")

    with pytest.raises(PinnedReadRefused) as refused:
        _read_path(trace, service, root, UNIT_PATH, purpose=purpose, expected=expected)

    assert refused.value.reason_code == "invalid_contract"
    _assert_path_untouched(service, trace, root, [])


@pytest.mark.parametrize("purpose", ["discovery", "dev_smoke"])
@pytest.mark.parametrize(
    "make_root",
    [
        lambda _tmp: Path("relative-root"),
        lambda tmp: tmp / "bound-root" / ".." / "bound-root",
        lambda tmp: str(tmp / "bound-root"),
    ],
    ids=["relative", "parent-part", "not-path"],
)
def test_path_bound_source_root_must_be_an_absolute_path_without_parent_parts(
    service: DataService,
    trace: _Trace,
    tmp_path: Path,
    purpose: str,
    make_root: Callable[[Path], Any],
) -> None:
    root = _source_root(tmp_path)

    with pytest.raises(PinnedReadRefused) as refused:
        _read_path(trace, service, make_root(tmp_path), UNIT_PATH, purpose=purpose)

    assert refused.value.reason_code == "invalid_contract"
    _assert_path_untouched(service, trace, root, [])


@pytest.mark.parametrize(
    ("purpose", "start", "end", "terminal_window", "error", "events"),
    [
        (
            "dev_smoke",
            _MIDNIGHT_2026,
            _MIDNIGHT_2026 + HOUR,
            TERMINAL,
            LockboxViolationError,
            ["classify_read"],
        ),
        ("discovery", TERMINAL[0], TERMINAL[0] + HOUR, TERMINAL, LockboxViolationError, []),
        ("dev_smoke", SESSION[0], SESSION[1], None, PinnedReadRefused, []),
        (
            "discovery",
            _MIDNIGHT_2025 - HOUR,
            _MIDNIGHT_2025 + US,
            TERMINAL,
            LockboxViolationError,
            GUARDED,
        ),
    ],
    ids=["dev-smoke-lockbox", "terminal-overlap", "terminal-unbound", "outside-discovery"],
)
def test_path_bound_read_shares_the_terminal_lockbox_and_guard_refusals(
    service: DataService,
    trace: _Trace,
    tmp_path: Path,
    purpose: str,
    start: datetime,
    end: datetime,
    terminal_window: Any,
    error: type[Exception],
    events: list[str],
) -> None:
    root = _source_root(tmp_path)

    with pytest.raises(error):
        _read_path(
            trace,
            service,
            root,
            UNIT_PATH,
            purpose=purpose,
            expected=_expected(_ns(start), _ns(start), UNIT_PATH),
            projection=ParquetProjection(("timestamp",), start, end),
            terminal_window=terminal_window,
        )

    _assert_path_untouched(service, trace, root, events)


@pytest.mark.parametrize(
    "substitute", [{"purpose": None}, {"expected": object()}], ids=["undeclared", "record"]
)
def test_path_bound_declaration_and_records_refuse_before_guard(
    service: DataService, trace: _Trace, tmp_path: Path, substitute: dict[str, Any]
) -> None:
    root = _source_root(tmp_path)
    request: dict[str, Any] = {"purpose": "dev_smoke", **substitute}
    error = UndeclaredReadError if request["purpose"] is None else PinnedReadRefused

    with pytest.raises(error):
        _read_path(trace, service, root, UNIT_PATH, **request)

    _assert_path_untouched(service, trace, root, [])


@pytest.mark.parametrize("link", ["unit", UNIT_PATH], ids=["directory-component", "leaf"])
def test_path_bound_symlink_component_refuses_at_the_store_after_the_logged_guard(
    service: DataService, tmp_path: Path, link: str
) -> None:
    root = _source_root(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    if link == "unit":
        (root / "unit").symlink_to(elsewhere, target_is_directory=True)
    else:
        (root / "unit").mkdir()
        (root / UNIT_PATH).symlink_to(elsewhere / "absent.parquet")

    with pytest.raises(OSError) as refused:
        _path_adapter(service)(
            GOVERNED,
            "UNIT",
            source_root=root,
            source_path=UNIT_PATH,
            expected=_expected(_ns(SESSION[0]), _ns(SESSION[0]), UNIT_PATH),
            projection=_session_projection(),
            limits=WIDE_LIMITS,
            clock_ns=lambda: 0,
            terminal_window=TERMINAL,
            purpose="dev_smoke",
            arm_id=ARM,
        )

    assert refused.value.errno in (errno.ELOOP, errno.ENOTDIR)  # no-follow open refused
    (entry,) = _ledger(service.lockbox_guard.usage_log_path)
    assert (entry["dataset"], entry["purpose"]) == ("tradestation_cohort_1m", "dev_smoke")
    assert list(elsewhere.iterdir()) == []
    assert list(service.data_root.iterdir()) == []


def test_path_bound_contract_inputs_are_required_keywords_without_defaults(
    service: DataService,
) -> None:
    parameters = inspect.signature(_path_adapter(service)).parameters

    for name in (
        "source_root",
        "source_path",
        "expected",
        "projection",
        "limits",
        "clock_ns",
        "terminal_window",
        "purpose",
        "arm_id",
    ):
        assert parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
        assert parameters[name].default is inspect.Parameter.empty
