"""Canonical data operations for market-state tokenization.

Implemented here: receipt and schema refusal before any observation is decoded, bar-end to
bar-start conversion, observed-slot identity and all-five-observed five-minute slot admission
from timestamps alone, on the existing liq-data XNYS session clock, plus completed-session
context eligibility with a typed unavailable result. A missing minute stays UNKNOWN: no
provider no-trade rule is inferred from absent rows. OHLCV value aggregation and positive
daily-close/SMA context stay unavailable until their private observed evidence exists.
Generic ``aggregate_bars`` is not used or changed.
"""

from __future__ import annotations

import hashlib
import json
import re
from bisect import bisect_right
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, fields, replace
from datetime import UTC, date, datetime, timedelta
from enum import StrEnum
from importlib.metadata import version

import polars as pl
from exchange_calendars import ExchangeCalendar

from liq.data.calendar import _calendar

_MINUTE = timedelta(minutes=1)
_BUCKET = timedelta(minutes=5)  # D11/TC-1 fix the v1 resolution; not a research setting
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_SHA256 = re.compile(r"[0-9a-f]{64}")
_VALUE_COLUMNS = ("open", "high", "low", "close", "volume")
_TEXT_FIELDS = (
    "manifest_id",
    "guard_dataset",
    "ledger_version",
    "purpose",
    "arm_id",
    "symbol",
    "adjustment_basis",
)
_DIGEST_FIELDS = ("manifest_sha256", "permission_sha256")

_Session = tuple[date, datetime, datetime]  # session label, UTC open, UTC close


class CanonicalDataUnavailable(RuntimeError):
    """The requested canonical data operation has no admitted implementation."""


class Refusal(StrEnum):
    """Why a whole canonicalization request is refused before or during timestamp decode."""

    RECEIPT_ABSENT = "receipt_absent"
    RECEIPT_INCOMPLETE = "receipt_incomplete"
    RECEIPT_MISMATCH = "receipt_mismatch"
    PERIOD_INVALID = "period_invalid"
    STAMP_UNVERIFIED = "stamp_unverified"
    SCHEMA_MISMATCH = "schema_mismatch"
    NULL_TIMESTAMP = "null_timestamp"
    ROW_OUTSIDE_RECEIPT = "row_outside_receipt"
    SETTINGS_MISSING = "settings_missing"
    SETTINGS_INVALID = "settings_invalid"
    SETTINGS_MISMATCH = "settings_mismatch"
    CUTOFF_INVALID = "cutoff_invalid"


class CanonicalDataRefused(ValueError):
    """A request was refused; ``reason`` names the typed cause."""

    def __init__(self, reason: Refusal, detail: str = "") -> None:
        self.reason = reason
        super().__init__(f"{reason}: {detail}" if detail else str(reason))


class StampLabel(StrEnum):
    """Verified meaning of the provider's one-minute timestamp."""

    BAR_START = "bar_start"
    BAR_END = "bar_end"
    UNVERIFIED = "unverified"


class SlotStatus(StrEnum):
    """Classification of one expected one-minute slot. Absence is UNKNOWN, never no-trade."""

    OBSERVED = "observed"
    UNKNOWN = "unknown"
    OUT_OF_SESSION = "out_of_session"


class ExclusionReason(StrEnum):
    UNKNOWN_SLOT = "unknown_slot"
    OUT_OF_SESSION = "out_of_session"
    DUPLICATE_STAMP = "duplicate_stamp"
    MISALIGNED_STAMP = "misaligned_stamp"


class ContextReason(StrEnum):
    SESSION_NOT_COMPLETED = "session_not_completed"
    SESSION_INCOMPLETE = "session_incomplete"
    INSUFFICIENT_HISTORY = "insufficient_history"


@dataclass(frozen=True, slots=True)
class SourceReceipt:
    """FR-27 admission identity for one symbol's one-minute source rows.

    ``period_start``/``period_end`` are UTC, half-open and on the five-minute grid; every
    source minute ``[start, start + 1m)`` must lie inside them.
    """

    manifest_id: str
    manifest_sha256: str
    guard_dataset: str
    ledger_version: str
    purpose: str
    arm_id: str
    permission_sha256: str
    symbol: str
    adjustment_basis: str
    stamp_label: StampLabel
    period_start: datetime
    period_end: datetime


@dataclass(frozen=True, slots=True)
class FiveMinuteBucket:
    """One canonical five-minute interval; admitted iff ``reasons`` is empty.

    ``slots`` classifies its five minutes in order; ``source_rows`` are the source row
    indices mapped into it, ordered by canonical start.
    """

    symbol: str
    session: date | None
    start: datetime
    end: datetime
    slots: tuple[SlotStatus, ...]
    source_rows: tuple[int, ...]
    reasons: tuple[ExclusionReason, ...]

    @property
    def admitted(self) -> bool:
        return not self.reasons


@dataclass(frozen=True, slots=True)
class SlotAdmission:
    receipt: SourceReceipt
    receipt_sha256: str
    clock_id: str
    buckets: tuple[FiveMinuteBucket, ...]

    @property
    def admitted(self) -> tuple[FiveMinuteBucket, ...]:
        return tuple(bucket for bucket in self.buckets if bucket.admitted)

    @property
    def excluded(self) -> tuple[FiveMinuteBucket, ...]:
        return tuple(bucket for bucket in self.buckets if not bucket.admitted)


@dataclass(frozen=True, slots=True)
class ContextSettings:
    """Daily-context research settings: required inputs with no defaults."""

    lookback_sessions: int
    availability_lag: timedelta


@dataclass(frozen=True, slots=True)
class SessionEligibility:
    """One exchange session's context eligibility at a cutoff; eligible iff no reasons.

    ``previous_session`` is the session immediately before ``session`` on the same session
    clock, whether or not the report holds it. ``close`` is the session clock's exchange
    close, early closes included, never a UTC-day boundary. ``buckets_available`` counts
    admitted buckets whose end plus the availability lag is at or before the cutoff, so later
    observations cannot change it.
    """

    session: date
    previous_session: date
    open: datetime
    close: datetime
    buckets_expected: int
    buckets_available: int
    reasons: tuple[ContextReason, ...]

    @property
    def eligible(self) -> bool:
        return not self.reasons


@dataclass(frozen=True, slots=True)
class UnavailableContext:
    """Typed unavailable daily context; it carries no close or SMA value."""

    receipt_sha256: str
    settings_sha256: str
    clock_id: str
    cutoff: datetime
    sessions: tuple[SessionEligibility, ...]
    eligible_sessions: int
    reason: ContextReason


def receipt_sha256(receipt: SourceReceipt) -> str:
    """Return the content identity of a receipt; any field change is a new identity."""
    return _sha256(receipt)


def admit_five_minute_slots(
    source: pl.DataFrame, receipt: SourceReceipt | None, *, expected_receipt_sha256: str
) -> SlotAdmission:
    """Admit five-minute buckets whose five one-minute slots are each observed exactly once.

    The receipt is checked before ``source`` is touched and the schema before any column is
    decoded; only the timestamp column is ever decoded. Every expected in-session bucket of
    the receipt period, and every bucket holding a source row, is reported.
    """
    bound = _checked_receipt(receipt, expected_receipt_sha256)
    _check_schema(source.schema)
    column = source.get_column("timestamp")
    if column.null_count():
        raise CanonicalDataRefused(Refusal.NULL_TIMESTAMP)
    aligned = (column == column.dt.truncate("1m")).to_list()
    shift = _MINUTE if bound.stamp_label is StampLabel.BAR_END else timedelta(0)
    starts = [stamp.astimezone(UTC) - shift for stamp in column.to_list()]
    if any(s < bound.period_start or s + _MINUTE > bound.period_end for s in starts):
        raise CanonicalDataRefused(Refusal.ROW_OUTSIDE_RECEIPT)

    rows: dict[datetime, list[int]] = {}
    for index in sorted(range(len(starts)), key=lambda i: (starts[i], i)):
        rows.setdefault(_floor(starts[index], _BUCKET), []).append(index)
    sessions = _sessions(_calendar(), bound.period_start, bound.period_end)
    expected = {
        start
        for _, open_, close in sessions
        for start in _bucket_starts(max(open_, bound.period_start), min(close, bound.period_end))
    }
    session_of = _session_lookup(sessions)
    buckets = tuple(
        _bucket(bound.symbol, start, rows.get(start, []), starts, aligned, session_of)
        for start in sorted(expected | rows.keys())
    )
    return SlotAdmission(bound, expected_receipt_sha256, _clock_id(), buckets)


def settings_sha256(settings: ContextSettings) -> str:
    """Return the content identity of context settings."""
    return _sha256(settings)


def daily_context_eligibility(
    admission: SlotAdmission,
    *,
    cutoff: datetime,
    settings: ContextSettings | None,
    expected_settings_sha256: str,
) -> UnavailableContext:
    """Report completed-session eligibility at ``cutoff`` as a typed unavailable context.

    Settings and cutoff refuse before the admission is read. A session is eligible only when
    its exchange close plus the availability lag is at or before the cutoff and every one of
    its five-minute buckets was admitted. When the eligible count reaches the lookback, a
    positive daily-close/SMA context would be required, which stays unavailable.

    Sessions and their predecessors come from one session-clock object. A period whose first
    session has no clock predecessor refuses before any session is reported.
    """
    bound = _checked_settings(settings, expected_settings_sha256)
    if not _is_utc(cutoff):
        raise CanonicalDataRefused(Refusal.CUTOFF_INVALID)
    at = cutoff.astimezone(UTC)
    lag = bound.availability_lag
    admitted = {bucket.start for bucket in admission.admitted}
    receipt = admission.receipt
    calendar = _calendar()
    sessions: list[SessionEligibility] = []
    for day, open_, close in _sessions(calendar, receipt.period_start, receipt.period_end):
        expected = _bucket_starts(open_, close)
        available = sum(start in admitted and start + _BUCKET + lag <= at for start in expected)
        reasons: tuple[ContextReason, ...] = ()
        if close + lag > at:
            reasons = (ContextReason.SESSION_NOT_COMPLETED,)
        elif available < len(expected):
            reasons = (ContextReason.SESSION_INCOMPLETE,)
        sessions.append(
            SessionEligibility(
                session=day,
                previous_session=_previous_session(calendar, day),
                open=open_,
                close=close,
                buckets_expected=len(expected),
                buckets_available=available,
                reasons=reasons,
            )
        )
    eligible = sum(session.eligible for session in sessions)
    if eligible >= bound.lookback_sessions:
        raise CanonicalDataUnavailable(
            "positive daily context unavailable without admitted evidence"
        )
    return UnavailableContext(
        receipt_sha256=admission.receipt_sha256,
        settings_sha256=expected_settings_sha256,
        clock_id=admission.clock_id,
        cutoff=at,
        sessions=tuple(sessions),
        eligible_sessions=eligible,
        reason=ContextReason.INSUFFICIENT_HISTORY,
    )


def canonical_five_minute_bars(source: pl.DataFrame) -> pl.DataFrame:
    """Require a future verified source-aware five-minute aggregation adapter."""
    del source
    raise CanonicalDataUnavailable("canonical five-minute aggregation unavailable")


def daily_context(bars: pl.DataFrame, *, cutoff: datetime) -> pl.DataFrame:
    """Require a future verified causal daily-context adapter."""
    del bars, cutoff
    raise CanonicalDataUnavailable("daily context unavailable")


def _checked_receipt(receipt: SourceReceipt | None, expected_sha256: str) -> SourceReceipt:
    if receipt is None:
        raise CanonicalDataRefused(Refusal.RECEIPT_ABSENT)
    texts = [getattr(receipt, name) for name in _TEXT_FIELDS]
    digests = [getattr(receipt, name) for name in _DIGEST_FIELDS]
    if (
        not all(isinstance(text, str) and text.strip() for text in texts)
        or not all(isinstance(digest, str) and _SHA256.fullmatch(digest) for digest in digests)
        or not isinstance(receipt.stamp_label, StampLabel)
    ):
        raise CanonicalDataRefused(Refusal.RECEIPT_INCOMPLETE)
    start, end = receipt.period_start, receipt.period_end
    if not (_is_utc(start) and _is_utc(end) and start < end and _on_grid(start) and _on_grid(end)):
        raise CanonicalDataRefused(Refusal.PERIOD_INVALID)
    if receipt.stamp_label is StampLabel.UNVERIFIED:
        raise CanonicalDataRefused(Refusal.STAMP_UNVERIFIED)
    if receipt_sha256(receipt) != expected_sha256:
        raise CanonicalDataRefused(Refusal.RECEIPT_MISMATCH)
    return replace(receipt, period_start=start.astimezone(UTC), period_end=end.astimezone(UTC))


def _checked_settings(settings: ContextSettings | None, expected_sha256: str) -> ContextSettings:
    if settings is None:
        raise CanonicalDataRefused(Refusal.SETTINGS_MISSING)
    lookback, lag = settings.lookback_sessions, settings.availability_lag
    if (
        type(lookback) is not int
        or lookback < 1
        or not isinstance(lag, timedelta)
        or lag < timedelta(0)
    ):
        raise CanonicalDataRefused(Refusal.SETTINGS_INVALID, "UNBOUND or out-of-range setting")
    if settings_sha256(settings) != expected_sha256:
        raise CanonicalDataRefused(Refusal.SETTINGS_MISMATCH)
    return settings


def _check_schema(schema: pl.Schema) -> None:
    stamp = schema.get("timestamp")
    if not (isinstance(stamp, pl.Datetime) and stamp.time_zone == "UTC"):
        raise CanonicalDataRefused(Refusal.SCHEMA_MISMATCH, "timestamp must be Datetime(UTC)")
    bad = [name for name in _VALUE_COLUMNS if name not in schema or not schema[name].is_numeric()]
    if bad:
        raise CanonicalDataRefused(
            Refusal.SCHEMA_MISMATCH, "missing or non-numeric: " + ",".join(bad)
        )


def _bucket(
    symbol: str,
    start: datetime,
    rows: list[int],
    starts: list[datetime],
    aligned: list[bool],
    session_of: Callable[[datetime], date | None],
) -> FiveMinuteBucket:
    counts = Counter(starts[index] for index in rows if aligned[index])
    slot_starts = [start + offset * _MINUTE for offset in range(5)]
    days = [session_of(slot) for slot in slot_starts]
    slots = tuple(
        SlotStatus.OUT_OF_SESSION
        if day is None
        else SlotStatus.OBSERVED
        if counts[slot]
        else SlotStatus.UNKNOWN
        for slot, day in zip(slot_starts, days, strict=True)
    )
    present = {
        ExclusionReason.UNKNOWN_SLOT: SlotStatus.UNKNOWN in slots,
        ExclusionReason.OUT_OF_SESSION: SlotStatus.OUT_OF_SESSION in slots,
        ExclusionReason.DUPLICATE_STAMP: any(count > 1 for count in counts.values()),
        ExclusionReason.MISALIGNED_STAMP: len(rows) > counts.total(),
    }
    return FiveMinuteBucket(
        symbol=symbol,
        session=next((day for day in days if day is not None), None),
        start=start,
        end=start + _BUCKET,
        slots=slots,
        source_rows=tuple(rows),
        reasons=tuple(reason for reason in ExclusionReason if present[reason]),
    )


def _sessions(calendar: ExchangeCalendar, start: datetime, end: datetime) -> list[_Session]:
    """XNYS regular sessions intersecting UTC ``[start, end)``, from the liq-data clock.

    A period starting before the clock's first session, or ending after its last session,
    refuses before the clock is queried.
    """
    first, last = calendar.first_session.date(), calendar.last_session.date()
    if start.date() < first:
        raise CanonicalDataRefused(
            Refusal.PERIOD_INVALID, f"period starts before the clock's first session {first}"
        )
    if end.date() > last:
        raise CanonicalDataRefused(
            Refusal.PERIOD_INVALID, f"period ends after the clock's last session {last}"
        )
    found: list[_Session] = []
    for label in calendar.sessions_in_range(start.date().isoformat(), end.date().isoformat()):
        open_ = calendar.session_open(label).to_pydatetime().astimezone(UTC)
        close = calendar.session_close(label).to_pydatetime().astimezone(UTC)
        if open_ < end and close > start:
            found.append((label.date(), open_, close))
    return found


def _previous_session(calendar: ExchangeCalendar, day: date) -> date:
    if day == calendar.first_session.date():
        raise CanonicalDataRefused(
            Refusal.PERIOD_INVALID, f"session {day} has no clock predecessor"
        )
    return calendar.previous_session(day.isoformat()).date()


def _session_lookup(sessions: list[_Session]) -> Callable[[datetime], date | None]:
    opens = [open_ for _, open_, _ in sessions]

    def session_of(minute: datetime) -> date | None:
        index = bisect_right(opens, minute) - 1
        return sessions[index][0] if index >= 0 and minute < sessions[index][2] else None

    return session_of


def _bucket_starts(lo: datetime, hi: datetime) -> list[datetime]:
    starts: list[datetime] = []
    cursor = _floor(lo, _BUCKET)
    while cursor < hi:
        starts.append(cursor)
        cursor += _BUCKET
    return starts


def _clock_id() -> str:
    return f"exchange_calendars=={version('exchange-calendars')}:{_calendar().name}"


def _floor(value: datetime, step: timedelta) -> datetime:
    return value - (value - _EPOCH) % step


def _on_grid(value: datetime) -> bool:
    return _floor(value, _BUCKET) == value


def _is_utc(value: object) -> bool:
    return isinstance(value, datetime) and value.utcoffset() == timedelta(0)


def _canonical(value: object) -> object:
    if isinstance(value, datetime):
        return value.astimezone(UTC).isoformat()
    if isinstance(value, timedelta):
        return value // timedelta(microseconds=1)
    return value


def _sha256(record: SourceReceipt | ContextSettings) -> str:
    payload = {field.name: _canonical(getattr(record, field.name)) for field in fields(record)}
    payload["$type"] = type(record).__name__
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()
