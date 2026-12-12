"""EV-MST-FR-29-UNIT: completed-session context eligibility and typed unavailable context.

Source-free subclaims of MST.FR29.C1/C3 only. Positive daily-close and SMA context stay
blocked. UNIT timestamps on the existing liq-data XNYS session clock; lookbacks and lags
below are TEST-ONLY settings, not research values.
"""

from __future__ import annotations

from dataclasses import fields
from datetime import UTC, date, datetime, timedelta, timezone
from typing import cast

import pytest
from exchange_calendars import ExchangeCalendar

from liq.data import market_state_tokenizer
from liq.data.calendar import _calendar
from liq.data.market_state_tokenizer import (
    CanonicalDataRefused,
    CanonicalDataUnavailable,
    ContextReason,
    ContextSettings,
    Refusal,
    SessionEligibility,
    SlotAdmission,
    UnavailableContext,
    admit_five_minute_slots,
    daily_context,
    daily_context_eligibility,
    receipt_sha256,
    settings_sha256,
)

from . import TimestampProjection, Untouchable, minutes, receipt, source, utc

LAG_ZERO = timedelta(0)  # TEST-ONLY
MARCH_8_OPEN = utc(2024, 3, 8, 14, 30)  # XNYS EST regular session 14:30Z-21:00Z
MARCH_8_CLOSE = utc(2024, 3, 8, 21, 0)


def _admission(stamps: list[datetime], **changes: object) -> SlotAdmission:
    bound = receipt(**changes)
    return admit_five_minute_slots(
        source(TimestampProjection(stamps)), bound, expected_receipt_sha256=receipt_sha256(bound)
    )


def _march_8_session() -> list[datetime]:
    """UNIT: every bar-end minute stamp of the 2024-03-08 regular session."""
    return minutes(MARCH_8_OPEN + timedelta(minutes=1), 390)


def _context(
    admission: SlotAdmission, cutoff: datetime, lookback: int = 50, lag: timedelta = LAG_ZERO
) -> UnavailableContext:
    settings = ContextSettings(lookback_sessions=lookback, availability_lag=lag)
    return daily_context_eligibility(
        admission,
        cutoff=cutoff,
        settings=settings,
        expected_settings_sha256=settings_sha256(settings),
    )


def _untouchable_admission() -> SlotAdmission:
    return cast(SlotAdmission, Untouchable())


def _refusal(settings: object, expected: str, cutoff: object = MARCH_8_CLOSE) -> Refusal:
    with pytest.raises(CanonicalDataRefused) as refused:
        daily_context_eligibility(
            _untouchable_admission(),
            cutoff=cutoff,  # type: ignore[arg-type]
            settings=settings,  # type: ignore[arg-type]
            expected_settings_sha256=expected,
        )
    return refused.value.reason


def test_missing_settings_refuse_before_reading_the_admission() -> None:
    assert _refusal(None, "0" * 64) is Refusal.SETTINGS_MISSING


@pytest.mark.parametrize(
    "settings",
    [
        ContextSettings(lookback_sessions=0, availability_lag=LAG_ZERO),
        ContextSettings(lookback_sessions=-1, availability_lag=LAG_ZERO),
        ContextSettings(lookback_sessions=True, availability_lag=LAG_ZERO),
        ContextSettings(lookback_sessions="UNBOUND", availability_lag=LAG_ZERO),  # type: ignore[arg-type]
        ContextSettings(lookback_sessions=2, availability_lag=timedelta(seconds=-1)),
        ContextSettings(lookback_sessions=2, availability_lag="UNBOUND"),  # type: ignore[arg-type]
    ],
)
def test_unbound_or_invalid_settings_refuse_before_reading_the_admission(
    settings: ContextSettings,
) -> None:
    assert _refusal(settings, "0" * 64) is Refusal.SETTINGS_INVALID


def test_hash_mismatched_settings_refuse_before_reading_the_admission() -> None:
    bound = ContextSettings(lookback_sessions=2, availability_lag=LAG_ZERO)
    other = ContextSettings(lookback_sessions=3, availability_lag=LAG_ZERO)
    assert _refusal(bound, settings_sha256(other)) is Refusal.SETTINGS_MISMATCH


def test_settings_identity_covers_every_setting() -> None:
    base = ContextSettings(lookback_sessions=2, availability_lag=LAG_ZERO)
    assert settings_sha256(base) == settings_sha256(
        ContextSettings(lookback_sessions=2, availability_lag=LAG_ZERO)
    )
    assert settings_sha256(base) != settings_sha256(
        ContextSettings(lookback_sessions=3, availability_lag=LAG_ZERO)
    )
    assert settings_sha256(base) != settings_sha256(
        ContextSettings(lookback_sessions=2, availability_lag=timedelta(microseconds=1))
    )


@pytest.mark.parametrize(
    "cutoff",
    [
        datetime(2024, 3, 8, 21, 0),
        datetime(2024, 3, 8, 16, 0, tzinfo=timezone(timedelta(hours=-5))),
    ],
)
def test_non_utc_cutoff_refuses_before_reading_the_admission(cutoff: datetime) -> None:
    bound = ContextSettings(lookback_sessions=2, availability_lag=LAG_ZERO)
    assert _refusal(bound, settings_sha256(bound), cutoff) is Refusal.CUTOFF_INVALID


def test_no_observations_yield_typed_unavailable_context_without_a_close() -> None:
    context = _context(_admission([]), cutoff=utc(2024, 3, 12, 0))
    assert context.reason is ContextReason.INSUFFICIENT_HISTORY
    assert context.eligible_sessions == 0
    assert [(item.session, item.reasons) for item in context.sessions] == [
        (date(2024, 3, 8), (ContextReason.SESSION_INCOMPLETE,)),
        (date(2024, 3, 11), (ContextReason.SESSION_INCOMPLETE,)),
    ]
    assert {field.name for field in fields(UnavailableContext)} == {
        "receipt_sha256",
        "settings_sha256",
        "clock_id",
        "cutoff",
        "sessions",
        "eligible_sessions",
        "reason",
    }


def test_complete_session_is_eligible_only_once_its_exchange_close_is_available() -> None:
    admission = _admission(_march_8_session())
    before = _context(admission, cutoff=MARCH_8_CLOSE - timedelta(minutes=1), lookback=2)
    at_close = _context(admission, cutoff=MARCH_8_CLOSE, lookback=2)
    assert before.sessions[0].reasons == (ContextReason.SESSION_NOT_COMPLETED,)
    assert at_close.sessions[0].reasons == ()
    assert (at_close.sessions[0].open, at_close.sessions[0].close) == (MARCH_8_OPEN, MARCH_8_CLOSE)
    assert (at_close.sessions[0].buckets_expected, at_close.sessions[0].buckets_available) == (
        78,
        78,
    )
    assert at_close.eligible_sessions == 1


def test_availability_lag_delays_eligibility_past_the_close() -> None:
    admission = _admission(_march_8_session())
    lag = timedelta(minutes=1)  # TEST-ONLY
    at_close = _context(admission, cutoff=MARCH_8_CLOSE, lookback=2, lag=lag)
    after_lag = _context(admission, cutoff=MARCH_8_CLOSE + lag, lookback=2, lag=lag)
    assert at_close.sessions[0].reasons == (ContextReason.SESSION_NOT_COMPLETED,)
    assert at_close.sessions[0].buckets_available == 77
    assert after_lag.sessions[0].reasons == ()


def test_early_close_uses_the_exchange_close_not_a_utc_day_boundary() -> None:
    # UNIT: XNYS 2024-11-29 closes early at 18:00Z.
    stamps = minutes(utc(2024, 11, 29, 14, 31), 210)
    admission = _admission(
        stamps, period_start=utc(2024, 11, 29, 14, 30), period_end=utc(2024, 11, 29, 19, 0)
    )
    early = _context(admission, cutoff=utc(2024, 11, 29, 17, 59), lookback=2)
    at_close = _context(admission, cutoff=utc(2024, 11, 29, 18, 0), lookback=2)
    assert early.sessions[0].reasons == (ContextReason.SESSION_NOT_COMPLETED,)
    (session,) = at_close.sessions
    assert (session.close, session.buckets_expected, session.reasons) == (
        utc(2024, 11, 29, 18, 0),
        42,
        (),
    )


def test_one_unknown_slot_makes_a_completed_session_ineligible() -> None:
    stamps = _march_8_session()
    del stamps[100]
    context = _context(_admission(stamps), cutoff=utc(2024, 3, 12, 0), lookback=2)
    assert context.sessions[0].reasons == (ContextReason.SESSION_INCOMPLETE,)
    assert context.sessions[0].buckets_available == 77
    assert context.eligible_sessions == 0


def test_session_partly_outside_the_receipt_is_ineligible() -> None:
    admission = _admission(_march_8_session()[60:], period_start=utc(2024, 3, 8, 15, 30))
    context = _context(admission, cutoff=utc(2024, 3, 12, 0), lookback=2)
    assert context.sessions[0].reasons == (ContextReason.SESSION_INCOMPLETE,)
    assert context.sessions[0].buckets_expected == 78


def test_report_at_a_cutoff_is_unchanged_by_later_observations() -> None:
    cutoff = utc(2024, 3, 8, 17, 0)
    full = _march_8_session()
    prefix = [stamp for stamp in full if stamp <= cutoff]
    with_later = _context(_admission(full), cutoff=cutoff, lookback=2)
    without_later = _context(_admission(prefix), cutoff=cutoff, lookback=2)
    assert with_later == without_later
    assert with_later.sessions[0].buckets_available == 30


def test_two_session_receipt_cannot_establish_a_long_lookback() -> None:
    context = _context(_admission(_march_8_session()), cutoff=utc(2024, 3, 12, 0), lookback=50)
    assert context.eligible_sessions == 1
    assert context.reason is ContextReason.INSUFFICIENT_HISTORY


def test_report_retains_receipt_settings_clock_and_cutoff_identities() -> None:
    admission = _admission([])
    settings = ContextSettings(lookback_sessions=2, availability_lag=LAG_ZERO)
    context = _context(admission, cutoff=MARCH_8_CLOSE, lookback=2)
    assert context.receipt_sha256 == admission.receipt_sha256
    assert context.settings_sha256 == settings_sha256(settings)
    assert context.clock_id == admission.clock_id
    assert context.cutoff == MARCH_8_CLOSE


def test_sufficient_eligible_history_stays_blocked_rather_than_claiming_context() -> None:
    admission = _admission(_march_8_session())
    settings = ContextSettings(lookback_sessions=1, availability_lag=LAG_ZERO)
    expected = settings_sha256(settings)
    with pytest.raises(CanonicalDataUnavailable):
        daily_context_eligibility(
            admission, cutoff=MARCH_8_CLOSE, settings=settings, expected_settings_sha256=expected
        )


def test_daily_close_context_stays_unavailable_without_touching_inputs() -> None:
    with pytest.raises(CanonicalDataUnavailable):
        daily_context(source(Untouchable()), cutoff=MARCH_8_CLOSE)


def test_session_eligibility_records_the_previous_session_right_after_the_session() -> None:
    assert [field.name for field in fields(SessionEligibility)] == [
        "session",
        "previous_session",
        "open",
        "close",
        "buckets_expected",
        "buckets_available",
        "reasons",
    ]
    context = _context(_admission([]), cutoff=utc(2024, 3, 12, 0))
    assert all(type(item.previous_session) is date for item in context.sessions)


def test_previous_session_is_the_predecessor_on_the_one_clock_that_yields_the_sessions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # UNIT: XNYS 2024-03-07 (Thu) precedes 2024-03-08 (Fri), which precedes 2024-03-11 (Mon).
    admission = _admission([])
    clock = _calendar()
    served: list[ExchangeCalendar] = []

    def counting_calendar() -> ExchangeCalendar:
        served.append(clock)
        return clock

    monkeypatch.setattr(market_state_tokenizer, "_calendar", counting_calendar)
    context = _context(admission, cutoff=utc(2024, 3, 12, 0))
    assert len(served) == 1
    assert [(item.session, item.previous_session) for item in context.sessions] == [
        (date(2024, 3, 8), date(2024, 3, 7)),
        (date(2024, 3, 11), date(2024, 3, 8)),
    ]


def test_previous_session_skips_a_holiday_without_an_earlier_report_entry() -> None:
    # UNIT: XNYS is closed on 2024-11-28; the report holds 2024-11-29 alone.
    admission = _admission(
        [], period_start=utc(2024, 11, 29, 14, 30), period_end=utc(2024, 11, 29, 19, 0)
    )
    (session,) = _context(admission, cutoff=utc(2024, 11, 30, 0)).sessions
    assert (session.session, session.previous_session) == (date(2024, 11, 29), date(2024, 11, 27))


def test_period_whose_first_session_has_no_clock_predecessor_refuses() -> None:
    # UNIT: the liq-data clock's own first session, whatever bounds the clock has at run time.
    clock = _calendar()
    first = clock.first_session
    open_ = clock.session_open(first).to_pydatetime().astimezone(UTC)
    close = clock.session_close(first).to_pydatetime().astimezone(UTC)
    admission = _admission([], period_start=open_, period_end=close)
    with pytest.raises(CanonicalDataRefused, match="predecessor") as refused:
        _context(admission, cutoff=close)
    assert refused.value.reason is Refusal.PERIOD_INVALID


def test_eligibility_refuses_a_period_starting_before_the_clock_first_session() -> None:
    # UNIT: a typed record built directly, since slot admission refuses this receipt itself.
    clock = _calendar()
    open_ = clock.session_open(clock.first_session).to_pydatetime().astimezone(UTC)
    bound = receipt(period_start=open_ - timedelta(days=1), period_end=open_ + timedelta(minutes=5))
    admission = SlotAdmission(bound, receipt_sha256(bound), "UNIT-CLOCK", ())
    with pytest.raises(CanonicalDataRefused, match="first session") as refused:
        _context(admission, cutoff=open_)
    assert refused.value.reason is Refusal.PERIOD_INVALID


def test_eligibility_refuses_a_period_ending_after_the_clock_last_session() -> None:
    # UNIT: a typed record built directly, since slot admission refuses this receipt itself.
    clock = _calendar()
    open_ = clock.session_open(clock.last_session).to_pydatetime().astimezone(UTC)
    bound = receipt(period_start=open_, period_end=open_ + timedelta(days=1))
    admission = SlotAdmission(bound, receipt_sha256(bound), "UNIT-CLOCK", ())
    with pytest.raises(CanonicalDataRefused, match="last session") as refused:
        _context(admission, cutoff=open_)
    assert refused.value.reason is Refusal.PERIOD_INVALID
