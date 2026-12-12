"""EV-MST-FR-28-UNIT: observed-slot five-minute admission from timestamps alone.

Source-free subclaims of MST.FR28.C1/C2/C4/C5/C6 only. Value aggregation (C3) stays
unavailable. UNIT timestamps on the existing liq-data XNYS session clock; no values.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pytest

from liq.data.calendar import _calendar
from liq.data.market_state_tokenizer import (
    CanonicalDataRefused,
    CanonicalDataUnavailable,
    ExclusionReason,
    FiveMinuteBucket,
    Refusal,
    SlotAdmission,
    SlotStatus,
    StampLabel,
    admit_five_minute_slots,
    canonical_five_minute_bars,
    receipt_sha256,
)

from . import TimestampProjection, Untouchable, minutes, receipt, source, utc

FIVE = timedelta(minutes=5)


def _admit(stamps: list[datetime], **changes: object) -> SlotAdmission:
    bound = receipt(**changes)
    return admit_five_minute_slots(
        source(TimestampProjection(stamps)), bound, expected_receipt_sha256=receipt_sha256(bound)
    )


def _bucket_at(admission: SlotAdmission, start: datetime) -> FiveMinuteBucket:
    (bucket,) = [bucket for bucket in admission.buckets if bucket.start == start]
    return bucket


def test_bar_end_stamps_convert_to_canonical_start_exactly_once() -> None:
    from_end = _admit(minutes(utc(2024, 3, 8, 14, 31), 5))
    from_start = _admit(minutes(utc(2024, 3, 8, 14, 30), 5), stamp_label=StampLabel.BAR_START)
    for admission in (from_end, from_start):
        (bucket,) = admission.admitted
        assert (bucket.start, bucket.end) == (utc(2024, 3, 8, 14, 30), utc(2024, 3, 8, 14, 35))
        assert bucket.session == date(2024, 3, 8)
        assert bucket.symbol == "UNIT"
        assert bucket.slots == (SlotStatus.OBSERVED,) * 5


def test_admitted_bucket_identifies_its_five_source_rows_in_slot_order() -> None:
    stamps = [utc(2024, 3, 8, 14, minute) for minute in (33, 31, 35, 32, 34)]
    (bucket,) = _admit(stamps).admitted
    assert bucket.source_rows == (1, 3, 0, 4, 2)


def test_missing_minute_is_unknown_not_no_trade_and_excludes_the_bucket() -> None:
    stamps = [utc(2024, 3, 8, 14, minute) for minute in (31, 32, 34, 35)]
    admission = _admit(stamps)
    bucket = _bucket_at(admission, utc(2024, 3, 8, 14, 30))
    assert admission.admitted == ()
    assert bucket.slots == (
        SlotStatus.OBSERVED,
        SlotStatus.OBSERVED,
        SlotStatus.UNKNOWN,
        SlotStatus.OBSERVED,
        SlotStatus.OBSERVED,
    )
    assert bucket.reasons == (ExclusionReason.UNKNOWN_SLOT,)
    assert bucket.source_rows == (0, 1, 2, 3)


def test_duplicate_stamp_excludes_the_affected_bucket_only() -> None:
    stamps = [*minutes(utc(2024, 3, 8, 14, 31), 5), utc(2024, 3, 8, 14, 33)]
    stamps += minutes(utc(2024, 3, 8, 14, 36), 5)
    admission = _admit(stamps)
    duplicate = _bucket_at(admission, utc(2024, 3, 8, 14, 30))
    assert duplicate.reasons == (ExclusionReason.DUPLICATE_STAMP,)
    assert duplicate.source_rows == (0, 1, 2, 5, 3, 4)
    assert [bucket.start for bucket in admission.admitted] == [utc(2024, 3, 8, 14, 35)]


def test_misaligned_stamp_is_uncertain_and_cannot_fill_a_slot() -> None:
    stamps = minutes(utc(2024, 3, 8, 14, 31), 5)
    stamps[2] = stamps[2] + timedelta(seconds=30)
    bucket = _bucket_at(_admit(stamps), utc(2024, 3, 8, 14, 30))
    assert bucket.slots[2] is SlotStatus.UNKNOWN
    assert bucket.reasons == (ExclusionReason.UNKNOWN_SLOT, ExclusionReason.MISALIGNED_STAMP)


def test_misaligned_stamp_cannot_hide_inside_an_otherwise_complete_bucket() -> None:
    stamps = [*minutes(utc(2024, 3, 8, 14, 31), 5), utc(2024, 3, 8, 14, 33) + timedelta(seconds=1)]
    bucket = _bucket_at(_admit(stamps), utc(2024, 3, 8, 14, 30))
    assert bucket.slots == (SlotStatus.OBSERVED,) * 5
    assert bucket.reasons == (ExclusionReason.MISALIGNED_STAMP,)


def test_out_of_session_rows_are_excluded_on_the_dst_aware_session_clock() -> None:
    # UNIT: 13:30Z is before the 2024-03-08 (EST) open and after the 2024-03-11 (EDT) open.
    stamps = [*minutes(utc(2024, 3, 8, 13, 31), 5), *minutes(utc(2024, 3, 11, 13, 31), 5)]
    admission = _admit(stamps, period_start=utc(2024, 3, 8, 13, 0))
    before_open = _bucket_at(admission, utc(2024, 3, 8, 13, 30))
    assert before_open.session is None
    assert before_open.slots == (SlotStatus.OUT_OF_SESSION,) * 5
    assert before_open.reasons == (ExclusionReason.OUT_OF_SESSION,)
    assert before_open.source_rows == (0, 1, 2, 3, 4)
    (admitted,) = admission.admitted
    assert (admitted.start, admitted.session) == (utc(2024, 3, 11, 13, 30), date(2024, 3, 11))


def test_early_close_bounds_eligibility() -> None:
    # UNIT: XNYS 2024-11-29 closes early at 18:00Z.
    stamps = [*minutes(utc(2024, 11, 29, 17, 56), 5), *minutes(utc(2024, 11, 29, 18, 1), 5)]
    admission = _admit(
        stamps, period_start=utc(2024, 11, 29, 14, 30), period_end=utc(2024, 11, 29, 19, 0)
    )
    assert [bucket.start for bucket in admission.admitted] == [utc(2024, 11, 29, 17, 55)]
    after_close = _bucket_at(admission, utc(2024, 11, 29, 18, 0))
    assert after_close.reasons == (ExclusionReason.OUT_OF_SESSION,)


def test_empty_early_close_source_expects_only_in_session_buckets() -> None:
    admission = _admit(
        [], period_start=utc(2024, 11, 29, 14, 30), period_end=utc(2024, 11, 29, 19, 0)
    )
    starts = [bucket.start for bucket in admission.buckets]
    assert len(starts) == 42
    assert (starts[0], starts[-1]) == (utc(2024, 11, 29, 14, 30), utc(2024, 11, 29, 17, 55))


def test_no_observation_means_every_expected_bucket_is_excluded_and_none_inserted() -> None:
    admission = _admit([])
    assert admission.admitted == ()
    assert len(admission.excluded) == 2 * 78
    assert {bucket.session for bucket in admission.buckets} == {date(2024, 3, 8), date(2024, 3, 11)}
    for bucket in admission.buckets:
        assert bucket.slots == (SlotStatus.UNKNOWN,) * 5
        assert bucket.reasons == (ExclusionReason.UNKNOWN_SLOT,)
        assert bucket.source_rows == ()


def test_buckets_are_ordered_and_five_minutes_wide() -> None:
    stamps = list(reversed(minutes(utc(2024, 3, 11, 13, 31), 30)))
    admission = _admit(stamps)
    starts = [bucket.start for bucket in admission.buckets]
    assert starts == sorted(starts)
    assert all(bucket.end - bucket.start == FIVE for bucket in admission.buckets)
    assert len(admission.admitted) == 6


def test_between_sessions_nothing_is_expected_and_rows_are_out_of_session() -> None:
    # UNIT: the receipt spans the 2024-03-08 close to the 2024-03-11 open (weekend).
    stamps = minutes(utc(2024, 3, 9, 15, 1), 5)
    admission = _admit(
        stamps, period_start=utc(2024, 3, 8, 21, 0), period_end=utc(2024, 3, 11, 13, 30)
    )
    (bucket,) = admission.buckets
    assert (bucket.start, bucket.session) == (utc(2024, 3, 9, 15, 0), None)
    assert bucket.reasons == (ExclusionReason.OUT_OF_SESSION,)


def _first_session_open() -> datetime:
    """UNIT: the liq-data clock's own first session open, whatever bounds it has at run time."""
    clock = _calendar()
    return clock.session_open(clock.first_session).to_pydatetime().astimezone(UTC)


def test_period_starting_before_the_clock_first_session_refuses() -> None:
    first_open = _first_session_open()
    with pytest.raises(CanonicalDataRefused, match="first session") as refused:
        _admit([], period_start=first_open - timedelta(days=1), period_end=first_open + FIVE)
    assert refused.value.reason is Refusal.PERIOD_INVALID


def test_period_starting_on_the_clock_first_session_date_is_admissible() -> None:
    first_open = _first_session_open()
    midnight = first_open.replace(hour=0, minute=0)
    admission = _admit([], period_start=midnight, period_end=first_open + FIVE)
    assert [bucket.start for bucket in admission.buckets] == [first_open]


def _last_session_bounds() -> tuple[datetime, datetime]:
    """UNIT: the liq-data clock's own last session, whatever bounds it has at run time."""
    clock = _calendar()
    last = clock.last_session
    return (
        clock.session_open(last).to_pydatetime().astimezone(UTC),
        clock.session_close(last).to_pydatetime().astimezone(UTC),
    )


def test_period_ending_after_the_clock_last_session_refuses() -> None:
    last_open, _ = _last_session_bounds()
    with pytest.raises(CanonicalDataRefused, match="last session") as refused:
        _admit([], period_start=last_open, period_end=last_open + timedelta(days=1))
    assert refused.value.reason is Refusal.PERIOD_INVALID


def test_period_ending_on_the_clock_last_session_date_is_admissible() -> None:
    last_open, last_close = _last_session_bounds()
    admission = _admit([], period_start=last_open, period_end=last_close)
    assert (admission.buckets[0].start, admission.buckets[-1].end) == (last_open, last_close)


def test_value_aggregation_stays_unavailable_without_touching_the_source() -> None:
    with pytest.raises(CanonicalDataUnavailable):
        canonical_five_minute_bars(source(Untouchable()))
