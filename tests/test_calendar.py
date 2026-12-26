"""Tests for ``liq.data.calendar`` — trading-session helpers used by
the scanner to translate window specs into concrete UTC bounds.

The helpers wrap ``exchange_calendars.XNYS`` so the rest of the LIQ
stack does not need to know about ``exchange_calendars`` directly.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from liq.data.calendar import (
    extended_trading_minutes_window,
    nyse_session_close,
    trading_minutes_window,
    trading_sessions_window,
)


class TestTradingMinutesWindow:
    """``trading_minutes_window(end, n)`` returns the ``(start, end)``
    half-open window covering the previous ``n`` trading minutes."""

    def test_full_session_window_of_390_minutes(self) -> None:
        # NYSE regular session is 09:30-16:00 ET → 13:30-20:00 UTC (DST).
        # 2024-06-03 is a regular Monday.
        end = datetime(2024, 6, 3, 20, 0, tzinfo=UTC)
        start, resolved_end = trading_minutes_window(end, 390)
        assert resolved_end == end
        assert start == datetime(2024, 6, 3, 13, 30, tzinfo=UTC)

    def test_small_window_aligns_to_minute_grain(self) -> None:
        end = datetime(2024, 6, 3, 14, 0, tzinfo=UTC)
        start, _ = trading_minutes_window(end, 30)
        assert start == datetime(2024, 6, 3, 13, 30, tzinfo=UTC)

    def test_friday_to_monday_spanner(self) -> None:
        # Asking for 30 trading minutes ending Monday 13:35 UTC should
        # span Friday's close into Monday's open.
        end = datetime(2024, 6, 3, 13, 35, tzinfo=UTC)
        start, _ = trading_minutes_window(end, 30)
        # 5 minutes from Monday + 25 from Friday's close (last 25 minutes
        # of the regular session).
        assert start == datetime(2024, 5, 31, 19, 35, tzinfo=UTC)

    def test_early_close_session_uses_actual_session_minutes(self) -> None:
        end = datetime(2024, 11, 29, 18, 0, tzinfo=UTC)
        start, resolved_end = trading_minutes_window(end, 210)
        assert resolved_end == end
        assert start == datetime(2024, 11, 29, 14, 30, tzinfo=UTC)

    def test_dst_shift_is_resolved_by_exchange_calendar(self) -> None:
        before_dst_start, _ = trading_minutes_window(datetime(2024, 3, 8, 21, 0, tzinfo=UTC), 390)
        after_dst_start, _ = trading_minutes_window(datetime(2024, 3, 11, 20, 0, tzinfo=UTC), 390)
        assert before_dst_start == datetime(2024, 3, 8, 14, 30, tzinfo=UTC)
        assert after_dst_start == datetime(2024, 3, 11, 13, 30, tzinfo=UTC)

    def test_rejects_zero_or_negative_n(self) -> None:
        end = datetime(2024, 6, 3, 20, 0, tzinfo=UTC)
        with pytest.raises(ValueError, match="positive"):
            trading_minutes_window(end, 0)
        with pytest.raises(ValueError, match="positive"):
            trading_minutes_window(end, -1)


class TestExtendedTradingMinutesWindow:
    def test_premarket_window_uses_extended_grid(self) -> None:
        end = datetime(2024, 6, 3, 13, 30, tzinfo=UTC)
        start, resolved_end = extended_trading_minutes_window(end, 330)
        assert resolved_end == end
        assert start == datetime(2024, 6, 3, 8, 0, tzinfo=UTC)

    def test_extended_grid_respects_dst(self) -> None:
        before_dst_start, _ = extended_trading_minutes_window(
            datetime(2024, 3, 8, 14, 30, tzinfo=UTC), 330
        )
        after_dst_start, _ = extended_trading_minutes_window(
            datetime(2024, 3, 11, 13, 30, tzinfo=UTC), 330
        )
        assert before_dst_start == datetime(2024, 3, 8, 9, 0, tzinfo=UTC)
        assert after_dst_start == datetime(2024, 3, 11, 8, 0, tzinfo=UTC)

    def test_rejects_zero_or_negative_n(self) -> None:
        end = datetime(2024, 6, 3, 20, 0, tzinfo=UTC)
        with pytest.raises(ValueError, match="positive"):
            extended_trading_minutes_window(end, 0)


class TestTradingSessionsWindow:
    """``trading_sessions_window(end, n)`` returns the open-of-session-N
    through ``end`` window — useful for "last N trading days"."""

    def test_one_session_returns_open_of_same_session(self) -> None:
        end = datetime(2024, 6, 3, 20, 0, tzinfo=UTC)
        start, resolved_end = trading_sessions_window(end, 1)
        assert start == datetime(2024, 6, 3, 13, 30, tzinfo=UTC)
        assert resolved_end == end

    def test_three_sessions_walks_back_two_sessions(self) -> None:
        end = datetime(2024, 6, 5, 20, 0, tzinfo=UTC)
        start, _ = trading_sessions_window(end, 3)
        # Mon, Tue, Wed → start = Mon open
        assert start == datetime(2024, 6, 3, 13, 30, tzinfo=UTC)


class TestNyseSessionClose:
    def test_regular_session_close_is_2000_utc(self) -> None:
        close = nyse_session_close(datetime(2024, 6, 3, tzinfo=UTC).date())
        assert close == datetime(2024, 6, 3, 20, 0, tzinfo=UTC)

    def test_early_close_session_is_1800_utc(self) -> None:
        # 2024-11-29 (day after Thanksgiving) closes at 13:00 ET = 18:00 UTC.
        close = nyse_session_close(datetime(2024, 11, 29, tzinfo=UTC).date())
        assert close == datetime(2024, 11, 29, 18, 0, tzinfo=UTC)


def test_last_completed_session_is_yesterday_during_a_session_and_today_after_the_close() -> None:
    from liq.data.calendar import last_completed_session

    assert last_completed_session(datetime(2023, 6, 6, 15, 0, tzinfo=UTC)) == date(2023, 6, 5)
    assert last_completed_session(datetime(2023, 6, 6, 20, 0, tzinfo=UTC)) == date(2023, 6, 6)
    # Monday before the open: Friday; and the day after Thanksgiving closes at 13:00 ET.
    assert last_completed_session(datetime(2023, 6, 5, 12, 0, tzinfo=UTC)) == date(2023, 6, 2)
    assert last_completed_session(datetime(2023, 11, 24, 18, 5, tzinfo=UTC)) == date(2023, 11, 24)


def test_regular_sessions_lists_exchange_sessions_inclusive_and_skips_holidays() -> None:
    from liq.data.calendar import regular_sessions

    # Thanksgiving 2023-11-23 is closed; the 24th is a half day but a session.
    assert regular_sessions(date(2023, 11, 21), date(2023, 11, 27)) == [
        date(2023, 11, 21),
        date(2023, 11, 22),
        date(2023, 11, 24),
        date(2023, 11, 27),
    ]
    assert regular_sessions(date(2023, 11, 25), date(2023, 11, 26)) == []
    assert regular_sessions(date(2023, 11, 27), date(2023, 11, 21)) == []


def test_session_open_is_the_regular_open_in_utc() -> None:
    from liq.data.calendar import nyse_session_open

    assert nyse_session_open(date(2023, 6, 6)) == datetime(2023, 6, 6, 13, 30, tzinfo=UTC)
    assert nyse_session_open(date(2023, 11, 24)) == datetime(2023, 11, 24, 14, 30, tzinfo=UTC)


class TestLabelBarEndSessions:
    """``label_bar_end_sessions`` labels 1m bar-END stamps against XNYS.

    Regular means the bar ends in ``(open, close]``; extended means it ends in
    ``(04:00, 20:00]`` New York time of a session but outside that interval;
    anything else -- weekends, holidays, overnight -- is outside.
    """

    @staticmethod
    def _label(*stamps: datetime) -> list[str]:
        import polars as pl

        from liq.data.calendar import label_bar_end_sessions

        series = pl.Series("timestamp", list(stamps), dtype=pl.Datetime("us", "UTC"))
        return label_bar_end_sessions(series).to_list()

    @staticmethod
    def _et(y: int, m: int, d: int, hh: int, mm: int) -> datetime:
        from zoneinfo import ZoneInfo

        return datetime(y, m, d, hh, mm, tzinfo=ZoneInfo("America/New_York")).astimezone(UTC)

    def test_open_and_close_boundaries_use_bar_end(self) -> None:
        et = self._et
        assert self._label(
            et(2025, 6, 3, 9, 30),
            et(2025, 6, 3, 9, 31),
            et(2025, 6, 3, 16, 0),
            et(2025, 6, 3, 16, 1),
        ) == ["extended", "regular", "regular", "extended"]

    def test_extended_window_is_0400_exclusive_to_2000_inclusive(self) -> None:
        et = self._et
        assert self._label(
            et(2025, 6, 3, 4, 0),
            et(2025, 6, 3, 4, 1),
            et(2025, 6, 3, 20, 0),
            et(2025, 6, 3, 20, 1),
            et(2025, 6, 3, 0, 0),
        ) == ["outside", "extended", "extended", "outside", "outside"]

    def test_early_close_moves_the_regular_boundary(self) -> None:
        # 2025-11-28 (day after Thanksgiving) closes at 13:00 ET.
        et = self._et
        assert self._label(et(2025, 11, 28, 13, 0), et(2025, 11, 28, 13, 1)) == [
            "regular",
            "extended",
        ]

    @pytest.mark.parametrize(
        ("session", "utc_open_hour"),
        [
            (date(2025, 3, 7), 14),  # before spring-forward (EST)
            (date(2025, 3, 10), 13),  # after spring-forward (EDT)
            (date(2025, 10, 31), 13),  # before fall-back (EDT)
            (date(2025, 11, 3), 14),  # after fall-back (EST)
        ],
    )
    def test_dst_transitions(self, session: date, utc_open_hour: int) -> None:
        first_regular = datetime(
            session.year, session.month, session.day, utc_open_hour, 31, tzinfo=UTC
        )
        last_pre = first_regular.replace(minute=30)
        assert self._label(last_pre, first_regular) == ["extended", "regular"]

    def test_holiday_and_weekend_are_outside(self) -> None:
        et = self._et
        assert self._label(
            et(2025, 12, 25, 10, 0),  # Christmas
            et(2025, 11, 22, 10, 0),  # Saturday
            et(2025, 11, 23, 18, 0),  # Sunday
        ) == ["outside", "outside", "outside"]

    def test_empty_series(self) -> None:
        assert self._label() == []

    def test_naive_stamps_are_refused(self) -> None:
        import polars as pl

        from liq.data.calendar import label_bar_end_sessions

        with pytest.raises(ValueError, match="UTC"):
            label_bar_end_sessions(pl.Series([datetime(2025, 6, 3, 14, 0)]))


# --- the live extended window (Oracle record 2026-11-27 (extended hours) EH3) ----


@pytest.mark.parametrize(
    ("now", "start"),
    [
        # Tuesday 07:00 ET: Tuesday's span has begun, so Monday 04:00, not Friday.
        (datetime(2023, 6, 6, 11, 0, tzinfo=UTC), datetime(2023, 6, 5, 8, 0, tzinfo=UTC)),
        # Monday 17:00 and 22:00 ET: Monday is the current session day.
        (datetime(2023, 6, 5, 21, 0, tzinfo=UTC), datetime(2023, 6, 2, 8, 0, tzinfo=UTC)),
        (datetime(2023, 6, 6, 2, 0, tzinfo=UTC), datetime(2023, 6, 2, 8, 0, tzinfo=UTC)),
        # Monday 03:00 ET: Monday's span has not begun, so Friday is current.
        (datetime(2023, 6, 5, 7, 0, tzinfo=UTC), datetime(2023, 6, 1, 8, 0, tzinfo=UTC)),
        # Saturday noon ET.
        (datetime(2023, 6, 3, 16, 0, tzinfo=UTC), datetime(2023, 6, 1, 8, 0, tzinfo=UTC)),
        # Independence Day, a Tuesday holiday after Monday's early close.
        (datetime(2023, 7, 4, 14, 0, tzinfo=UTC), datetime(2023, 6, 30, 8, 0, tzinfo=UTC)),
        # The early-close Monday itself, after its 13:00 close.
        (datetime(2023, 7, 3, 19, 0, tzinfo=UTC), datetime(2023, 6, 30, 8, 0, tzinfo=UTC)),
        # Both DST transitions: 04:00 local on either side of the change.
        (datetime(2023, 3, 13, 11, 0, tzinfo=UTC), datetime(2023, 3, 10, 9, 0, tzinfo=UTC)),
        (datetime(2023, 11, 6, 12, 0, tzinfo=UTC), datetime(2023, 11, 3, 8, 0, tzinfo=UTC)),
    ],
    ids=[
        "tue-0700",
        "mon-1700",
        "mon-2200",
        "mon-0300",
        "saturday",
        "holiday",
        "early-close",
        "dst-spring",
        "dst-fall",
    ],
)
def test_the_live_extended_window_starts_at_the_previous_session_days_04_00(
    now: datetime, start: datetime
) -> None:
    from liq.data.calendar import extended_live_window_start

    assert extended_live_window_start(now) == start


def test_an_early_close_sessions_post_market_runs_to_20_00() -> None:
    from liq.data.calendar import all_session_minutes

    # 2023-07-03 closed at 13:00 ET: 04:00-20:00 is still 960 minutes.
    day = all_session_minutes(
        datetime(2023, 7, 3, 4, 0, tzinfo=UTC), datetime(2023, 7, 4, 4, 0, tzinfo=UTC)
    )
    assert len(day) == 960
    assert day[0] == datetime(2023, 7, 3, 8, 0, tzinfo=UTC)
    assert day[-1] == datetime(2023, 7, 3, 23, 59, tzinfo=UTC)
