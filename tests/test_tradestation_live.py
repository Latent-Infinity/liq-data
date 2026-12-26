"""TradeStationProvider live reads for liq-alert: 1-minute bars ending now and two-sided quotes.

Oracle record 2026-11-22 (TradeStation paper), conditions 19, 23 and 27: no date
parameters, a lookback capped at the current plus previous regular session,
nothing written to a store, and a rate limit surfacing at once rather than after
a backoff.
"""

from __future__ import annotations

from datetime import UTC, datetime

import httpx
import pytest
import respx

from liq.data.exceptions import ProviderError, RateLimitError
from liq.data.providers.tradestation import TradeStationProvider

TOKEN = "https://signin.tradestation.com/oauth/token"
# Tuesday 2023-06-06 15:00 UTC: Monday's 390 minutes plus 90 of Tuesday's.
NOW = datetime(2023, 6, 6, 15, 0, tzinfo=UTC)
WINDOW = 390 + 90
# Monday 04:00-20:00 ET (960) plus Tuesday 04:00-11:00 ET (420).
EXTENDED_WINDOW = 960 + 420


@pytest.fixture
def provider() -> TradeStationProvider:
    p = TradeStationProvider(
        client_id="test_client_id", client_secret="test_client_secret", refresh_token="rt"
    )
    p._clock = lambda: NOW  # ty: ignore[unresolved-attribute]
    return p


def _token() -> None:
    respx.post(TOKEN).mock(
        return_value=httpx.Response(200, json={"access_token": "at", "expires_in": 1200})
    )


def _bar(stamp: str, status: str = "Closed") -> dict:
    return {
        "TimeStamp": stamp,
        "Open": "125.38",
        "High": "126.31",
        "Low": "125.23",
        "Close": "125.82",
        "TotalVolume": "8677477",
        "BarStatus": status,
        "IsRealtime": True,
        "Epoch": 1,
    }


class TestLiveMinuteBars:
    @respx.mock
    def test_keeps_bar_end_status_and_realtime_and_sends_no_dates(
        self, provider: TradeStationProvider
    ) -> None:
        _token()
        route = respx.get(url__regex=r".*/marketdata/barcharts/NVDA.*").mock(
            return_value=httpx.Response(
                200,
                json={"Bars": [_bar("2023-06-06T14:59:00Z"), _bar("2023-06-06T15:00:00Z", "Open")]},
            )
        )

        frame = provider.fetch_live_minute_bars("NVDA", barsback=2)

        params = route.calls.last.request.url.params
        assert params["interval"] == "1" and params["unit"] == "Minute"
        assert params["barsback"] == "2"
        assert "lastdate" not in params and "firstdate" not in params
        assert frame["bar_end"].to_list() == [
            datetime(2023, 6, 6, 14, 59, tzinfo=UTC),
            datetime(2023, 6, 6, 15, 0, tzinfo=UTC),
        ]
        assert frame["bar_status"].to_list() == ["Closed", "Open"]
        assert frame["is_realtime"].to_list() == [True, True]
        assert frame["close"].to_list() == ["125.82", "125.82"], "prices stay exact strings"

    def test_the_lookback_is_capped_at_the_current_and_previous_session(
        self, provider: TradeStationProvider
    ) -> None:
        with pytest.raises(ValueError, match="current and previous regular session"):
            provider.fetch_live_minute_bars("NVDA", barsback=WINDOW + 1)

    @respx.mock
    def test_the_full_window_is_permitted(self, provider: TradeStationProvider) -> None:
        _token()
        route = respx.get(url__regex=r".*/marketdata/barcharts/NVDA.*").mock(
            return_value=httpx.Response(200, json={"Bars": []})
        )
        assert provider.fetch_live_minute_bars("NVDA", barsback=WINDOW).height == 0
        assert route.calls.last.request.url.params["barsback"] == str(WINDOW)

    @respx.mock
    def test_the_default_reads_the_regular_session_template(
        self, provider: TradeStationProvider
    ) -> None:
        _token()
        route = respx.get(url__regex=r".*/marketdata/barcharts/NVDA.*").mock(
            return_value=httpx.Response(200, json={"Bars": []})
        )
        provider.fetch_live_minute_bars("NVDA", barsback=1)
        assert route.calls.last.request.url.params["sessiontemplate"] == "Default"

    @respx.mock
    def test_all_sessions_read_pre_and_post_market_up_to_the_extended_window(
        self, provider: TradeStationProvider
    ) -> None:
        _token()
        route = respx.get(url__regex=r".*/marketdata/barcharts/NVDA.*").mock(
            return_value=httpx.Response(200, json={"Bars": []})
        )
        provider.fetch_live_minute_bars("NVDA", barsback=EXTENDED_WINDOW, sessions="all")
        params = route.calls.last.request.url.params
        assert params["sessiontemplate"] == "USEQPreAndPost"
        assert params["barsback"] == str(EXTENDED_WINDOW)

    def test_the_extended_lookback_is_capped_at_both_sessions_04_00_to_20_00(
        self, provider: TradeStationProvider
    ) -> None:
        with pytest.raises(ValueError, match="extended"):
            provider.fetch_live_minute_bars("NVDA", barsback=EXTENDED_WINDOW + 1, sessions="all")

    def test_in_pre_market_the_extended_cap_reaches_monday_not_friday(
        self, provider: TradeStationProvider
    ) -> None:
        """Tuesday 07:00 ET: Monday's 960 minutes plus Tuesday's 180 (EH3)."""
        provider._clock = lambda: datetime(2023, 6, 6, 11, 0, tzinfo=UTC)  # ty: ignore[unresolved-attribute]
        with pytest.raises(ValueError, match="1140 minutes"):
            provider.fetch_live_minute_bars("NVDA", barsback=1141, sessions="all")

    def test_an_unknown_session_view_is_refused(self, provider: TradeStationProvider) -> None:
        with pytest.raises(ValueError, match="sessions"):
            provider.fetch_live_minute_bars("NVDA", barsback=1, sessions="extended")  # ty: ignore[invalid-argument-type]

    @pytest.mark.parametrize("barsback", [0, -1])
    def test_a_non_positive_lookback_is_refused(
        self, provider: TradeStationProvider, barsback: int
    ) -> None:
        with pytest.raises(ValueError, match="positive"):
            provider.fetch_live_minute_bars("NVDA", barsback=barsback)

    @respx.mock
    def test_a_rate_limit_surfaces_at_once(self, provider: TradeStationProvider) -> None:
        _token()
        route = respx.get(url__regex=r".*/marketdata/barcharts/NVDA.*").mock(
            return_value=httpx.Response(429, headers={"X-RateLimit-Reset": "30"})
        )
        with pytest.raises(RateLimitError):
            provider.fetch_live_minute_bars("NVDA", barsback=5)
        assert route.call_count == 1, "the live path must not retry or back off"

    @respx.mock
    def test_a_malformed_bar_is_refused_not_skipped(self, provider: TradeStationProvider) -> None:
        _token()
        bad = _bar("2023-06-06T14:59:00Z")
        del bad["BarStatus"]
        respx.get(url__regex=r".*/marketdata/barcharts/NVDA.*").mock(
            return_value=httpx.Response(200, json={"Bars": [bad]})
        )
        with pytest.raises(ProviderError, match="BarStatus"):
            provider.fetch_live_minute_bars("NVDA", barsback=1)


class TestLiveQuote:
    @respx.mock
    def test_returns_both_sides_trade_time_and_flags(self, provider: TradeStationProvider) -> None:
        _token()
        respx.get(url__regex=r".*/marketdata/quotes/NVDA$").mock(
            return_value=httpx.Response(
                200,
                json={
                    "Quotes": [
                        {
                            "Symbol": "NVDA",
                            "Bid": "130.01",
                            "Ask": "130.03",
                            "Last": "130.01",
                            "TradeTime": "2023-06-06T14:59:58Z",
                            "MarketFlags": {"IsDelayed": False, "IsHalted": False},
                        }
                    ]
                },
            )
        )

        quote = provider.fetch_live_quote("NVDA")

        assert quote == {
            "symbol": "NVDA",
            "bid": "130.01",
            "ask": "130.03",
            "last": "130.01",
            "trade_time": datetime(2023, 6, 6, 14, 59, 58, tzinfo=UTC),
            "is_halted": False,
            "is_delayed": False,
        }

    @respx.mock
    def test_absent_flags_are_reported_absent_not_false(
        self, provider: TradeStationProvider
    ) -> None:
        _token()
        respx.get(url__regex=r".*/marketdata/quotes/NVDA$").mock(
            return_value=httpx.Response(
                200,
                json={
                    "Quotes": [
                        {
                            "Symbol": "NVDA",
                            "Bid": "1",
                            "Ask": "2",
                            "Last": "1",
                            "TradeTime": "2023-06-06T14:59:58Z",
                        }
                    ]
                },
            )
        )
        quote = provider.fetch_live_quote("NVDA")
        assert quote["is_halted"] is None and quote["is_delayed"] is None

    @respx.mock
    @pytest.mark.parametrize("missing", ["Bid", "Ask", "TradeTime"])
    def test_a_one_sided_quote_is_refused(
        self, provider: TradeStationProvider, missing: str
    ) -> None:
        _token()
        raw = {
            "Symbol": "NVDA",
            "Bid": "1",
            "Ask": "2",
            "Last": "1",
            "TradeTime": "2023-06-06T14:59:58Z",
        }
        del raw[missing]
        respx.get(url__regex=r".*/marketdata/quotes/NVDA$").mock(
            return_value=httpx.Response(200, json={"Quotes": [raw]})
        )
        with pytest.raises(ProviderError, match=missing):
            provider.fetch_live_quote("NVDA")

    @respx.mock
    def test_no_quote_is_refused(self, provider: TradeStationProvider) -> None:
        _token()
        respx.get(url__regex=r".*/marketdata/quotes/NVDA$").mock(
            return_value=httpx.Response(200, json={"Quotes": []})
        )
        with pytest.raises(ProviderError, match="no quote"):
            provider.fetch_live_quote("NVDA")
