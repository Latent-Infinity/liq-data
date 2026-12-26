"""TradeStation REST API provider implementation.

This module implements the BaseProvider interface for TradeStation's brokerage API,
providing access to stocks (equities) and futures market data.

TradeStation API Documentation: https://api.tradestation.com/docs/

Features:
- Stock and futures instrument discovery
- OHLCV bar data via GetBars endpoint
- OAuth2 authentication with automatic token refresh
- Rate-limit reset handling from TradeStation response headers
- Automatic pagination for large date ranges
"""

import logging
import random
import time
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from typing import Any, Literal, cast
from urllib.parse import urlencode

import httpx
import polars as pl

from liq.data.exceptions import (
    AuthenticationError,
    ProviderError,
    RateLimitError,
)
from liq.data.providers.base import BaseProvider

logger = logging.getLogger(__name__)


class _TradeStationRateLimitError(RateLimitError):
    """Rate limit with the provider-declared reset delay, when present."""

    def __init__(self, retry_after_s: float | None) -> None:
        super().__init__("TradeStation rate limit exceeded")
        self.retry_after_s = retry_after_s


class TradeStationProvider(BaseProvider):
    """TradeStation REST API provider for stocks and futures data.

    Provides access to TradeStation's market data through their REST API
    using OAuth2 authentication.

    Example:
        provider = TradeStationProvider(
            client_id="your_client_id",
            client_secret="your_client_secret",
            refresh_token="your_refresh_token",
        )

        # Fetch stock data
        bars = provider.fetch_bars(
            "AAPL",
            start=date(2024, 1, 1),
            end=date(2024, 1, 31),
            timeframe="1h"
        )

        # Fetch futures data
        bars = provider.fetch_bars(
            "ESZ24",
            start=date(2024, 1, 1),
            end=date(2024, 1, 31),
            timeframe="1h"
        )
    """

    # TradeStation API URLs
    BASE_URL = "https://api.tradestation.com/v3"
    AUTH_URL = "https://signin.tradestation.com/oauth/token"
    AUTHORIZE_URL = "https://signin.tradestation.com/authorize"
    DEFAULT_AUDIENCE = "https://api.tradestation.com"
    DEFAULT_SCOPE = "openid profile offline_access MarketData ReadAccount Trade"

    # Bare labels formerly rewritten to continuous futures; several are also
    # equity tickers (CL = Colgate-Palmolive, ES = Eversource), so they are refused.
    AMBIGUOUS_BARE_FUTURES_ROOTS = frozenset(
        {"ES", "NQ", "CL", "GC", "SI", "ZB", "ZN", "ZS", "ZC", "ZW"}
    )

    # Timeframe to TradeStation unit/interval mapping
    TIMEFRAME_MAP = {
        "1m": ("Minute", 1),
        "5m": ("Minute", 5),
        "15m": ("Minute", 15),
        "30m": ("Minute", 30),
        "1h": ("Minute", 60),
        "4h": ("Minute", 240),
        "1d": ("Daily", 1),
        "1w": ("Weekly", 1),
    }

    # Maximum bars per request (TradeStation per-request bar cap, all timeframes).
    MAX_BARS_PER_REQUEST = 57600  # ~40 days of minute data
    # Tradestation also caps each intraday request at this many minute-equivalents
    # (barsback × interval_minutes). Hit empirically as HTTP 400 with message
    # "Request exceeds history limit: a maximum of 500000 intraday minutes ...".
    INTRADAY_MINUTE_LIMIT_PER_REQUEST = 500_000
    # Positive jitter avoids synchronized retries without retrying before a
    # provider-declared reset. Cap it so long reset windows stay predictable.
    RETRY_JITTER_RATIO = 0.1
    RETRY_MAX_JITTER_SECONDS = 1.0

    def __init__(
        self,
        client_id: str | None = None,
        client_secret: str | None = None,
        refresh_token: str | None = None,
        timeout: float = 30.0,
        retry_base_delay_s: float = 30.0,
        retry_max_attempts: int = 3,
    ) -> None:
        """Initialize TradeStation provider.

        Args:
            client_id: OAuth2 client ID (required)
            client_secret: OAuth2 client secret (required)
            refresh_token: OAuth2 refresh token (required)
            timeout: Request timeout in seconds (default: 30)
            retry_base_delay_s: Initial backoff delay for ``RateLimitError`` retries.
                Doubles after each retry and receives bounded positive jitter.
                Tests should pass 0.0 to skip waiting.
            retry_max_attempts: Number of *retries* after a ``RateLimitError``
                (so total attempts = retry_max_attempts + 1). 0 disables retry.

        Raises:
            ValueError: If required credentials are missing
        """
        if not client_id:
            raise ValueError("client_id is required for TradeStation provider")
        if not client_secret:
            raise ValueError("client_secret is required for TradeStation provider")
        self._client_id = client_id
        self._client_secret = client_secret
        self._refresh_token = refresh_token
        self._timeout = timeout
        self._retry_base_delay_s = retry_base_delay_s
        self._retry_max_attempts = retry_max_attempts

        # Token state
        self._access_token: str | None = None
        self._token_expires_at: datetime | None = None

        # HTTP client created lazily
        self._client: httpx.Client | None = None
        # What "now" is for the live-window cap; replaceable in tests only.
        self._clock: Callable[[], datetime] = lambda: datetime.now(UTC)

    def _get_client(self) -> httpx.Client:
        """Get or create the HTTP client."""
        if self._client is None:
            self._client = httpx.Client(timeout=self._timeout)
        return self._client

    @property
    def name(self) -> str:
        """Provider name identifier."""
        return "tradestation"

    @property
    def supported_timeframes(self) -> list[str]:
        """Return supported timeframes for TradeStation."""
        return list(self.TIMEFRAME_MAP.keys())

    @property
    def refresh_token(self) -> str | None:
        """Return the current refresh token (may rotate)."""
        return self._refresh_token

    @classmethod
    def build_authorization_url(
        cls,
        client_id: str,
        redirect_uri: str,
        scope: str | None = None,
        state: str | None = None,
        audience: str | None = None,
    ) -> str:
        """Build the TradeStation authorization URL for the Auth Code flow."""
        params = {
            "response_type": "code",
            "client_id": client_id,
            "audience": audience or cls.DEFAULT_AUDIENCE,
            "redirect_uri": redirect_uri,
            "scope": scope or cls.DEFAULT_SCOPE,
        }
        if state:
            params["state"] = state
        return f"{cls.AUTHORIZE_URL}?{urlencode(params)}"

    @classmethod
    def exchange_authorization_code(
        cls,
        client_id: str,
        client_secret: str,
        code: str,
        redirect_uri: str,
        timeout: float = 30.0,
    ) -> dict[str, Any]:
        """Exchange an authorization code for access and refresh tokens."""
        try:
            response = httpx.post(
                cls.AUTH_URL,
                data={
                    "grant_type": "authorization_code",
                    "client_id": client_id,
                    "client_secret": client_secret,
                    "code": code,
                    "redirect_uri": redirect_uri,
                },
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                timeout=timeout,
            )
        except httpx.RequestError as e:
            raise AuthenticationError(f"OAuth2 auth-code exchange failed: {e}") from e

        if response.status_code != 200:
            raise AuthenticationError(
                f"OAuth2 auth-code exchange failed: {response.status_code} - {response.text}"
            )

        return cast(dict[str, Any], response.json())

    def _ensure_authenticated(self) -> None:
        """Ensure we have a valid access token, refreshing if needed."""
        now = datetime.now(UTC)

        # Check if we need to refresh - skip if token valid for 60+ seconds
        if (
            self._access_token
            and self._token_expires_at
            and now < self._token_expires_at - timedelta(seconds=60)
        ):
            return

        if not self._refresh_token:
            raise AuthenticationError(
                "TradeStation refresh token not configured. "
                "Generate one via the auth code flow and set TRADESTATION_REFRESH_TOKEN."
            )

        # Refresh the token
        client = self._get_client()

        try:
            response = client.post(
                self.AUTH_URL,
                data={
                    "grant_type": "refresh_token",
                    "client_id": self._client_id,
                    "client_secret": self._client_secret,
                    "refresh_token": self._refresh_token,
                },
                headers={"Content-Type": "application/x-www-form-urlencoded"},
            )
        except httpx.RequestError as e:
            raise AuthenticationError(f"OAuth2 token refresh request failed: {e}") from e

        if response.status_code != 200:
            raise AuthenticationError(
                f"OAuth2 token refresh failed: {response.status_code} - {response.text}"
            )

        data = response.json()
        self._access_token = data["access_token"]
        self._token_expires_at = now + timedelta(seconds=data.get("expires_in", 1200))

        # Update refresh token if a new one was issued
        if "refresh_token" in data:
            new_refresh = data["refresh_token"]
            if new_refresh and new_refresh != self._refresh_token:
                from liq.data.settings import get_settings, persist_env_value

                settings = get_settings()
                if settings.tradestation_persist_refresh_token:
                    persist_env_value("TRADESTATION_REFRESH_TOKEN", new_refresh)
                    logger.info("TradeStation refresh token rotated and persisted to .env.")
                else:
                    logger.warning(
                        "TradeStation refresh token rotated; update TRADESTATION_REFRESH_TOKEN "
                        "to persist it across runs."
                    )
                self._refresh_token = new_refresh

    def _make_request(
        self,
        method: str,
        endpoint: str,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Make an authenticated API request.

        Args:
            method: HTTP method (GET, POST, etc.)
            endpoint: API endpoint path
            params: Query parameters

        Returns:
            JSON response as dict

        Raises:
            AuthenticationError: If authentication fails
            RateLimitError: If rate limit is exceeded
            ProviderError: If API call fails
        """
        self._ensure_authenticated()

        client = self._get_client()
        url = f"{self.BASE_URL}{endpoint}"

        headers = {
            "Authorization": f"Bearer {self._access_token}",
            "Content-Type": "application/json",
        }

        try:
            response = client.request(method, url, params=params, headers=headers)
        except httpx.RequestError as e:
            raise ProviderError(f"TradeStation API request failed: {e}") from e

        if response.status_code == 401:
            raise AuthenticationError(f"TradeStation authentication failed: {response.text}")

        if response.status_code == 429:
            reset_header = response.headers.get("X-RateLimit-Reset")
            try:
                retry_after_s = float(reset_header) if reset_header is not None else None
            except ValueError:
                retry_after_s = None
            if retry_after_s is not None and retry_after_s < 0:
                retry_after_s = None
            raise _TradeStationRateLimitError(retry_after_s)

        if response.status_code != 200:
            raise ProviderError(f"TradeStation API error: {response.status_code} - {response.text}")

        return cast(dict[str, Any], response.json())

    def _make_request_with_backoff(
        self,
        method: str,
        endpoint: str,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Wrap _make_request with exponential backoff on RateLimitError.

        Total attempts = ``self._retry_max_attempts + 1``. Fallback delay doubles
        each retry starting at ``self._retry_base_delay_s``. Provider reset delays
        take precedence. Both receive bounded positive jitter. When retries are
        exhausted the last ``RateLimitError`` propagates. Pass
        ``retry_base_delay_s=0`` in tests to skip waiting.
        """
        delay = self._retry_base_delay_s
        for attempt in range(self._retry_max_attempts + 1):
            try:
                return self._make_request(method, endpoint, params)
            except RateLimitError as error:
                if attempt == self._retry_max_attempts:
                    raise
                retry_after_s = (
                    error.retry_after_s if isinstance(error, _TradeStationRateLimitError) else None
                )
                base_wait_s = retry_after_s if retry_after_s is not None else delay
                wait_s = self._jittered_retry_wait(base_wait_s)
                if wait_s > 0:
                    logger.warning(
                        "TradeStation rate limited; waiting %.3f seconds before retry",
                        wait_s,
                    )
                    time.sleep(wait_s)
                delay *= 2
        # Unreachable — loop either returns or raises.
        raise RateLimitError("TradeStation rate limit exceeded after retries")

    def _jittered_retry_wait(self, base_wait_s: float) -> float:
        """Add bounded positive jitter without retrying before the base delay."""
        if base_wait_s <= 0:
            return 0.0
        jitter_cap_s = min(
            base_wait_s * self.RETRY_JITTER_RATIO,
            self.RETRY_MAX_JITTER_SECONDS,
        )
        return base_wait_s + random.uniform(0.0, jitter_cap_s)

    def _safe_bars_per_request(self, timeframe: str) -> int:
        """Bars to request per single API call honoring Tradestation's limits.

        Daily/Weekly: capped only by ``MAX_BARS_PER_REQUEST``. Minute timeframes
        also capped by the 500,000 minute-equivalents per request rule.
        """
        unit, interval = self.TIMEFRAME_MAP[timeframe]
        if unit == "Minute":
            minute_cap = self.INTRADAY_MINUTE_LIMIT_PER_REQUEST // interval
            return min(self.MAX_BARS_PER_REQUEST, minute_cap)
        return self.MAX_BARS_PER_REQUEST

    def _bars_per_request_for_window(self, timeframe: str, start: date, end: date) -> int:
        """Bound coarse-bar requests to the requested calendar span.

        A calendar-day upper bound cannot omit a daily observation because a
        market has at most one daily bar per calendar date. Weekly requests
        retain two boundary bars as a conservative cushion. Intraday requests
        keep their existing provider-limit pagination contract.
        """
        safe_cap = self._safe_bars_per_request(timeframe)
        unit, _ = self.TIMEFRAME_MAP[timeframe]
        span_days = max(1, (end - start).days + 1)
        if unit == "Daily":
            return min(safe_cap, span_days)
        if unit == "Weekly":
            weekly_upper_bound = (span_days + 6) // 7 + 2
            return min(safe_cap, weekly_upper_bound)
        return safe_cap

    def _normalize_symbol(self, symbol: str) -> str:
        """Normalize symbol for TradeStation API.

        Stock symbols are upper-cased. Continuous futures must be requested
        explicitly as ``@ROOT`` (e.g. ``@ES``); a bare label is never rewritten.

        Args:
            symbol: Input symbol

        Returns:
            Normalized symbol for API calls

        Raises:
            ProviderError: If ``symbol`` is a bare label in
                ``AMBIGUOUS_BARE_FUTURES_ROOTS``.
        """
        upper = symbol.upper()
        if upper in self.AMBIGUOUS_BARE_FUTURES_ROOTS:
            raise ProviderError(
                f"TradeStation symbol {upper!r} is refused: bare labels are never rewritten "
                "to continuous futures. TradeStation continuous futures need an explicit "
                f"'@{upper}' and a governance classification. Equity access under this label "
                "is quarantined."
            )
        return upper

    def fetch_bars(
        self,
        symbol: str,
        start: date,
        end: date,
        timeframe: str = "1d",
        sessiontemplate: str = "Default",
    ) -> pl.DataFrame:
        """Fetch OHLCV bar data from TradeStation with automatic pagination.

        Args:
            symbol: Stock symbol (e.g., "AAPL") or futures (e.g., "ESZ24")
            start: Start date (inclusive)
            end: End date (inclusive)
            timeframe: Bar timeframe (default: "1d")
            sessiontemplate: Intraday US equity session template. Valid values are
                ``Default``, ``USEQPre``, ``USEQPost``, ``USEQPreAndPost``, and
                ``USEQ24Hour``.

        Returns:
            DataFrame with columns: timestamp, open, high, low, close, volume

        Raises:
            ProviderError: If API call fails
            RateLimitError: If rate limit is exceeded
        """
        self.validate_timeframe(timeframe)
        valid_session_templates = {
            "Default",
            "USEQPre",
            "USEQPost",
            "USEQPreAndPost",
            "USEQ24Hour",
        }
        if sessiontemplate not in valid_session_templates:
            raise ProviderError(f"invalid TradeStation sessiontemplate: {sessiontemplate}")

        unit, interval = self.TIMEFRAME_MAP[timeframe]
        api_symbol = self._normalize_symbol(symbol)

        all_bars: list[dict[str, Any]] = []
        current_end = datetime.combine(end, datetime.max.time()).replace(tzinfo=UTC)
        start_dt = datetime.combine(start, datetime.min.time()).replace(tzinfo=UTC)

        bars_per_request = self._bars_per_request_for_window(timeframe, start, end)
        while current_end > start_dt:
            # Build params
            params: dict[str, Any] = {
                "unit": unit,
                "interval": str(interval),
                "barsback": str(bars_per_request),
                "lastdate": current_end.strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            if unit == "Minute":
                params["sessiontemplate"] = sessiontemplate

            data = self._make_request_with_backoff(
                "GET", f"/marketdata/barcharts/{api_symbol}", params
            )

            bars = data.get("Bars", [])
            if not bars:
                break

            parsed_bars = [
                (
                    bar,
                    datetime.fromisoformat(bar["TimeStamp"].replace("Z", "+00:00")),
                )
                for bar in bars
            ]
            earliest = min(timestamp for _, timestamp in parsed_bars)
            page_step = timedelta(minutes=1) if timeframe == "1m" else timedelta(seconds=1)
            next_end = earliest - page_step

            # TradeStation can repeat a daily boundary bar whose timestamp is
            # later than the requested lastdate. Stop before appending that
            # page; otherwise current_end never moves and the loop exhausts the
            # provider quota while duplicating the same timestamp.
            if next_end >= current_end:
                logger.warning(
                    "TradeStation pagination made no backward progress; stopping page traversal"
                )
                break

            # Parse and filter bars
            for bar, ts in parsed_bars:
                if ts < start_dt:
                    continue

                all_bars.append(
                    {
                        "timestamp": ts,
                        "open": float(bar["Open"]),
                        "high": float(bar["High"]),
                        "low": float(bar["Low"]),
                        "close": float(bar["Close"]),
                        "volume": float(bar.get("TotalVolume", 0)),
                    }
                )

            # If we've gotten all the data we need, stop
            if earliest <= start_dt:
                break

            # Move to earlier period
            current_end = next_end

        return self.bars_to_dataframe(all_bars)

    def fetch_quote_snapshots(self, symbols: list[str]) -> pl.DataFrame:
        """Fetch snapshot quotes for ``symbols`` (batched, max 100 per request).

        Returns a DataFrame with columns: symbol, last, high, low,
        previous_close. Quotes without a numeric ``Last`` (halted, unknown
        symbol) are skipped — never fabricated.

        Raises:
            ValueError: If ``symbols`` is empty
            ProviderError: If an API call fails
        """
        if not symbols:
            raise ValueError("symbols must be non-empty")
        # Refuse the whole list before any request (token refresh or earlier batch).
        api_symbols = [self._normalize_symbol(s) for s in symbols]
        self._ensure_authenticated()

        rows: list[dict] = []
        batch_size = 100
        for i in range(0, len(api_symbols), batch_size):
            batch = api_symbols[i : i + batch_size]
            data = self._make_request_with_backoff(
                "GET", f"/marketdata/quotes/{','.join(batch)}", {}
            )
            for quote in data.get("Quotes", []):
                last = quote.get("Last")
                if last is None:
                    continue
                try:
                    rows.append(
                        {
                            "symbol": quote["Symbol"],
                            "last": float(last),
                            "high": float(quote["High"]),
                            "low": float(quote["Low"]),
                            "previous_close": float(quote["PreviousClose"]),
                        }
                    )
                except (KeyError, TypeError, ValueError):
                    continue  # partial quote — skip, never fabricate

        schema = {
            "symbol": pl.Utf8,
            "last": pl.Float64,
            "high": pl.Float64,
            "low": pl.Float64,
            "previous_close": pl.Float64,
        }
        return pl.DataFrame(rows, schema=schema)

    def fetch_live_minute_bars(
        self, symbol: str, *, barsback: int, sessions: Literal["regular", "all"] = "regular"
    ) -> pl.DataFrame:
        """The latest ``barsback`` 1-minute bars, always ending now, for a live reader.

        No date parameter exists, and ``barsback`` may not exceed the regular
        minutes from the previous session's open to now: a live reader sees the
        current and previous session and nothing older. With ``sessions="all"``
        the template is the extended key's (pre- and post-market included) and the
        cap counts both sessions' 04:00-20:00 New York minutes. Nothing is written
        to a store and no request is retried, so a rate limit surfaces at once.

        Returns columns ``bar_end`` (TradeStation's own bar-end timestamp, UTC),
        ``open``, ``high``, ``low``, ``close``, ``volume`` (exact strings as sent),
        ``bar_status`` and ``is_realtime``.

        Raises:
            ValueError: ``barsback`` is not positive or exceeds the window.
            RateLimitError: the venue throttled the request.
            ProviderError: the request failed, or a bar lacks a field.
        """
        from liq.data.calendar import (
            all_session_minutes,
            extended_live_window_start,
            trading_sessions_window,
        )
        from liq.data.extended_hours import SESSION_TEMPLATES
        from liq.data.session_clock import regular_session_minutes

        templates = {"regular": "Default", "all": SESSION_TEMPLATES["tradestation_extended"]}
        if sessions not in templates:
            raise ValueError(f"sessions must be 'regular' or 'all', got {sessions!r}")
        if barsback <= 0:
            raise ValueError(f"barsback must be positive, got {barsback}")
        now = self._clock().astimezone(UTC).replace(second=0, microsecond=0)
        start, _ = trading_sessions_window(now, 2)
        if sessions == "all":
            opened = extended_live_window_start(now)
            window, scope = len(all_session_minutes(opened, now)), "extended (04:00-20:00 ET)"
        else:
            window, scope = len(regular_session_minutes(start, now)), "regular"
        if barsback > window:
            raise ValueError(
                f"barsback {barsback} exceeds the {window} minutes of the current and "
                f"previous {scope} session; a live read reaches no further back"
            )
        data = self._make_request(
            "GET",
            f"/marketdata/barcharts/{self._normalize_symbol(symbol)}",
            {
                "interval": "1",
                "unit": "Minute",
                "barsback": str(barsback),
                "sessiontemplate": templates[sessions],
            },
        )
        rows = []
        for bar in data.get("Bars", []):
            try:
                rows.append(
                    {
                        "bar_end": datetime.fromisoformat(bar["TimeStamp"]).astimezone(UTC),
                        "open": str(bar["Open"]),
                        "high": str(bar["High"]),
                        "low": str(bar["Low"]),
                        "close": str(bar["Close"]),
                        "volume": str(bar["TotalVolume"]),
                        "bar_status": str(bar["BarStatus"]),
                        "is_realtime": bool(bar["IsRealtime"]),
                    }
                )
            except KeyError as missing:
                raise ProviderError(f"a live bar for {symbol} lacks {missing}") from None
        schema = {
            "bar_end": pl.Datetime("us", "UTC"),
            "open": pl.Utf8,
            "high": pl.Utf8,
            "low": pl.Utf8,
            "close": pl.Utf8,
            "volume": pl.Utf8,
            "bar_status": pl.Utf8,
            "is_realtime": pl.Boolean,
        }
        return pl.DataFrame(rows, schema=schema)

    def fetch_live_quote(self, symbol: str) -> dict[str, Any]:
        """The current two-sided quote: bid, ask, last, trade time, halt and delay flags.

        Prices are the exact strings sent. ``is_halted`` and ``is_delayed`` are
        ``None`` when the venue omits them, never assumed false. Nothing is
        written to a store and no request is retried.

        Raises:
            RateLimitError: the venue throttled the request.
            ProviderError: no quote, or a quote missing a side or its trade time.
        """
        data = self._make_request("GET", f"/marketdata/quotes/{self._normalize_symbol(symbol)}")
        quotes = data.get("Quotes") or []
        if not quotes:
            raise ProviderError(f"no quote for {symbol}")
        quote = quotes[0]
        missing = [k for k in ("Bid", "Ask", "Last", "TradeTime") if quote.get(k) in (None, "")]
        if missing:
            raise ProviderError(f"the quote for {symbol} lacks {', '.join(missing)}")
        flags = quote.get("MarketFlags") or {}
        return {
            "symbol": str(quote.get("Symbol", symbol)),
            "bid": str(quote["Bid"]),
            "ask": str(quote["Ask"]),
            "last": str(quote["Last"]),
            "trade_time": datetime.fromisoformat(quote["TradeTime"]).astimezone(UTC),
            "is_halted": flags.get("IsHalted"),
            "is_delayed": flags.get("IsDelayed"),
        }

    def list_instruments(self, asset_class: str | None = None) -> pl.DataFrame:
        """List available instruments from TradeStation.

        Args:
            asset_class: Optional filter: "stocks" or "futures"

        Returns:
            DataFrame with instrument metadata
        """
        # TradeStation doesn't have a comprehensive symbol search endpoint
        # We'll use a search with common patterns
        search_terms = []

        if asset_class == "stocks" or asset_class is None:
            search_terms.append("STOCK")

        if asset_class == "futures" or asset_class is None:
            search_terms.append("FUTURE")

        all_symbols: list[dict[str, Any]] = []

        for search_type in search_terms:
            try:
                # Use symbol suggest endpoint
                params = {"$top": "100", "category": search_type}
                data = self._make_request("GET", "/marketdata/symbols", params)

                symbols = data.get("Symbols", [])
                for sym in symbols:
                    asset_type = sym.get("AssetType", "UNKNOWN")

                    # Filter by asset class if specified
                    if asset_class == "stocks" and asset_type != "STOCK":
                        continue
                    if asset_class == "futures" and asset_type != "FUTURE":
                        continue

                    all_symbols.append(
                        {
                            "symbol": sym.get("Symbol", ""),
                            "name": sym.get("Description", ""),
                            "asset_class": asset_type,
                            "exchange": sym.get("Exchange", ""),
                            "type": asset_type,
                        }
                    )
            except ProviderError:
                # Continue if search fails
                continue

        if not all_symbols:
            return pl.DataFrame(
                schema={
                    "symbol": pl.Utf8,
                    "name": pl.Utf8,
                    "asset_class": pl.Utf8,
                    "exchange": pl.Utf8,
                    "type": pl.Utf8,
                }
            )

        return pl.DataFrame(all_symbols)
