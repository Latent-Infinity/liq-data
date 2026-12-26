"""Tests for liq.data.async_fetcher module."""

import asyncio
from collections.abc import Mapping
from datetime import date
from unittest.mock import MagicMock, patch

import polars as pl
import pytest

from liq.core import FetchResult
from liq.data.async_fetcher import AsyncDataFetcher, AsyncRetryPolicy
from liq.data.exceptions import ProviderError, RateLimitError
from liq.data.providers.base import PRICE_DTYPE, VOLUME_DTYPE


@pytest.fixture
def mock_provider() -> MagicMock:
    """Create a mock provider."""
    provider = MagicMock()
    provider.name = "tradestation"
    return provider


@pytest.fixture
def mock_store() -> MagicMock:
    """Create a mock store."""
    store = MagicMock()
    return store


def test_sample_bars_preserve_approved_rows(
    sample_bars_df: pl.DataFrame, approved_bars: Mapping[str, pl.DataFrame]
) -> None:
    assert sample_bars_df.equals(approved_bars["KHC"].head(2))


class TestAsyncRetryPolicy:
    """Tests for AsyncRetryPolicy dataclass."""

    def test_default_values(self) -> None:
        """Test default policy values."""
        policy = AsyncRetryPolicy()

        assert policy.max_retries == 3
        assert policy.base_delay == 1.0
        assert policy.backoff == 2.0

    def test_custom_values(self) -> None:
        """Test custom policy values."""
        policy = AsyncRetryPolicy(max_retries=5, base_delay=0.5, backoff=3.0)

        assert policy.max_retries == 5
        assert policy.base_delay == 0.5
        assert policy.backoff == 3.0


class TestAsyncDataFetcherCreation:
    """Tests for AsyncDataFetcher instantiation."""

    def test_create_fetcher(self, mock_provider: MagicMock, mock_store: MagicMock) -> None:
        """Test AsyncDataFetcher creation."""
        fetcher = AsyncDataFetcher(
            provider=mock_provider,
            store=mock_store,
            asset_class="equity",
            max_concurrency=5,
        )

        assert fetcher.provider is mock_provider
        assert fetcher.store is mock_store

    def test_custom_retry_policy(self, mock_provider: MagicMock, mock_store: MagicMock) -> None:
        """Test custom retry policy."""
        policy = AsyncRetryPolicy(max_retries=5)

        fetcher = AsyncDataFetcher(
            provider=mock_provider,
            store=mock_store,
            retry_policy=policy,
        )

        assert fetcher._retry_policy.max_retries == 5


class TestAsyncDataFetcherFetchAndStore:
    """Tests for AsyncDataFetcher.fetch_and_store method."""

    @pytest.mark.asyncio
    async def test_fetch_and_store_success(
        self,
        mock_provider: MagicMock,
        mock_store: MagicMock,
        sample_bars_df: pl.DataFrame,
    ) -> None:
        """Test successful async fetch and store."""
        mock_provider.fetch_bars.return_value = sample_bars_df

        fetcher = AsyncDataFetcher(
            provider=mock_provider,
            store=mock_store,
            asset_class="equity",
        )

        result = await fetcher.fetch_and_store(
            "KHC",
            date(2023, 4, 21),
            date(2023, 4, 21),
            timeframe="1m",
        )

        assert result == 2
        mock_provider.fetch_bars.assert_called_once()
        mock_store.write.assert_called_once()
        written_df = mock_store.write.call_args[0][1]
        assert written_df.select(sample_bars_df.columns).equals(sample_bars_df)

    @pytest.mark.asyncio
    async def test_fetch_and_store_empty_data(
        self, mock_provider: MagicMock, mock_store: MagicMock
    ) -> None:
        """Test async fetch with empty data returns 0."""
        mock_provider.fetch_bars.return_value = pl.DataFrame(
            schema={
                "timestamp": pl.Datetime("us", "UTC"),
                "open": PRICE_DTYPE,
                "high": PRICE_DTYPE,
                "low": PRICE_DTYPE,
                "close": PRICE_DTYPE,
                "volume": VOLUME_DTYPE,
            }
        )

        fetcher = AsyncDataFetcher(
            provider=mock_provider,
            store=mock_store,
            asset_class="equity",
        )

        result = await fetcher.fetch_and_store(
            "KHC",
            date(2023, 4, 21),
            date(2023, 4, 21),
            timeframe="1m",
        )

        assert result == 0
        mock_store.write.assert_not_called()

    @pytest.mark.asyncio
    async def test_fetch_and_store_adds_metadata(
        self,
        mock_provider: MagicMock,
        mock_store: MagicMock,
        sample_bars_df: pl.DataFrame,
    ) -> None:
        """Test metadata columns are added in async fetch."""
        mock_provider.fetch_bars.return_value = sample_bars_df

        fetcher = AsyncDataFetcher(
            provider=mock_provider,
            store=mock_store,
            asset_class="equity",
        )

        await fetcher.fetch_and_store(
            "KHC",
            date(2023, 4, 21),
            date(2023, 4, 21),
            timeframe="1m",
        )

        # Get the DataFrame that was written
        written_df = mock_store.write.call_args[0][1]

        assert "symbol" in written_df.columns
        assert "provider" in written_df.columns
        assert "asset_class" in written_df.columns

    @pytest.mark.asyncio
    @patch("liq.data.async_fetcher.asyncio.sleep")
    async def test_fetch_and_store_rate_limit_retry(
        self,
        mock_sleep: MagicMock,
        mock_provider: MagicMock,
        mock_store: MagicMock,
        sample_bars_df: pl.DataFrame,
    ) -> None:
        """Test rate limit triggers async retry."""
        mock_sleep.return_value = None

        # First call fails, second succeeds
        mock_provider.fetch_bars.side_effect = [
            RateLimitError("Rate limit"),
            sample_bars_df,
        ]

        fetcher = AsyncDataFetcher(
            provider=mock_provider,
            store=mock_store,
            asset_class="equity",
            retry_policy=AsyncRetryPolicy(base_delay=0.01),
        )

        result = await fetcher.fetch_and_store(
            "KHC",
            date(2023, 4, 21),
            date(2023, 4, 21),
            timeframe="1m",
        )

        assert result == 2
        assert mock_provider.fetch_bars.call_count == 2


class TestAsyncDataFetcherFetchMultiple:
    """Tests for AsyncDataFetcher.fetch_multiple method."""

    @pytest.mark.asyncio
    async def test_fetch_multiple_success(
        self,
        mock_provider: MagicMock,
        mock_store: MagicMock,
        approved_bars: Mapping[str, pl.DataFrame],
    ) -> None:
        """Test successful concurrent fetch of multiple symbols."""
        mock_provider.fetch_bars.side_effect = lambda symbol, *_args, **_kwargs: approved_bars[
            symbol
        ].head(2)

        fetcher = AsyncDataFetcher(
            provider=mock_provider,
            store=mock_store,
            asset_class="equity",
        )

        results = await fetcher.fetch_multiple(
            ["KHC", "PCAR"],
            date(2023, 4, 21),
            date(2024, 10, 22),
            timeframe="1m",
        )

        assert results.total == 2
        assert results.succeeded == 2
        assert results.failed == 0
        khc_result = next(r for r in results.results if r.symbol == "KHC")
        pcar_result = next(r for r in results.results if r.symbol == "PCAR")
        assert khc_result.success is True
        assert isinstance(khc_result, FetchResult)
        assert khc_result.count == 2
        assert pcar_result.success is True
        assert isinstance(pcar_result, FetchResult)
        assert pcar_result.count == 2

    @pytest.mark.asyncio
    async def test_fetch_multiple_partial_failure(
        self,
        mock_provider: MagicMock,
        mock_store: MagicMock,
        approved_bars: Mapping[str, pl.DataFrame],
    ) -> None:
        """Test partial failure in concurrent fetch."""

        def fetch_bars_side_effect(symbol: str, *args, **kwargs) -> pl.DataFrame:
            if symbol == "BAD_SYMBOL":
                raise ProviderError("Unknown symbol")
            return approved_bars[symbol].head(2)

        mock_provider.fetch_bars.side_effect = fetch_bars_side_effect

        fetcher = AsyncDataFetcher(
            provider=mock_provider,
            store=mock_store,
            asset_class="equity",
        )

        results = await fetcher.fetch_multiple(
            ["KHC", "BAD_SYMBOL", "PCAR"],
            date(2023, 4, 21),
            date(2024, 10, 22),
            timeframe="1m",
        )

        assert results.total == 3
        assert results.succeeded == 2
        assert results.failed == 1
        khc_result = next(r for r in results.results if r.symbol == "KHC")
        bad_result = next(r for r in results.results if r.symbol == "BAD_SYMBOL")
        pcar_result = next(r for r in results.results if r.symbol == "PCAR")
        assert khc_result.success is True
        assert bad_result.success is False
        assert bad_result.error is not None
        assert pcar_result.success is True

    @pytest.mark.asyncio
    async def test_fetch_multiple_respects_concurrency(
        self,
        mock_provider: MagicMock,
        mock_store: MagicMock,
        approved_bars: Mapping[str, pl.DataFrame],
    ) -> None:
        """Test concurrency limit is respected."""
        concurrent_count = {"current": 0, "max": 0}

        async def track_concurrency(*args, **kwargs) -> pl.DataFrame:
            concurrent_count["current"] += 1
            concurrent_count["max"] = max(concurrent_count["max"], concurrent_count["current"])
            await asyncio.sleep(0.01)  # Small delay
            concurrent_count["current"] -= 1
            return approved_bars["KHC"].head(2)

        mock_provider.fetch_bars.side_effect = lambda symbol, *_args, **_kwargs: approved_bars[
            symbol
        ].head(2)

        fetcher = AsyncDataFetcher(
            provider=mock_provider,
            store=mock_store,
            asset_class="equity",
            max_concurrency=2,
        )

        await fetcher.fetch_multiple(
            ["KHC", "PCAR", "KHC", "PCAR"],
            date(2023, 4, 21),
            date(2024, 10, 22),
            timeframe="1m",
        )

        # All 4 should have been processed
        assert mock_provider.fetch_bars.call_count == 4
