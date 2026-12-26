"""Tests for liq.data.fetcher module."""

from collections.abc import Mapping
from datetime import date
from unittest.mock import MagicMock, patch

import polars as pl
import pytest

from liq.core import FetchResult
from liq.data.exceptions import DataQualityError, ProviderError, RateLimitError
from liq.data.fetcher import DataFetcher
from liq.data.providers.base import PRICE_DTYPE, VOLUME_DTYPE
from liq.store import key_builder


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


def test_provider_rows_preserve_approved_rows(
    sample_bars_data: list[dict], approved_bars: Mapping[str, pl.DataFrame]
) -> None:
    assert pl.DataFrame(sample_bars_data).equals(approved_bars["KHC"])


class TestDataFetcherCreation:
    """Tests for DataFetcher instantiation."""

    def test_create_fetcher(self, mock_provider: MagicMock, mock_store: MagicMock) -> None:
        """Test DataFetcher creation."""
        fetcher = DataFetcher(
            provider=mock_provider,
            store=mock_store,
            asset_class="equity",
        )

        assert fetcher.provider is mock_provider
        assert fetcher.store is mock_store

    def test_default_asset_class(self, mock_provider: MagicMock, mock_store: MagicMock) -> None:
        """Test default asset_class is forex."""
        fetcher = DataFetcher(provider=mock_provider, store=mock_store)

        # Access private attribute to verify
        assert fetcher._asset_class == "forex"


class TestDataFetcherFetchAndStore:
    """Tests for DataFetcher.fetch_and_store method."""

    def test_fetch_and_store_success(
        self,
        mock_provider: MagicMock,
        mock_store: MagicMock,
        sample_bars_df: pl.DataFrame,
    ) -> None:
        """Test successful fetch and store."""
        mock_provider.fetch_bars.return_value = sample_bars_df

        fetcher = DataFetcher(
            provider=mock_provider,
            store=mock_store,
            asset_class="equity",
        )

        result = fetcher.fetch_and_store(
            "KHC",
            date(2023, 4, 21),
            date(2023, 4, 21),
            timeframe="1m",
        )

        assert result == 2
        mock_provider.fetch_bars.assert_called_once_with(
            "KHC", date(2023, 4, 21), date(2023, 4, 21), timeframe="1m"
        )
        mock_store.write.assert_called_once()
        written_df = mock_store.write.call_args[0][1]
        assert written_df.select(sample_bars_df.columns).equals(sample_bars_df)

        # Verify storage key format
        call_args = mock_store.write.call_args
        assert call_args[0][0] == f"tradestation/{key_builder.bars('KHC', '1m')}"
        assert call_args[1]["mode"] == "append"

    def test_fetch_and_store_empty_data(
        self, mock_provider: MagicMock, mock_store: MagicMock
    ) -> None:
        """Test fetch with empty data returns 0."""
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

        fetcher = DataFetcher(
            provider=mock_provider,
            store=mock_store,
            asset_class="equity",
        )

        result = fetcher.fetch_and_store(
            "KHC",
            date(2023, 4, 21),
            date(2023, 4, 21),
            timeframe="1m",
        )

        assert result == 0
        mock_store.write.assert_not_called()

    def test_fetch_and_store_adds_metadata(
        self,
        mock_provider: MagicMock,
        mock_store: MagicMock,
        sample_bars_df: pl.DataFrame,
    ) -> None:
        """Test metadata columns are added."""
        mock_provider.fetch_bars.return_value = sample_bars_df

        fetcher = DataFetcher(
            provider=mock_provider,
            store=mock_store,
            asset_class="equity",
        )

        fetcher.fetch_and_store(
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
        assert written_df["symbol"][0] == "KHC"
        assert written_df["provider"][0] == "tradestation"
        assert written_df["asset_class"][0] == "equity"

    def test_fetch_and_store_normalizes_timezone(
        self,
        mock_provider: MagicMock,
        mock_store: MagicMock,
        sample_bars_df: pl.DataFrame,
    ) -> None:
        """Ensure timestamps are UTC tz-aware."""
        # make timestamps naive
        naive_df = sample_bars_df.with_columns(pl.col("timestamp").dt.replace_time_zone(None))
        mock_provider.fetch_bars.return_value = naive_df

        fetcher = DataFetcher(
            provider=mock_provider,
            store=mock_store,
            asset_class="equity",
        )

        fetcher.fetch_and_store(
            "KHC",
            date(2023, 4, 21),
            date(2023, 4, 21),
            timeframe="1m",
        )

        written_df = mock_store.write.call_args[0][1]
        assert str(written_df.schema["timestamp"].time_unit) == "us"
        assert written_df.schema["timestamp"].time_zone == "UTC"
        assert written_df.select(sample_bars_df.columns).equals(sample_bars_df)

    def test_fetch_and_store_validation_error(
        self, mock_provider: MagicMock, mock_store: MagicMock, sample_bars_df: pl.DataFrame
    ) -> None:
        """Invalid OHLC should raise DataQualityError."""
        bad_df = sample_bars_df.with_columns(pl.lit(-1).alias("volume"))
        mock_provider.fetch_bars.return_value = bad_df

        fetcher = DataFetcher(
            provider=mock_provider,
            store=mock_store,
            asset_class="equity",
        )

        with pytest.raises(DataQualityError):
            fetcher.fetch_and_store(
                "KHC",
                date(2023, 4, 21),
                date(2023, 4, 21),
                timeframe="1m",
            )

    def test_fetch_and_store_provider_error(
        self, mock_provider: MagicMock, mock_store: MagicMock
    ) -> None:
        """Test provider error is propagated."""
        mock_provider.fetch_bars.side_effect = ProviderError("API error")

        fetcher = DataFetcher(
            provider=mock_provider,
            store=mock_store,
            asset_class="equity",
        )

        with pytest.raises(ProviderError, match="API error"):
            fetcher.fetch_and_store(
                "KHC",
                date(2023, 4, 21),
                date(2023, 4, 21),
                timeframe="1m",
            )

    @patch("liq.data.retry.time.sleep")  # Patch sleep to speed up test
    def test_fetch_and_store_rate_limit_retry(
        self,
        mock_sleep: MagicMock,
        mock_provider: MagicMock,
        mock_store: MagicMock,
        sample_bars_df: pl.DataFrame,
    ) -> None:
        """Test rate limit triggers retry."""
        # First call fails, second succeeds
        mock_provider.fetch_bars.side_effect = [
            RateLimitError("Rate limit"),
            sample_bars_df,
        ]

        fetcher = DataFetcher(
            provider=mock_provider,
            store=mock_store,
            asset_class="equity",
        )

        result = fetcher.fetch_and_store(
            "KHC",
            date(2023, 4, 21),
            date(2023, 4, 21),
            timeframe="1m",
        )

        assert result == 2
        assert mock_provider.fetch_bars.call_count == 2


class TestDataFetcherFetchMultiple:
    """Tests for DataFetcher.fetch_multiple method."""

    def test_fetch_multiple_success(
        self,
        mock_provider: MagicMock,
        mock_store: MagicMock,
        approved_bars: Mapping[str, pl.DataFrame],
    ) -> None:
        """Test successful fetch of multiple symbols."""
        mock_provider.fetch_bars.side_effect = lambda symbol, *_args, **_kwargs: approved_bars[
            symbol
        ].head(2)

        fetcher = DataFetcher(
            provider=mock_provider,
            store=mock_store,
            asset_class="equity",
        )

        results = fetcher.fetch_multiple(
            ["KHC", "PCAR"],
            date(2023, 4, 21),
            date(2024, 10, 22),
            timeframe="1m",
        )

        assert results.total == 2
        assert results.succeeded == 2
        assert results.failed == 0
        # Results are FetchResult dataclasses
        khc_result = next(r for r in results.results if r.symbol == "KHC")
        pcar_result = next(r for r in results.results if r.symbol == "PCAR")
        assert khc_result.success is True
        assert isinstance(khc_result, FetchResult)
        assert khc_result.count == 2
        assert pcar_result.success is True
        assert isinstance(pcar_result, FetchResult)
        assert pcar_result.count == 2

    def test_fetch_multiple_partial_failure(
        self,
        mock_provider: MagicMock,
        mock_store: MagicMock,
        approved_bars: Mapping[str, pl.DataFrame],
    ) -> None:
        """Test partial failure in multiple fetch."""

        def fetch_bars_side_effect(symbol: str, *args, **kwargs) -> pl.DataFrame:
            if symbol == "BAD_SYMBOL":
                raise ProviderError("Unknown symbol")
            return approved_bars[symbol].head(2)

        mock_provider.fetch_bars.side_effect = fetch_bars_side_effect

        fetcher = DataFetcher(
            provider=mock_provider,
            store=mock_store,
            asset_class="equity",
        )

        results = fetcher.fetch_multiple(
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

    def test_fetch_multiple_empty_list(
        self, mock_provider: MagicMock, mock_store: MagicMock
    ) -> None:
        """Test empty symbol list returns empty BatchResult."""
        fetcher = DataFetcher(
            provider=mock_provider,
            store=mock_store,
            asset_class="equity",
        )

        results = fetcher.fetch_multiple(
            [],
            date(2023, 4, 21),
            date(2024, 10, 22),
            timeframe="1m",
        )

        assert results.total == 0
        assert results.succeeded == 0
        assert results.failed == 0
        assert results.results == []
        mock_provider.fetch_bars.assert_not_called()
