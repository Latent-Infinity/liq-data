"""Settings management for liq-data providers.

This module provides centralized configuration management using pydantic-settings,
automatically loading values from environment variables and .env files.

Design Principles:
    - SRP: Only handles settings/configuration
    - DIP: Providers depend on settings abstraction, not env vars directly
    - KISS: Simple pydantic models with sensible defaults
    - DRY: All data access goes through liq-store (single storage abstraction)

Example:
    from liq.data.settings import get_settings, create_oanda_provider, get_store

    # Get settings (auto-loads from .env)
    settings = get_settings()

    # Create provider from settings
    provider = create_oanda_provider()

    # Get the ParquetStore instance for data access
    store = get_store()
    df = store.read("oanda/EUR_USD/bars/1m")

    # Or access settings directly
    print(settings.oanda_api_key)
"""

import logging
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from liq.store import key_builder
from liq.store.parquet import ParquetStore


def _find_data_root() -> Path:
    """Get the data root directory from environment or default.

    Priority:
    1. DATA_ROOT environment variable (if set)
    2. Default: './data'

    Returns:
        Path to data root directory
    """
    import os

    # Check DATA_ROOT environment variable
    env_root = os.environ.get("DATA_ROOT")
    if env_root:
        return Path(env_root)

    # Default to ./data
    return Path("./data")


if TYPE_CHECKING:
    from liq.data.providers.alpaca import AlpacaProvider
    from liq.data.providers.binance import BinanceProvider
    from liq.data.providers.coinbase import CoinbaseProvider
    from liq.data.providers.coinbase_derivatives import CoinbaseDerivativesProvider
    from liq.data.providers.databento import DatabentoProvider
    from liq.data.providers.finra_short_interest import FINRAShortInterestProvider
    from liq.data.providers.fred import FREDProvider
    from liq.data.providers.oanda import OandaProvider
    from liq.data.providers.polygon import PolygonProvider
    from liq.data.providers.sec_edgar import SECEdgarProvider
    from liq.data.providers.tradestation import TradeStationProvider


class LiqDataSettings(BaseSettings):
    """Settings for liq-data providers and storage.

    Settings are loaded from environment variables and .env files.
    Environment variable names match the field names in uppercase
    (e.g., oanda_api_key -> OANDA_API_KEY).
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",  # Ignore extra env vars
    )

    # FRED settings (Federal Reserve Economic Data)
    fred_api_key: str | None = Field(default=None, description="FRED API key")

    # SEC EDGAR settings (free; fair-use policy requires a contact User-Agent)
    sec_edgar_user_agent: str | None = Field(
        default=None,
        description="Contact User-Agent for SEC EDGAR requests, e.g. 'name email@example.com'",
    )

    # FINRA short interest settings (free CDN; fair-use etiquette wants a contact User-Agent)
    finra_short_interest_user_agent: str | None = Field(
        default=None,
        description="Contact User-Agent for FINRA short-interest requests, e.g. 'name email@example.com'",
    )

    # OANDA settings
    oanda_api_key: str | None = Field(default=None, description="OANDA API key")
    oanda_account_id: str | None = Field(default=None, description="OANDA account ID")
    oanda_environment: str = Field(
        default="practice", description="OANDA environment: 'practice' or 'live'"
    )

    # Binance settings
    binance_api_key: str | None = Field(
        default=None, description="Binance API key (optional for public data)"
    )
    binance_api_secret: str | None = Field(
        default=None, description="Binance API secret (optional for public data)"
    )
    binance_use_us: bool = Field(default=False, description="Use Binance.US instead of Binance.com")

    # TradeStation settings (OAuth2)
    tradestation_client_id: str | None = Field(
        default=None, description="TradeStation OAuth2 client ID"
    )
    tradestation_client_secret: str | None = Field(
        default=None, description="TradeStation OAuth2 client secret"
    )
    tradestation_refresh_token: str | None = Field(
        default=None, description="TradeStation OAuth2 refresh token"
    )
    tradestation_redirect_uri: str | None = Field(
        default=None, description="TradeStation OAuth2 redirect URI for auth code flow"
    )
    tradestation_scopes: str = Field(
        default="openid profile offline_access MarketData ReadAccount Trade",
        description="TradeStation OAuth2 scopes for auth code flow",
    )
    tradestation_persist_refresh_token: bool = Field(
        default=True,
        description="Persist rotated TradeStation refresh tokens back to .env",
    )

    # Coinbase settings
    coinbase_api_key: str | None = Field(default=None, description="Coinbase Exchange API key")
    coinbase_api_secret: str | None = Field(
        default=None, description="Coinbase Exchange API secret (base64 encoded)"
    )
    coinbase_passphrase: str | None = Field(
        default=None, description="Coinbase Exchange API passphrase"
    )

    # Coinbase Derivatives Exchange settings (separate DCC credentials)
    coinbase_derivatives_api_key: str | None = Field(
        default=None, description="Coinbase Derivatives Exchange API key"
    )
    coinbase_derivatives_api_secret: str | None = Field(
        default=None, description="Coinbase Derivatives Exchange secret (base64 encoded)"
    )
    coinbase_derivatives_passphrase: str | None = Field(
        default=None, description="Coinbase Derivatives Exchange API passphrase"
    )

    # Polygon settings
    polygon_api_key: str | None = Field(default=None, description="Polygon.io API key")

    # Alpaca settings
    alpaca_api_key: str | None = Field(default=None, description="Alpaca API key")
    alpaca_api_secret: str | None = Field(default=None, description="Alpaca API secret")

    # Databento settings
    databento_api_key: str | None = Field(default=None, description="Databento API key")

    # Storage settings
    data_root: Path = Field(
        default_factory=_find_data_root, description="Root directory for data storage"
    )

    @field_validator("data_root", mode="after")
    @classmethod
    def resolve_data_root(cls, v: Path) -> Path:
        """Resolve data_root to absolute path."""
        return v.resolve()

    # Logging settings
    log_level: str = Field(default="INFO", description="Logging level")
    log_format: str = Field(
        default="json", description="Log format: 'json' or 'console' for human-readable"
    )
    log_file: Path | None = Field(
        default=None, description="Log file path (optional, logs to console if not set)"
    )


@lru_cache
def get_settings() -> LiqDataSettings:
    """Get cached settings instance.

    Settings are loaded once and cached for subsequent calls.
    Use get_settings.cache_clear() to reload.

    Returns:
        LiqDataSettings instance with values from env/.env file
    """
    return LiqDataSettings()


def create_oanda_provider(settings: LiqDataSettings | None = None) -> "OandaProvider":
    """Create an OANDA provider from settings.

    Args:
        settings: Optional settings instance (uses get_settings() if not provided)

    Returns:
        Configured OandaProvider instance

    Raises:
        ValueError: If required OANDA credentials are not configured
    """
    from liq.data.providers.oanda import OandaProvider

    if settings is None:
        settings = get_settings()

    if not settings.oanda_api_key:
        raise ValueError(
            "OANDA_API_KEY not configured. Set it in .env file or as environment variable."
        )

    if not settings.oanda_account_id:
        raise ValueError(
            "OANDA_ACCOUNT_ID not configured. Set it in .env file or as environment variable."
        )

    return OandaProvider(
        api_key=settings.oanda_api_key,
        account_id=settings.oanda_account_id,
        environment=settings.oanda_environment,
    )


def create_binance_provider(settings: LiqDataSettings | None = None) -> "BinanceProvider":
    """Create a Binance provider from settings.

    Args:
        settings: Optional settings instance (uses get_settings() if not provided)

    Returns:
        Configured BinanceProvider instance

    Note:
        Binance public market data API doesn't require authentication.
        API keys are only needed for trading/account endpoints.
    """
    from liq.data.providers.binance import BinanceProvider

    if settings is None:
        settings = get_settings()

    return BinanceProvider(
        api_key=settings.binance_api_key,
        api_secret=settings.binance_api_secret,
        use_us=settings.binance_use_us,
    )


def create_tradestation_provider(
    settings: LiqDataSettings | None = None,
) -> "TradeStationProvider":
    """Create a TradeStation provider from settings.

    Args:
        settings: Optional settings instance (uses get_settings() if not provided)

    Returns:
        Configured TradeStationProvider instance

    Raises:
        ValueError: If required TradeStation credentials are not configured
    """
    from liq.data.providers.tradestation import TradeStationProvider

    if settings is None:
        settings = get_settings()

    if not settings.tradestation_client_id:
        raise ValueError(
            "TRADESTATION_CLIENT_ID not configured. Set it in .env file or as environment variable."
        )

    if not settings.tradestation_client_secret:
        raise ValueError(
            "TRADESTATION_CLIENT_SECRET not configured. "
            "Set it in .env file or as environment variable."
        )

    if not settings.tradestation_refresh_token:
        raise ValueError(
            "TRADESTATION_REFRESH_TOKEN not configured. "
            "Set it in .env file or as environment variable."
        )

    return TradeStationProvider(
        client_id=settings.tradestation_client_id,
        client_secret=settings.tradestation_client_secret,
        refresh_token=settings.tradestation_refresh_token,
    )


def create_coinbase_provider(
    settings: LiqDataSettings | None = None,
) -> "CoinbaseProvider":
    """Create a Coinbase provider from settings.

    Args:
        settings: Optional settings instance (uses get_settings() if not provided)

    Returns:
        Configured CoinbaseProvider instance

    Raises:
        ValueError: If required Coinbase credentials are not configured
    """
    from liq.data.providers.coinbase import CoinbaseProvider

    if settings is None:
        settings = get_settings()

    if not settings.coinbase_api_key:
        raise ValueError(
            "COINBASE_API_KEY not configured. Set it in .env file or as environment variable."
        )

    if not settings.coinbase_api_secret:
        raise ValueError(
            "COINBASE_API_SECRET not configured. Set it in .env file or as environment variable."
        )

    if not settings.coinbase_passphrase:
        raise ValueError(
            "COINBASE_PASSPHRASE not configured. Set it in .env file or as environment variable."
        )

    return CoinbaseProvider(
        api_key=settings.coinbase_api_key,
        api_secret=settings.coinbase_api_secret,
        passphrase=settings.coinbase_passphrase,
    )


def create_coinbase_derivatives_provider(
    settings: LiqDataSettings | None = None,
) -> "CoinbaseDerivativesProvider":
    """Create the read-only CDE metadata provider from separate DCC settings."""
    from liq.data.providers.coinbase_derivatives import CoinbaseDerivativesProvider

    if settings is None:
        settings = get_settings()

    if not settings.coinbase_derivatives_api_key:
        raise ValueError("COINBASE_DERIVATIVES_API_KEY not configured. Set a DCC API key in .env.")
    if not settings.coinbase_derivatives_api_secret:
        raise ValueError(
            "COINBASE_DERIVATIVES_API_SECRET not configured. Set the DCC secret in .env."
        )
    if not settings.coinbase_derivatives_passphrase:
        raise ValueError(
            "COINBASE_DERIVATIVES_PASSPHRASE not configured. Set the DCC passphrase in .env."
        )

    return CoinbaseDerivativesProvider(
        api_key=settings.coinbase_derivatives_api_key,
        api_secret=settings.coinbase_derivatives_api_secret,
        passphrase=settings.coinbase_derivatives_passphrase,
    )


def create_polygon_provider(
    settings: LiqDataSettings | None = None,
) -> "PolygonProvider":
    """Create a Polygon provider from settings.

    Args:
        settings: Optional settings instance (uses get_settings() if not provided)

    Returns:
        Configured PolygonProvider instance

    Raises:
        ValueError: If required Polygon credentials are not configured
    """
    from liq.data.providers.polygon import PolygonProvider

    if settings is None:
        settings = get_settings()

    if not settings.polygon_api_key:
        raise ValueError(
            "POLYGON_API_KEY not configured. Set it in .env file or as environment variable."
        )

    return PolygonProvider(
        api_key=settings.polygon_api_key,
    )


def create_alpaca_provider(
    settings: LiqDataSettings | None = None,
) -> "AlpacaProvider":
    """Create an Alpaca provider from settings.

    Args:
        settings: Optional settings instance (uses get_settings() if not provided)

    Returns:
        Configured AlpacaProvider instance

    Raises:
        ValueError: If required Alpaca credentials are not configured
    """
    from liq.data.providers.alpaca import AlpacaProvider

    if settings is None:
        settings = get_settings()

    if not settings.alpaca_api_key:
        raise ValueError(
            "ALPACA_API_KEY not configured. Set it in .env file or as environment variable."
        )

    if not settings.alpaca_api_secret:
        raise ValueError(
            "ALPACA_API_SECRET not configured. Set it in .env file or as environment variable."
        )

    return AlpacaProvider(
        api_key=settings.alpaca_api_key,
        api_secret=settings.alpaca_api_secret,
    )


def create_fred_provider(settings: LiqDataSettings | None = None) -> "FREDProvider":
    """Create a FRED provider from settings.

    Args:
        settings: Optional settings instance (uses get_settings() if not provided)

    Returns:
        Configured FREDProvider instance

    Raises:
        ValueError: If FRED_API_KEY is not configured.
    """
    from liq.data.providers.fred import FREDProvider

    if settings is None:
        settings = get_settings()

    if not settings.fred_api_key:
        raise ValueError(
            "FRED_API_KEY not configured. Set it in .env file or as environment "
            "variable (free key from https://fred.stlouisfed.org/docs/api/api_key.html)."
        )

    return FREDProvider(api_key=settings.fred_api_key)


def create_sec_edgar_provider(settings: LiqDataSettings | None = None) -> "SECEdgarProvider":
    """Create a SEC EDGAR provider from settings.

    Args:
        settings: Optional settings instance (uses get_settings() if not provided)

    Returns:
        Configured SECEdgarProvider instance

    Raises:
        ValueError: If SEC_EDGAR_USER_AGENT is not configured.
    """
    from liq.data.providers.sec_edgar import SECEdgarProvider

    if settings is None:
        settings = get_settings()

    if not settings.sec_edgar_user_agent:
        raise ValueError(
            "SEC_EDGAR_USER_AGENT not configured. SEC fair-use policy requires a "
            "contact User-Agent, e.g. 'name email@example.com'. Set it in .env or "
            "as an environment variable."
        )

    return SECEdgarProvider(user_agent=settings.sec_edgar_user_agent)


def create_finra_short_interest_provider(
    settings: LiqDataSettings | None = None,
) -> "FINRAShortInterestProvider":
    """Create a FINRA short-interest provider from settings.

    Raises:
        ValueError: If FINRA_SHORT_INTEREST_USER_AGENT is not configured.
    """
    from liq.data.providers.finra_short_interest import FINRAShortInterestProvider

    if settings is None:
        settings = get_settings()

    if not settings.finra_short_interest_user_agent:
        raise ValueError(
            "FINRA_SHORT_INTEREST_USER_AGENT not configured. FINRA fair-use etiquette wants a "
            "contact User-Agent, e.g. 'name email@example.com'. Set it in .env or as an "
            "environment variable."
        )

    return FINRAShortInterestProvider(user_agent=settings.finra_short_interest_user_agent)


def create_databento_provider(
    settings: LiqDataSettings | None = None,
) -> "DatabentoProvider":
    """Create a Databento provider from settings.

    Minute-bar acquisition for US equities via ``EQUS.MINI`` /
    ``EQUS.SUMMARY``. The provider routes to
    ``databento.Historical.timeseries.get_range`` for date ranges below
    ``DATABENTO_BATCH_THRESHOLD_DAYS`` and to the batch download API
    above (see ``providers/databento.py``).

    Args:
        settings: Optional settings instance (uses ``get_settings()`` if
            not provided).

    Returns:
        Configured ``DatabentoProvider`` instance.

    Raises:
        ValueError: If ``DATABENTO_API_KEY`` is not configured.
    """
    from liq.data.providers.databento import DatabentoProvider

    if settings is None:
        settings = get_settings()

    if not settings.databento_api_key:
        raise ValueError(
            "DATABENTO_API_KEY not configured. Set it in .env file or as "
            "environment variable (key from https://databento.com/)."
        )

    return DatabentoProvider(api_key=settings.databento_api_key)


@lru_cache
def get_store() -> ParquetStore:
    """Get the ParquetStore instance for data access.

    This is the canonical way to access data storage in liq-data.
    All data operations should go through this store.

    Returns:
        ParquetStore instance configured with data_root

    Example:
        >>> store = get_store()
        >>> df = store.read("oanda/EUR_USD/1m")
    """
    settings = get_settings()
    return ParquetStore(str(settings.data_root))


def persist_env_value(key: str, value: str, env_path: Path | None = None) -> None:
    """Persist a key=value pair to the .env file, updating if it exists."""
    path = env_path or Path(".env")
    logger = logging.getLogger(__name__)

    try:
        lines = []
        found = False
        if path.exists():
            raw = path.read_text(encoding="utf-8").splitlines()
            for line in raw:
                if line.startswith(f"{key}="):
                    lines.append(f"{key}={value}")
                    found = True
                else:
                    lines.append(line)
        if not found:
            if lines and lines[-1].strip() != "":
                lines.append("")
            lines.append(f"{key}={value}")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except OSError as exc:
        logger.warning("Failed to persist %s to %s: %s", key, path, exc)


def get_storage_key(provider: str, symbol: str, timeframe: str) -> str:
    """Get the storage key for a data series.

    Args:
        provider: Provider name (e.g., "oanda", "binance")
        symbol: Symbol name (e.g., "EUR_USD", "BTC_USDT")
        timeframe: Timeframe (e.g., "1m", "1h", "1d")

    Returns:
        Storage key string (e.g., "oanda/EUR_USD/bars/1m")

    Example:
        >>> key = get_storage_key("oanda", "EUR_USD", "1m")
        >>> key
        'oanda/EUR_USD/bars/1m'
    """
    return f"{provider}/{key_builder.bars(symbol, timeframe)}"


def load_symbol_data(
    provider: str,
    symbol: str,
    timeframe: str,
    start: date | None = None,
    end: date | None = None,
) -> pl.DataFrame:
    """Load data for a symbol from the data store.

    Reads through ``DataService.load`` as a declared ``dev_smoke`` read (arm
    ``load_symbol_data``), so it passes the lockbox guard and leaves a usage-log
    entry. Research reads call ``DataService.load`` with their own purpose.

    Args:
        provider: Provider name (e.g., "oanda", "binance")
        symbol: Symbol name (e.g., "EUR_USD", "BTC_USDT")
        timeframe: Timeframe (e.g., "1m", "1h", "1d")
        start: Optional start date filter (inclusive)
        end: Optional end date filter (inclusive)

    Returns:
        DataFrame with OHLCV data

    Raises:
        FileNotFoundError: If data doesn't exist

    Example:
        >>> df = load_symbol_data("oanda", "EUR_USD", "1m")
        >>> len(df)
        7690495
        >>> df = load_symbol_data("binance", "BTC_USDT", "1m", start=date(2024, 1, 1))
        >>> df["timestamp"].min()
        datetime.datetime(2024, 1, 1, 0, 0, tzinfo=datetime.timezone.utc)
    """
    from liq.data.service import DataService

    settings = get_settings()
    ds = DataService(settings=settings, data_root=settings.data_root)
    if not ds.store.exists(get_storage_key(provider, symbol, timeframe)):
        raise FileNotFoundError(
            f"Data not found for {provider}/{symbol}/{timeframe}. "
            f"Run: liq-data fetch {provider} {symbol} --timeframe {timeframe}"
        )
    # Callers declare nothing, so the read is a logged dev_smoke read, never research.
    return ds.load(
        provider,
        symbol,
        timeframe,
        start=start,
        end=end,
        purpose="dev_smoke",
        arm_id="load_symbol_data",
    )


def list_available_data() -> list[dict[str, str]]:
    """List all available data in the data store.

    Uses liq-store for data discovery.

    Returns:
        List of dicts with provider, symbol, timeframe info

    Example:
        >>> data = list_available_data()
        >>> data[0]
        {'provider': 'oanda', 'symbol': 'EUR_USD', 'timeframe': '1m'}
    """
    store = get_store()
    keys = store.list_keys()

    result = []
    for key in keys:
        parts = key.split("/")
        if len(parts) >= 4 and parts[2] == "bars":
            result.append(
                {
                    "provider": parts[0],
                    "symbol": parts[1],
                    "timeframe": parts[3],
                }
            )
        elif len(parts) >= 3:
            result.append(
                {
                    "provider": parts[0],
                    "symbol": parts[1],
                    "timeframe": parts[2],
                }
            )

    return result
