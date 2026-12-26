"""Common utilities for CLI commands.

This module provides shared functionality used across CLI commands including
date parsing, provider factory, and Rich console setup.
"""

from datetime import date, datetime
from typing import TYPE_CHECKING, Annotated, cast

import polars as pl
import typer
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from liq.data.exceptions import DataError
from liq.data.protocols import MarketDataProvider
from liq.data.settings import (
    create_alpaca_provider,
    create_binance_provider,
    create_coinbase_provider,
    create_oanda_provider,
    create_polygon_provider,
    create_tradestation_provider,
)
from liq.store import key_builder

if TYPE_CHECKING:
    from liq.data.service import DataService

# Shared console instance
console = Console()

#: The inspection tools (info, stats, validate, audit, compare, qa) are
#: diagnostics, not research: they read through DataService declaring
#: ``dev_smoke``, which the lockbox usage log records and which is never research
#: evidence. They read whole stored series, so a research purpose is refused for
#: want of bounds rather than given invented ones.
DIAGNOSTIC_PURPOSE = "dev_smoke"


def read_end(timeframe: str) -> date | None:
    """Upper bound for an inspection read of ``timeframe``.

    An unbounded ``DataService.load`` of a non-1m key rebuilds and overwrites
    that key when the 1m series is fresher, so a non-1m read carries an explicit
    bound to keep a read tool from writing. A 1m read has no such branch and
    stays unbounded, which the usage log records as such.
    """
    # shortcut: a sentinel bound instead of a "stored only" read option; it also
    # fails on a tz-naive non-1m key. Replace when DataService offers one.
    return None if timeframe == "1m" else date.max


PurposeOption = Annotated[
    str,
    typer.Option("--purpose", help="Declared read purpose, recorded in the lockbox usage log"),
]


def timestamp_date_range(df: pl.DataFrame) -> tuple[date, date] | None:
    """First and last calendar dates of a frame's ``timestamp`` column, or None if empty.

    Stands in for the store's file-level date range for tools that already
    loaded the series through DataService.
    """
    if df.is_empty():
        return None
    first, last = df.select(
        pl.col("timestamp").min().dt.date().alias("first"),
        pl.col("timestamp").max().dt.date().alias("last"),
    ).row(0)
    return first, last


def load_or_exit(
    ds: "DataService", provider: str, symbol: str, timeframe: str, *, purpose: str, arm_id: str
) -> pl.DataFrame:
    """Load a whole stored series with a declared purpose; report a refusal, not a traceback.

    The guard refuses an undeclared or out-of-window read with a ``DataError``
    and a malformed declaration (e.g. a research purpose with no bounds) with a
    ``ValueError``.
    """
    try:
        return ds.load(
            provider, symbol, timeframe, end=read_end(timeframe), purpose=purpose, arm_id=arm_id
        )
    except (DataError, ValueError) as exc:
        console.print(f"[red]Read refused: {exc}[/red]")
        raise typer.Exit(1) from exc


def parse_date(date_str: str) -> date:
    """Parse date string in YYYY-MM-DD format."""
    return datetime.strptime(date_str, "%Y-%m-%d").date()


def storage_key(provider: str, symbol: str, timeframe: str) -> str:
    """Provider-prefixed bars key via key_builder."""
    return f"{provider}/{key_builder.bars(symbol, timeframe)}"


def get_provider(provider_name: str) -> MarketDataProvider:
    """Create a data provider instance by name.

    Args:
        provider_name: Provider name (oanda, binance, tradestation, coinbase, polygon, alpaca)

    Returns:
        Configured MarketDataProvider instance

    Raises:
        typer.Exit: If provider is unknown or configuration is invalid
    """
    try:
        provider_lower = provider_name.lower()
        if provider_lower == "oanda":
            return cast(MarketDataProvider, create_oanda_provider())
        elif provider_lower == "binance":
            return cast(MarketDataProvider, create_binance_provider())
        elif provider_lower == "tradestation":
            return cast(MarketDataProvider, create_tradestation_provider())
        elif provider_lower == "coinbase":
            return cast(MarketDataProvider, create_coinbase_provider())
        elif provider_lower == "polygon":
            return cast(MarketDataProvider, create_polygon_provider())
        elif provider_lower == "alpaca":
            return cast(MarketDataProvider, create_alpaca_provider())
        else:
            console.print(f"[red]Unknown provider: {provider_name}[/red]")
            raise typer.Exit(1)
    except ValueError as e:
        console.print(f"[red]Configuration error: {e}[/red]")
        raise typer.Exit(1)


def create_fetch_progress() -> Progress:
    """Create a Rich progress bar for data fetching."""
    return Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
    )


# Standard timeframe to minutes mapping
TIMEFRAME_MINUTES = {
    "1m": 1,
    "5m": 5,
    "15m": 15,
    "30m": 30,
    "1h": 60,
    "4h": 240,
    "1d": 1440,
    "1w": 10080,
}


def parse_source_spec(source: str) -> tuple[str, str]:
    """Parse a source specification in 'provider:symbol' format.

    Args:
        source: Source specification (e.g., 'oanda:EUR_USD')

    Returns:
        Tuple of (provider, symbol)

    Raises:
        ValueError: If format is invalid
    """
    if ":" not in source:
        raise ValueError(
            f"Invalid source format: '{source}'. Expected 'provider:symbol' (e.g., 'oanda:EUR_USD')"
        )
    parts = source.split(":", 1)
    return parts[0].lower(), parts[1]
