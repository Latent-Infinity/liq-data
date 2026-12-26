"""Info commands for liq-data CLI.

Commands for listing and inspecting market data.

Stored data is read through DataService with a declared purpose, so every
read is recorded in the lockbox usage log.
"""

from typing import Annotated

import polars as pl
import typer
from rich.table import Table

from liq.data.cli.common import (
    DIAGNOSTIC_PURPOSE,
    PurposeOption,
    console,
    get_provider,
    load_or_exit,
    read_end,
    timestamp_date_range,
)
from liq.data.service import DataService
from liq.data.settings import get_settings, get_storage_key

app = typer.Typer()

INFO_ARM_ID = "liq_data_info_cli"


@app.command("list")
def list_instruments(
    provider: Annotated[
        str,
        typer.Argument(
            help="Provider: 'oanda', 'binance', 'tradestation', 'coinbase', 'polygon', or 'alpaca'"
        ),
    ],
    asset_class: Annotated[
        str | None, typer.Option("--asset-class", "-a", help="Filter by asset class")
    ] = None,
) -> None:
    """List available instruments from a provider."""
    console.print(f"\n[bold blue]Listing instruments from {provider}[/bold blue]\n")

    data_provider = get_provider(provider)

    with console.status("Fetching instruments..."):
        try:
            df = data_provider.list_instruments(asset_class)
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")
            raise typer.Exit(1)

    # Display as table
    table = Table(title=f"{provider.upper()} Instruments ({len(df)} total)")
    table.add_column("Symbol", style="cyan")
    table.add_column("Name", style="green")
    table.add_column("Asset Class", style="yellow")
    table.add_column("Type", style="magenta")

    for row in df.iter_rows(named=True):
        table.add_row(
            row.get("symbol", ""),
            row.get("name", ""),
            row.get("asset_class", ""),
            row.get("type", ""),
        )

    console.print(table)


@app.command("config")
def show_config() -> None:
    """Show current configuration."""
    settings = get_settings()

    def _mask(value: object, missing_label: str) -> str:
        if isinstance(value, str):
            return "***" if value else missing_label
        return "***" if value else missing_label

    def _render(value: object, missing_label: str) -> str:
        if value is None:
            return missing_label
        if isinstance(value, str):
            return value if value else missing_label
        return str(value)

    table = Table(title="LIQ Data Configuration")
    table.add_column("Setting", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("OANDA API Key", _mask(settings.oanda_api_key, "[red]Not set[/red]"))
    table.add_row("OANDA Account ID", _render(settings.oanda_account_id, "[red]Not set[/red]"))
    table.add_row("OANDA Environment", _render(settings.oanda_environment, "[red]Not set[/red]"))
    table.add_row("Binance API Key", _mask(settings.binance_api_key, "[dim]Not set[/dim]"))
    table.add_row("Binance Use US", _render(settings.binance_use_us, "[dim]Not set[/dim]"))
    table.add_row(
        "TradeStation Client ID", _mask(settings.tradestation_client_id, "[dim]Not set[/dim]")
    )
    table.add_row(
        "TradeStation Refresh Token",
        _mask(settings.tradestation_refresh_token, "[dim]Not set[/dim]"),
    )
    table.add_row(
        "TradeStation Redirect URI",
        _render(settings.tradestation_redirect_uri, "[dim]Not set[/dim]"),
    )
    table.add_row(
        "TradeStation Scopes", _render(settings.tradestation_scopes, "[dim]Not set[/dim]")
    )
    table.add_row(
        "TradeStation Persist Refresh Token",
        _render(settings.tradestation_persist_refresh_token, "[dim]Not set[/dim]"),
    )
    table.add_row("Coinbase API Key", _mask(settings.coinbase_api_key, "[dim]Not set[/dim]"))
    table.add_row("Coinbase Passphrase", _mask(settings.coinbase_passphrase, "[dim]Not set[/dim]"))
    table.add_row("Polygon API Key", _mask(settings.polygon_api_key, "[dim]Not set[/dim]"))
    table.add_row("Data Root", _render(settings.data_root, "[dim]Not set[/dim]"))
    table.add_row("Log Level", _render(settings.log_level, "[dim]Not set[/dim]"))
    table.add_row("Log Format", _render(settings.log_format, "[dim]Not set[/dim]"))
    table.add_row("Log File", _render(settings.log_file, "[dim]None[/dim]"))

    console.print(table)


@app.command("info")
def show_data_info(
    provider: Annotated[
        str | None, typer.Argument(help="Provider (e.g., 'oanda', 'binance')")
    ] = None,
    symbol: Annotated[str | None, typer.Argument(help="Symbol (e.g., 'EUR_USD')")] = None,
    timeframe: Annotated[str, typer.Option("--timeframe", "-t", help="Timeframe")] = "1m",
    purpose: PurposeOption = DIAGNOSTIC_PURPOSE,
) -> None:
    """Show information about available data.

    Without arguments, lists all available data.
    With provider/symbol/timeframe, shows detailed info for that data.
    """
    get_settings()
    ds = DataService()

    # If specific symbol requested, show detailed info
    if provider and symbol:
        if not ds.exists(provider, symbol, timeframe):
            storage_key = get_storage_key(provider, symbol, timeframe)
            console.print(f"[red]Data not found: {storage_key}[/red]")
            console.print(
                f"[yellow]Run: liq-data fetch {provider} {symbol} --timeframe {timeframe}[/yellow]"
            )
            raise typer.Exit(1)
        df = load_or_exit(ds, provider, symbol, timeframe, purpose=purpose, arm_id=INFO_ARM_ID)
        _show_symbol_info(df, provider, symbol, timeframe)
        return

    # Otherwise, list all available bar series
    entries = ds.list_symbols()

    if not entries:
        console.print("[yellow]No data available. Use 'liq-data fetch' to download data.[/yellow]")
        raise typer.Exit(0)

    table = Table(title=f"Available Data ({len(entries)} datasets)")
    table.add_column("Provider", style="cyan")
    table.add_column("Symbol", style="green")
    table.add_column("Timeframe", style="yellow")
    table.add_column("Bars", style="magenta", justify="right")
    table.add_column("Start", style="blue")
    table.add_column("End", style="blue")

    for entry in sorted(entries, key=lambda e: (e["provider"], e["symbol"], e["timeframe"])):
        prov, sym, tf = entry["provider"], entry["symbol"], entry["timeframe"]
        try:
            df = ds.load(
                prov,
                sym,
                tf,
                end=read_end(tf),
                columns=["timestamp"],
                purpose=purpose,
                arm_id=INFO_ARM_ID,
            )
            date_range = timestamp_date_range(df)

            table.add_row(
                prov,
                sym,
                tf,
                f"{len(df):,}",
                str(date_range[0]) if date_range else "N/A",
                str(date_range[1]) if date_range else "N/A",
            )
        except Exception as e:
            table.add_row(f"{prov}/{sym}/{tf}", "Error", str(e), "", "", "")

    console.print(table)


def _show_symbol_info(
    df: pl.DataFrame,
    provider: str,
    symbol: str,
    timeframe: str,
) -> None:
    """Show detailed info for a symbol's stored series."""
    console.print(f"\n[bold blue]{provider}/{symbol}/{timeframe}[/bold blue]\n")

    # Basic stats
    table = Table(title="Data Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Total Bars", f"{len(df):,}")
    table.add_row("Columns", ", ".join(df.columns))

    date_range = timestamp_date_range(df)
    if date_range:
        table.add_row("First Timestamp", str(date_range[0]))
        table.add_row("Last Timestamp", str(date_range[1]))

    for col in ["open", "high", "low", "close"]:
        if col in df.columns:
            col_min = df[col].min()
            col_max = df[col].max()
            if col_min is not None and col_max is not None:
                table.add_row(f"{col.title()} Range", f"{col_min!s} - {col_max!s}")

    if "volume" in df.columns:
        vol_sum = df["volume"].sum()
        if vol_sum is not None:
            table.add_row("Total Volume", f"{vol_sum:,.0f}")

    console.print(table)


@app.command("stats")
def show_stats(
    provider: Annotated[str, typer.Argument(help="Provider (e.g., 'oanda', 'binance')")],
    symbol: Annotated[str, typer.Argument(help="Symbol (e.g., 'EUR_USD')")],
    timeframe: Annotated[str, typer.Option("--timeframe", "-t", help="Timeframe")] = "1m",
    purpose: PurposeOption = DIAGNOSTIC_PURPOSE,
) -> None:
    """Show detailed statistics for a symbol's data."""
    ds = DataService()
    if not ds.exists(provider, symbol, timeframe):
        console.print(f"[red]Data not found: {provider}/{symbol}/{timeframe}[/red]")
        console.print(
            f"[yellow]Run: liq-data fetch {provider} {symbol} --timeframe {timeframe}[/yellow]"
        )
        raise typer.Exit(1)

    console.print(f"\n[bold blue]Statistics: {provider}/{symbol}/{timeframe}[/bold blue]\n")

    df = load_or_exit(ds, provider, symbol, timeframe, purpose=purpose, arm_id=INFO_ARM_ID)

    # OHLCV statistics
    stats_table = Table(title="OHLCV Statistics")
    stats_table.add_column("Column", style="cyan")
    stats_table.add_column("Min", justify="right")
    stats_table.add_column("Max", justify="right")
    stats_table.add_column("Mean", justify="right")
    stats_table.add_column("Std", justify="right")
    stats_table.add_column("Nulls", justify="right")

    for col in ["open", "high", "low", "close", "volume"]:
        if col in df.columns:
            min_val = df[col].min()
            max_val = df[col].max()
            mean_val = df[col].mean()
            std_val = df[col].std()
            col_min = float(min_val) if min_val is not None else 0.0  # ty: ignore[invalid-argument-type]  # numeric column; polars types aggregates as any literal
            col_max = float(max_val) if max_val is not None else 0.0  # ty: ignore[invalid-argument-type]  # numeric column; polars types aggregates as any literal
            col_mean = float(mean_val) if mean_val is not None else 0.0  # ty: ignore[invalid-argument-type]  # numeric column; polars types aggregates as any literal
            col_std = float(std_val) if std_val is not None else 0.0  # ty: ignore[invalid-argument-type]  # numeric column; polars types aggregates as any literal
            stats_table.add_row(
                col,
                f"{col_min:.5f}" if col != "volume" else f"{col_min:,.0f}",
                f"{col_max:.5f}" if col != "volume" else f"{col_max:,.0f}",
                f"{col_mean:.5f}" if col != "volume" else f"{col_mean:,.0f}",
                f"{col_std:.5f}" if col != "volume" else f"{col_std:,.0f}",
                f"{df[col].null_count():,}",
            )

    console.print(stats_table)

    # Time coverage
    time_table = Table(title="Time Coverage")
    time_table.add_column("Metric", style="cyan")
    time_table.add_column("Value", style="green")

    time_table.add_row("First Bar", str(df["timestamp"].min()))
    time_table.add_row("Last Bar", str(df["timestamp"].max()))

    # Calculate coverage by year
    df_years = (
        df.with_columns([pl.col("timestamp").dt.year().alias("year")])
        .group_by("year")
        .agg(pl.len().alias("count"))
    )

    years_str = ", ".join(
        [f"{row['year']}: {row['count']:,}" for row in df_years.sort("year").iter_rows(named=True)]
    )
    time_table.add_row(
        "Bars by Year", years_str[:100] + "..." if len(years_str) > 100 else years_str
    )

    console.print(time_table)

    # Show yearly breakdown
    yearly_table = Table(title="Yearly Breakdown")
    yearly_table.add_column("Year", style="cyan", justify="right")
    yearly_table.add_column("Bars", style="green", justify="right")
    yearly_table.add_column("% of Total", style="yellow", justify="right")

    for row in df_years.sort("year").iter_rows(named=True):
        pct = row["count"] / len(df) * 100
        yearly_table.add_row(str(row["year"]), f"{row['count']:,}", f"{pct:.1f}%")

    console.print(yearly_table)
