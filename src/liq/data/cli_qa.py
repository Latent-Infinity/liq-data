"""Minimal Typer CLI for QA checks on bar data.

Stored bars are read through DataService with a declared purpose, so every
read is recorded in the lockbox usage log.
"""

from __future__ import annotations

from typing import Annotated

import polars as pl
import typer
from rich.console import Console

from liq.data.cli.common import DIAGNOSTIC_PURPOSE, PurposeOption, load_or_exit
from liq.data.qa import run_bar_qa
from liq.data.service import DataService
from liq.data.settings import get_storage_key

app = typer.Typer(help="liq-data QA utilities")
console = Console()

QA_ARM_ID = "liq_data_qa_cli"


def _load_data(source: str, purpose: str = DIAGNOSTIC_PURPOSE) -> pl.DataFrame:
    """Load stored bars through DataService with a declared purpose.

    Args:
        source: Storage key (provider/symbol/bars/timeframe), e.g. oanda/EUR_USD/bars/1m
        purpose: Declared read purpose, recorded in the lockbox usage log

    Returns:
        DataFrame with bar data
    """
    parts = source.split("/")
    if len(parts) == 4 and parts[2] == "bars":
        provider, symbol, _, timeframe = parts
    elif len(parts) == 3:
        provider, symbol, timeframe = parts
    else:
        raise ValueError("source must be a storage key of the form provider/symbol/bars/timeframe")
    ds = DataService()
    if not ds.exists(provider, symbol, timeframe):
        storage_key = get_storage_key(provider, symbol, timeframe)
        raise FileNotFoundError(f"Data not found: {storage_key}. Use liq-store-managed data.")

    return load_or_exit(ds, provider, symbol, timeframe, purpose=purpose, arm_id=QA_ARM_ID)


@app.command("qa")
def qa(
    source: Annotated[
        str,
        typer.Argument(
            help="Storage key: provider/symbol/bars/timeframe (e.g., oanda/EUR_USD/bars/1m)"
        ),
    ],
    purpose: PurposeOption = DIAGNOSTIC_PURPOSE,
) -> None:
    """Run bar-level QA checks on stored bars read through DataService."""
    df = _load_data(source, purpose)

    if "timestamp" in df.columns:
        ts_dtype = df.schema["timestamp"]
        if not isinstance(ts_dtype, pl.Datetime):
            df = df.with_columns(
                pl.col("timestamp").str.to_datetime(time_unit="us", time_zone="UTC", strict=False)
            )
    qa_res = run_bar_qa(df)
    console.print(f"[cyan]Missing ratio:[/cyan] {qa_res.missing_ratio:.4f}")
    console.print(f"[cyan]Zero volume ratio:[/cyan] {qa_res.zero_volume_ratio:.4f}")
    console.print(f"[cyan]OHLC inconsistencies:[/cyan] {qa_res.ohlc_inconsistencies}")
    console.print(f"[cyan]Extreme moves:[/cyan] {qa_res.extreme_moves}")
    console.print(f"[cyan]Negative volume:[/cyan] {qa_res.negative_volume}")
    console.print(f"[cyan]Non-monotonic ts:[/cyan] {qa_res.non_monotonic_ts}")


if __name__ == "__main__":
    app()
