"""The one count of regular minutes that differ between the store and a re-fetch.

Shared by the regular tail append's last-session probe (Oracle record
``oracle-liq-alert-store-append-anomalies-2026-11-24.md``) and the extended key's
overlap check on 2026-and-later sessions (Oracle record
``oracle-tradestation-extended-backfill-e19-disposition-2026-11-29.md``), so the
basis signature has a single implementation.
"""

from __future__ import annotations

from typing import overload

import polars as pl

PRICES = ("open", "high", "low", "close")


def flag_differences(joined: pl.DataFrame, suffix: str) -> pl.DataFrame:
    """``joined`` (one row per stamp, the other side's OHLCV under ``suffix``) with
    boolean ``price_differs`` and ``volume_only_differs``; a null against a value differs."""
    price = pl.any_horizontal([pl.col(c).ne_missing(pl.col(f"{c}{suffix}")) for c in PRICES])
    volume = pl.col("volume").ne_missing(pl.col(f"volume{suffix}"))
    return joined.with_columns(price_differs=price, volume_only_differs=~price & volume)


@overload
def basis_signature(differing: int, compared: int) -> bool: ...
@overload
def basis_signature(differing: pl.Expr, compared: pl.Expr) -> pl.Expr: ...
def basis_signature(differing: int | pl.Expr, compared: int | pl.Expr) -> bool | pl.Expr:
    """At least half the compared rows differ (exactly half counts): the signature a
    split or re-basing leaves."""
    return 2 * differing >= compared
