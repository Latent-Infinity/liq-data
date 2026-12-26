"""TradeStation extended-hours minutes: the key mapping and the write kernel.

Extended minutes are stored only under their own key, never merged into the
regular ``tradestation`` tree (Oracle record
``oracle-tradestation-extended-hours-storage-2026-11-24.md``, design C). Which
minutes count as extended is decided by :func:`liq.data.calendar.label_bar_end_sessions`
for both the write filter here and the read views in ``DataService.load``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from typing import Literal

import polars as pl

from liq.data.calendar import label_bar_end_sessions
from liq.data.exceptions import DataQualityError
from liq.data.overlap import basis_signature, flag_differences

Sessions = Literal["regular", "extended", "all"]

#: Extended-session storage key -> the regular key it complements.
EXTENDED_SESSION_KEYS: dict[str, str] = {"tradestation_extended": "tradestation"}

#: The session template each TradeStation storage key accepts. The extended
#: key's template is the one the depth probe's rules select; a key mapped to
#: ``None`` refuses every write before the provider is contacted.
SESSION_TEMPLATES: dict[str, str | None] = {
    "tradestation": "Default",
    "tradestation_extended": "USEQPreAndPost",
}

_OHLCV = ["timestamp", "open", "high", "low", "close", "volume"]


@dataclass(frozen=True)
class OverlapCounts:
    """Regular-session overlap between one fetch and the stored regular rows.

    Counts and a hold reason only, never values. ``hold`` is ``None`` when the
    fetch's extended minutes may be written, else ``differing`` (a pre-2026
    regular minute differs), ``basis`` (at least half of the 2026-and-later
    compared minutes differ) or ``duplicate_stamp``.
    """

    matched: int
    price_differing: int
    volume_only_differing: int
    store_only: int
    fetch_only: int
    unverified_extended: int = 0
    hold: str | None = None

    @property
    def differing(self) -> int:
        return self.price_differing + self.volume_only_differing


NO_COUNTS = OverlapCounts(0, 0, 0, 0, 0)


class ExtendedOverlapMismatchError(DataQualityError):
    """The fetch's regular minutes disagree with the stored ones; nothing is written."""

    def __init__(self, message: str, counts: OverlapCounts = NO_COUNTS) -> None:
        super().__init__(message)
        self.counts = counts


class DuplicateStampConflictError(DataQualityError):
    """Two non-identical rows share a stamp; nothing is written."""

    def __init__(self, message: str, counts: OverlapCounts = NO_COUNTS) -> None:
        super().__init__(message)
        self.counts = counts


#: Regular overlap on New York sessions from this date on tolerates a sub-majority
#: vendor revision; earlier sessions keep the exact comparison.
REVISION_TOLERANT_FROM = date(2026, 1, 1)


def extended_key_for(provider: str) -> str:
    """The extended key for a regular provider key; ``ValueError`` if there is none."""
    for extended, regular in EXTENDED_SESSION_KEYS.items():
        if regular == provider.lower():
            return extended
    raise ValueError(f"session views exist only for {sorted(EXTENDED_SESSION_KEYS.values())}")


#: The New York calendar date of each bar-end stamp.
_ny_date = pl.col("timestamp").dt.convert_time_zone("America/New_York").dt.date()


def _dedupe(frame: pl.DataFrame) -> pl.DataFrame:
    frame = frame.unique(maintain_order=True)
    if frame.get_column("timestamp").is_duplicated().any():
        raise DuplicateStampConflictError(
            "non-identical rows share a stamp in one fetch",
            replace(NO_COUNTS, hold="duplicate_stamp"),
        )
    return frame


def split_extended(
    fetched: pl.DataFrame, stored_regular: pl.DataFrame
) -> tuple[pl.DataFrame, OverlapCounts]:
    """Return ``fetched``'s extended minutes and its regular-overlap counts.

    Refuses (writes nothing, the counts on the exception) when a stamp repeats
    with differing values on either side; when a regular minute on a New York
    session before :data:`REVISION_TOLERANT_FROM` differs from the stored row;
    or when at least half of the later sessions' compared regular minutes differ
    (:func:`liq.data.overlap.basis_signature`). One-sided stamps are counted,
    not refused. The regular store is never repaired from a fetch.

    An extended minute is kept only on a New York session where fewer than half
    of the compared regular minutes differ, which needs at least one exact
    match, so a comparison with nothing stored never authorizes a write; the
    others are counted as ``unverified_extended``.
    """
    fetched = _dedupe(fetched.select(_OHLCV))
    labels = label_bar_end_sessions(fetched.get_column("timestamp"))
    regular = fetched.filter(labels == "regular")
    stored = stored_regular.select(_OHLCV).unique()
    joined = regular.join(stored, on="timestamp", how="inner", suffix="_stored")
    if joined.get_column("timestamp").is_duplicated().any():
        held = replace(NO_COUNTS, hold="duplicate_stamp")
        raise ExtendedOverlapMismatchError("a stored stamp repeats with differing values", held)
    flagged = flag_differences(joined, "_stored").with_columns(session=_ny_date)
    sessions = flagged.group_by("session").agg(
        compared=pl.len(), differing=(pl.col("price_differs") | pl.col("volume_only_differs")).sum()
    )
    price, volume_only = flagged.select(
        pl.col("price_differs").sum(), pl.col("volume_only_differs").sum()
    ).row(0)
    counts = OverlapCounts(
        matched=joined.height - price - volume_only,
        price_differing=price,
        volume_only_differing=volume_only,
        store_only=stored.height - joined.height,
        fetch_only=regular.height - joined.height,
    )
    tolerant = pl.col("session") >= REVISION_TOLERANT_FROM
    exact_differing = sessions.filter(~tolerant).get_column("differing").sum()
    later_compared, later_differing = (
        sessions.filter(tolerant).select("compared", "differing").sum().row(0)
    )
    if exact_differing:
        hold = "differing"
    elif later_compared and basis_signature(later_differing, later_compared):
        hold = "basis"
    else:
        hold = None
    if hold is not None:
        counts = replace(counts, hold=hold)
        raise ExtendedOverlapMismatchError(
            f"regular minutes differ from the stored rows: matched={counts.matched} "
            f"differing={counts.differing} store_only={counts.store_only} "
            f"fetch_only={counts.fetch_only} hold={hold}",
            counts,
        )
    verified = sessions.filter(~basis_signature(pl.col("differing"), pl.col("compared")))
    extended = fetched.filter(labels == "extended")
    kept = extended.filter(_ny_date.is_in(verified.get_column("session").implode()))
    return kept, replace(counts, unverified_extended=extended.height - kept.height)


def union_sessions(regular: pl.DataFrame, extended: pl.DataFrame) -> pl.DataFrame:
    """Regular ∪ extended, sorted; a stamp in both is an error, never deduplicated."""
    shared = regular.join(extended.select("timestamp"), on="timestamp", how="semi")
    if shared.height:
        raise DuplicateStampConflictError(
            f"{shared.height} stamp(s) stored under both the regular and extended keys"
        )
    return pl.concat([regular, extended], how="diagonal_relaxed").sort("timestamp")
