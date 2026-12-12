import re
from calendar import monthrange
from datetime import date
from pathlib import Path
from typing import Final

from liq.data.exceptions import LockboxViolationError
from liq.data.lockbox import LockboxGuard
from liq.store.timestamp_metadata import (
    StatPinnedParquetFile,
    TimestampFileMetadata,
    TimestampMetadataRefused,
    acquire_timestamp_metadata,
)

_PARTITION: Final = re.compile(
    r"tradestation/(?P<symbol>[A-Z][A-Z0-9.-]*)/bars/1m/year=(?P<year>20[0-9]{2})/"
    r"month=(?P<month>0[1-9]|1[0-2])/[A-Za-z0-9_.-]+\.parquet"
)
_EPOCH: Final = date(1970, 1, 1)
_DAY_NS: Final = 86_400 * 10**9


def acquire_tradestation_month_timestamps(
    guard: LockboxGuard,
    root: Path,
    expected: StatPinnedParquetFile,
    *,
    arm_id: str,
    max_row_groups: int = 64,
) -> TimestampFileMetadata:
    matched = _PARTITION.fullmatch(expected.path)
    if matched is None:
        raise TimestampMetadataRefused("identity must name one TradeStation minute partition")
    year, month = int(matched["year"]), int(matched["month"])
    start, end = date(year, month, 1), date(year, month, monthrange(year, month)[1])
    if not date(2019, 10, 1) <= start <= date(2024, 12, 1) or (year == 2023 and month in (6, 7)):
        raise LockboxViolationError("partition is outside the admitted historical months")
    dataset = guard.classify_read("tradestation", matched["symbol"], data_kind="timestamp_metadata")
    if dataset not in {"tradestation_cohort_1m", "spy_qqq_ladder_tradestation"}:
        raise LockboxViolationError("partition is outside the admitted TradeStation datasets")
    guard.assert_period_allowed(dataset, start, end, purpose="discovery", arm_id=arm_id)
    metadata = acquire_timestamp_metadata(root, expected, max_row_groups=max_row_groups)
    lower, upper = (start - _EPOCH).days * _DAY_NS, ((end - _EPOCH).days + 1) * _DAY_NS
    if any(group.minimum_ns < lower or group.maximum_ns >= upper for group in metadata.row_groups):
        raise TimestampMetadataRefused("timestamp metadata outside the admitted month")
    return metadata
