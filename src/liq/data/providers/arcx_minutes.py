"""Decode a previously guarded, pinned ARCX historical minute stream in memory."""

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from hashlib import sha256
from types import SimpleNamespace
from typing import cast

import databento_dbn as dbn

from liq.data.session_clock import regular_session_minutes

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_ARCX_PUBLISHER = 43  # DBN Publisher::ArcxPillarArcx


@dataclass(frozen=True, slots=True)
class ArcaMinute:
    ordinal: int
    symbol: str
    instrument_id: int
    start: datetime
    open_nano: int
    high_nano: int
    low_nano: int
    close_nano: int
    volume: int


def _utc_ns(timestamp: datetime) -> int:
    if timestamp.utcoffset() != timedelta(0) or timestamp.second or timestamp.microsecond:
        raise ValueError("expected UTC minute boundary")
    return (timestamp - _EPOCH) // timedelta(seconds=1) * 1_000_000_000


def read_arcx_minutes(
    payload: bytes,
    expected_sha256: str,
    symbols: tuple[str, ...],
    start: datetime,
    end: datetime,
    limit: int,
) -> Iterator[ArcaMinute]:
    """Yield native rows in physical order. Exhaust the iterator before accepting a result."""
    if type(payload) is not bytes or sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("pinned DBN payload mismatch")
    start_ns, end_ns = _utc_ns(start), _utc_ns(end)
    if end_ns <= start_ns or type(limit) is not int or limit < 1:
        raise ValueError("invalid request bounds")
    if not symbols or len(set(symbols)) != len(symbols) or not all(symbols):
        raise ValueError("invalid requested symbol roster")

    if len(payload) < 8 or payload[:3] != b"DBN":
        raise ValueError("expected uncompressed DBN metadata")
    header_end = 8 + int.from_bytes(payload[4:8], "little")
    if header_end > len(payload):
        raise ValueError("truncated DBN metadata")
    header = payload[:header_end]
    decoder = dbn.DBNDecoder(
        upgrade_policy=cast(dbn.VersionUpgradePolicy, dbn.VersionUpgradePolicy.AS_IS)
    )
    try:
        decoder.write(header)
        decoded = decoder.decode()
    except dbn.DBNError as exc:
        raise ValueError("invalid DBN metadata") from exc
    if len(decoded) != 1 or not isinstance(decoded[0], dbn.Metadata):
        raise ValueError("missing DBN metadata")
    meta = decoded[0]
    mappings = meta.mappings
    if (
        meta.dataset != "ARCX.PILLAR"
        or meta.schema != dbn.Schema.OHLCV_1M
        or meta.stype_in != dbn.SType.RAW_SYMBOL
        or meta.stype_out != dbn.SType.INSTRUMENT_ID
        or meta.start != start_ns
        or meta.end != end_ns
        or meta.limit != limit
        or meta.ts_out
        or meta.partial
        or meta.not_found
        or sorted(meta.symbols) != sorted(symbols)
        or set(mappings) != set(symbols)
    ):
        raise ValueError("DBN metadata disagrees with the declared request")

    # The SDK exposes mappings as a dict, silently collapsing duplicate raw-symbol keys.
    unique_maps = [
        SimpleNamespace(raw_symbol=symbol, intervals=[SimpleNamespace(**i) for i in intervals])
        for symbol, intervals in mappings.items()
    ]
    canonical = dbn.Metadata(
        meta.dataset,
        start_ns,
        cast(dbn.SType, meta.stype_in),
        meta.stype_out,
        cast(dbn.Schema, meta.schema),
        symbols=meta.symbols,
        mappings=unique_maps,
        end=end_ns,
        limit=limit,
        version=meta.version,
    )
    if len(bytes(canonical)) != len(header) or bytes(meta) != header:
        raise ValueError("ambiguous or noncanonical DBN metadata framing")

    for intervals in mappings.values():
        for interval in intervals:
            identifier = interval["symbol"]
            if (
                interval["end_date"] <= interval["start_date"]
                or not identifier.isascii()
                or not identifier.isdecimal()
                or len(identifier) > 10
                or not 0 < int(identifier) < 2**32
                or str(int(identifier)) != identifier
            ):
                raise ValueError("invalid DBN instrument mapping interval")

    @lru_cache(maxsize=512)
    def instruments(day: date) -> dict[int, str]:
        by_id = {}
        for symbol, intervals in mappings.items():
            ids = [int(i["symbol"]) for i in intervals if i["start_date"] <= day < i["end_date"]]
            if len(ids) != 1 or ids[0] in by_id:
                raise ValueError("missing or ambiguous dated instrument mapping")
            by_id[ids[0]] = symbol
        return by_id

    for day in {minute.date() for minute in regular_session_minutes(start, end)}:
        instruments(day)

    width = dbn.OHLCVMsg.size_hint
    count, tail = divmod(len(payload) - header_end, width)
    if tail or count >= limit:
        raise ValueError("partial DBN record or request limit reached")
    for ordinal in range(count):
        offset = header_end + ordinal * width
        if payload[offset] * 4 != width or payload[offset + 1] != int(dbn.RType.OHLCV_1M):
            raise ValueError("unexpected DBN record frame")
        decoder.write(payload[offset : offset + width])
        records = decoder.decode()
        if len(records) != 1 or not isinstance(records[0], dbn.OHLCVMsg):
            raise ValueError("expected DBN OHLCV record")
        row = records[0]
        if row.publisher_id != _ARCX_PUBLISHER or not start_ns <= row.ts_event < end_ns:
            raise ValueError("unexpected DBN publisher or timestamp")
        if row.ts_event % 60_000_000_000:
            raise ValueError("expected DBN minute start")
        timestamp = _EPOCH + timedelta(seconds=row.ts_event // 1_000_000_000)
        symbol = instruments(timestamp.date()).get(row.instrument_id)
        if symbol is None:
            raise ValueError("unknown dated instrument ID")
        if not (
            0 < row.low <= row.open <= row.high < dbn.UNDEF_PRICE
            and row.low <= row.close <= row.high
        ):
            raise ValueError("invalid native equity price envelope")
        yield ArcaMinute(
            ordinal,
            symbol,
            row.instrument_id,
            timestamp,
            row.open,
            row.high,
            row.low,
            row.close,
            row.volume,
        )
