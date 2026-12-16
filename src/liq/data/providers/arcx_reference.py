"""Independent DBN v1–v3 wire reader for a guarded ARCX.PILLAR minute response."""

from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from struct import Struct

from liq.data.providers.arcx_minutes import ArcaMinute
from liq.data.session_clock import regular_session_minutes

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
# Databento Binary Encoding, little-endian RecordHeader followed by OHLCVMsg.
_MINUTE = Struct("<BBHIQqqqqQ")


class _Metadata(BytesIO):
    def take(self, size: int) -> bytes:
        value = self.read(size)
        if len(value) != size:
            raise ValueError("truncated DBN metadata")
        return value

    def number(self, size: int) -> int:
        return int.from_bytes(self.take(size), "little")

    def string(self, size: int) -> str:
        raw, separator, padding = self.take(size).partition(b"\0")
        if not separator or not raw or any(padding):
            raise ValueError("invalid DBN metadata string")
        return raw.decode("ascii")


def _ns(bound: datetime) -> int:
    if bound.utcoffset() != timedelta(0) or bound.second or bound.microsecond:
        raise ValueError("expected a UTC minute boundary")
    return (bound - _EPOCH) // timedelta(seconds=1) * 1_000_000_000


def reference_arcx_minutes(
    payload: bytes,
    expected_sha256: str,
    symbols: tuple[str, ...],
    start: datetime,
    end: datetime,
    limit: int,
) -> Iterator[ArcaMinute]:
    """Decode in physical order. Exhaust the iterator before accepting the stream."""
    if type(payload) is not bytes or sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("DBN pin mismatch")
    first, stop = _ns(start), _ns(end)
    if first >= stop or type(limit) is not int or limit < 1:
        raise ValueError("invalid DBN request bounds")
    if not symbols or not all(symbols) or len(set(symbols)) != len(symbols):
        raise ValueError("invalid symbol roster")
    if len(payload) < 8 or payload[:3] != b"DBN" or payload[3] not in (1, 2, 3):
        raise ValueError("unsupported DBN prefix")
    version = payload[3]
    offset = 8 + int.from_bytes(payload[4:8], "little")
    if offset > len(payload):
        raise ValueError("truncated DBN metadata")
    header = _Metadata(payload[8:offset])
    if header.string(16) != "ARCX.PILLAR" or header.number(2) != 6:
        raise ValueError("unexpected DBN dataset or schema")
    if (header.number(8), header.number(8), header.number(8)) != (first, stop, limit):
        raise ValueError("DBN bounds or limit mismatch")
    if version == 1 and header.take(8) != b"\xff" * 8:
        raise ValueError("unexpected DBN v1 record count")
    if header.take(3) != b"\x01\x00\x00":
        raise ValueError("unexpected DBN symbology or send timestamp")
    width = 22 if version == 1 else header.number(2)
    if width < 2 or any(header.take(47 if version == 1 else 53)) or header.number(4):
        raise ValueError("invalid DBN reserved metadata or schema definition")
    if header.number(4) != len(symbols) or {header.string(width) for _ in symbols} != set(symbols):
        raise ValueError("unexpected requested symbols")
    if header.number(4) or header.number(4) or header.number(4) != len(symbols):
        raise ValueError("incomplete DBN mappings")

    intervals: dict[str, list[tuple[date, date, int]]] = {}
    for _ in symbols:
        key = header.string(width)
        if key not in symbols or key in intervals:
            raise ValueError("unexpected DBN mapping key")
        intervals[key] = []
        for _ in range(header.number(4)):
            begin = date.fromisoformat(str(header.number(4)))
            until = date.fromisoformat(str(header.number(4)))
            raw = header.string(width)
            if (
                begin >= until
                or not raw.isdecimal()
                or raw.startswith("0")
                or len(raw) > 10
                or int(raw) >= 2**32
            ):
                raise ValueError("invalid DBN mapping interval")
            intervals[key].append((begin, until, int(raw)))
    padding = (-header.tell()) % 8 if version == 3 else 0
    if header.read() != bytes(padding):
        raise ValueError("unexpected DBN metadata tail")

    @lru_cache(maxsize=32)
    def roster(day: date) -> dict[int, str]:
        result = {}
        for key, spans in intervals.items():
            matching = [identifier for lo, hi, identifier in spans if lo <= day < hi]
            if len(matching) != 1 or matching[0] in result:
                raise ValueError("missing or ambiguous scheduled DBN mapping")
            result[matching[0]] = key
        return result

    for day in sorted({minute.date() for minute in regular_session_minutes(start, end)}):
        roster(day)
    count, tail = divmod(len(payload) - offset, _MINUTE.size)
    if tail or count >= limit:
        raise ValueError("partial DBN frame or record limit reached")
    for ordinal, frame in enumerate(_MINUTE.iter_unpack(memoryview(payload)[offset:])):
        words, rtype, publisher, identifier, ns, opening, high, low, close, volume = frame
        if words * 4 != _MINUTE.size or rtype != 0x21:
            raise ValueError("unexpected DBN minute frame")
        if publisher != 43:
            raise ValueError("unexpected DBN publisher")
        if not first <= ns < stop or ns % 60_000_000_000:
            raise ValueError("unexpected DBN minute timestamp")
        timestamp = _EPOCH + timedelta(seconds=ns // 1_000_000_000)
        symbol = roster(timestamp.date()).get(identifier)
        if symbol is None:
            raise ValueError("unexpected dated instrument")
        if not (0 < low <= opening <= high < 2**63 - 1 and low <= close <= high):
            raise ValueError("invalid DBN price envelope")
        yield ArcaMinute(ordinal, symbol, identifier, timestamp, opening, high, low, close, volume)
