"""Strict decoding and bounded traversal of raw benchmark minute pages."""

import json
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
from itertools import pairwise
from typing import Never, TypeAlias

from liq.data.alpaca_source import AlpacaBenchmarkMinutesRequest, AlpacaCaptureRefused

_REQUEST = AlpacaBenchmarkMinutesRequest()
_START = datetime.fromisoformat(_REQUEST.start)
_END = datetime.fromisoformat(_REQUEST.end)
_MINUTE_PATTERN = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:00(?:\.0+)?(?:Z|\+00:00)"
)
_Json: TypeAlias = None | bool | str | Decimal | list["_Json"] | dict[str, "_Json"]
_FIELDS = {"c", "h", "l", "n", "o", "t", "v", "vw"}


@dataclass(frozen=True, slots=True, repr=False)
class BenchmarkMinute:
    start: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: int
    trades: int
    vwap: Decimal


def _timestamp(value: object) -> datetime:
    if isinstance(value, str) and _MINUTE_PATTERN.fullmatch(value):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            pass
        else:
            if _START <= parsed <= _END:
                return parsed
    raise AlpacaCaptureRefused("invalid_minute_timestamp")


def _nonnegative(value: object) -> Decimal:
    if not isinstance(value, Decimal) or not value.is_finite() or value < 0:
        raise AlpacaCaptureRefused("invalid_minute_number")
    return value


def _price(value: object) -> Decimal:
    price = _nonnegative(value)
    if price == 0 or Decimal(str(float(price))) != price:
        raise AlpacaCaptureRefused("invalid_minute_price")
    # Inspect the coefficient directly so context rounding cannot admit an off-grid value.
    _, digits, exponent = price.as_tuple()
    if isinstance(exponent, int) and exponent < -9 and any(digits[exponent + 9 :]):
        raise AlpacaCaptureRefused("invalid_minute_price")
    return price


def _count(value: object, *, volume: bool) -> int:
    count = _nonnegative(value)
    if count > 2**64 - 1 or count != count.to_integral_value() or (not volume and count == 0):
        raise AlpacaCaptureRefused("invalid_minute_count")
    exact = int(count)
    if volume and (int(float(count)) != exact or Decimal(str(float(count))) != count):
        raise AlpacaCaptureRefused("inexact_minute_volume")
    return exact


def _minute(obj: _Json) -> BenchmarkMinute:
    if not isinstance(obj, dict) or obj.keys() != _FIELDS:
        raise AlpacaCaptureRefused("invalid_minute_fields")
    start = _timestamp(obj["t"])
    opened, high, low, closed = (_price(obj[key]) for key in ("o", "h", "l", "c"))
    if not (low <= opened <= high and low <= closed <= high):
        raise AlpacaCaptureRefused("invalid_minute_envelope")
    return BenchmarkMinute(
        start,
        opened,
        high,
        low,
        closed,
        _count(obj["v"], volume=True),
        _count(obj["n"], volume=False),
        _nonnegative(obj["vw"]),
    )


def _unique_object(pairs: list[tuple[str, _Json]]) -> dict[str, _Json]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise AlpacaCaptureRefused("duplicate_json_key")
    return result


def _invalid_constant(_: str) -> Never:
    raise AlpacaCaptureRefused("invalid_minute_number")


def _decode(body: bytes) -> _Json:
    try:
        return json.loads(
            body.decode("utf-8"),
            parse_float=Decimal,
            parse_int=Decimal,
            parse_constant=_invalid_constant,
            object_pairs_hook=_unique_object,
        )
    except AlpacaCaptureRefused:
        raise
    except (ValueError, InvalidOperation, RecursionError):
        pass
    raise AlpacaCaptureRefused("invalid_minute_json")


def parse_page(body: bytes) -> tuple[tuple[BenchmarkMinute, ...], str | None]:
    if type(body) is not bytes or not 0 < len(body) <= _REQUEST.max_response_bytes:
        raise AlpacaCaptureRefused("invalid_minute_page_bytes")
    obj = _decode(body)
    required = {"bars", "next_page_token"}
    if not isinstance(obj, dict) or not required <= obj.keys() <= required | {"currency"}:
        raise AlpacaCaptureRefused("invalid_minute_page_fields")
    if obj.get("currency", _REQUEST.currency) != _REQUEST.currency:
        raise AlpacaCaptureRefused("invalid_minute_currency")
    bars = obj["bars"]
    if not isinstance(bars, dict) or not bars.keys() <= {_REQUEST.symbol}:
        raise AlpacaCaptureRefused("invalid_minute_symbols")
    items = bars.get(_REQUEST.symbol, [])
    if not isinstance(items, list) or len(items) > _REQUEST.limit:
        raise AlpacaCaptureRefused("invalid_minute_page_rows")
    token = obj["next_page_token"]
    if token is not None and (
        not isinstance(token, str)
        or not token.strip()
        or not token.isascii()
        or not token.isprintable()
        or len(token) > 4096
        or not items
    ):
        raise AlpacaCaptureRefused("invalid_page_token")
    rows = tuple(_minute(item) for item in items)
    if any(left.start >= right.start for left, right in pairwise(rows)):
        raise AlpacaCaptureRefused("minute_order")
    return rows, token


def _fetch(callback: Callable[[str | None], bytes], token: str | None) -> bytes:
    try:
        return callback(token)
    except Exception:
        pass
    raise AlpacaCaptureRefused("minute_fetch_refused")


def pages(
    fetch: Callable[[str | None], bytes],
) -> Iterator[tuple[bytes, tuple[BenchmarkMinute, ...]]]:
    token = None
    seen: set[str] = set()
    last: datetime | None = None
    for page in range(1, _REQUEST.max_pages + 1):
        body = _fetch(fetch, token)
        rows, token = parse_page(body)
        if rows:
            if last is not None and rows[0].start <= last:
                raise AlpacaCaptureRefused("minute_order")
            last = rows[-1].start
        if token is not None:
            if token in seen or page == _REQUEST.max_pages:
                raise AlpacaCaptureRefused("invalid_minute_continuation")
            seen.add(token)
        yield body, rows
        if token is None:
            return
