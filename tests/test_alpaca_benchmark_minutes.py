from datetime import UTC, datetime
from decimal import Decimal
from types import SimpleNamespace

import pytest

from liq.data import alpaca_benchmark_minutes as minute
from liq.data.alpaca_source import AlpacaCaptureRefused

EMPTY = b'{"bars":{},"next_page_token":null}'


@pytest.mark.parametrize(
    "body",
    [
        EMPTY,
        b'{"currency":"USD","bars":{"SPY":[]},"next_page_token":null}',
    ],
)
def test_empty_terminal(body):
    assert minute.parse_page(body) == ((), None)
    assert list(minute.pages(lambda _: body)) == [(body, ())]


@pytest.mark.parametrize(
    "body",
    [
        None,
        "{}",
        b"",
        b"x" * 4194305,
        b"\xff",
        b"[]",
        b"{}",
        b'{"bars":{},"next_page_token":null,"unknown":false}',
        b'{"bars":{},"next_page_token":null,"currency":"EUR"}',
        b'{"bars":{},"next_page_token":"more"}',
        b'{"bars":{}}',
        b'{"bars":{"OTHER":[]},"next_page_token":null}',
        b'{"bars":{"SPY":null},"next_page_token":null}',
        b'{"bars":{"SPY": [{}]},"next_page_token":null}',
        b'{"bars":{"SPY": [false]},"next_page_token":null}',
        b'{"bars":{"SPY":[],"SPY":[]},"next_page_token":null}',
        b'{"bars":NaN,"next_page_token":null}',
        b'{"bars":{"SPY":[]}, "next_page_token":false}',
        b'{"bars":{"SPY":[]}, "next_page_token":""}',
        b'{"bars":{"SPY":[]}, "next_page_token":" "}',
        b'{"bars":{"SPY":[]}, "next_page_token":"' + b"x" * 4097 + b'"}',
        b'{"bars":{"SPY":[' + b"{}, " * 10000 + b'{}]},"next_page_token":null}',
    ],
)
def test_invalid_page(body):
    with pytest.raises(AlpacaCaptureRefused):
        minute.parse_page(body)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2021-01-01T00:00:00Z", datetime(2021, 1, 1, tzinfo=UTC)),
        ("2021-07-31T23:59:00.000000000Z", datetime(2021, 7, 31, 23, 59, tzinfo=UTC)),
    ],
)
def test_minute_bounds(value, expected):
    assert minute._timestamp(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        True,
        "2020-12-31T23:59:00Z",
        "2021-08-01T00:00:00Z",
        "2021-02-29T00:00:00Z",
        "2021-01-01 00:00:00Z",
        "2021-01-01T00:00:00.000000001Z",
        "2021-01-01T00:00:01Z",
        "2021-01-01T00:00:00-04:00",
    ],
)
def test_refuse_timestamp(value):
    with pytest.raises(AlpacaCaptureRefused):
        minute._timestamp(value)


@pytest.mark.parametrize("value", ["1e-9", "1.0000000010", "1e2"])
def test_grid_and_roundtrip(value):
    assert minute._price(Decimal(value)) == Decimal(value)


@pytest.mark.parametrize(
    "value",
    [
        True,
        "1",
        Decimal("1e-10"),
        Decimal("0"),
        Decimal("-1"),
        Decimal("1e99999999"),
        Decimal("NaN"),
        Decimal("9007199254740993"),
        Decimal("1.00000000000000000000000000001"),
    ],
)
def test_refuse_price(value):
    with pytest.raises(AlpacaCaptureRefused):
        minute._price(value)


@pytest.mark.parametrize(
    ("value", "volume", "expected"),
    [
        ("0", True, 0),
        ("2.000", True, 2),
        ("9007199254740993", False, 9007199254740993),
    ],
)
def test_count(value, volume, expected):
    assert minute._count(Decimal(value), volume=volume) == expected


@pytest.mark.parametrize(
    ("value", "volume"),
    [
        (True, True),
        (Decimal("0"), False),
        (Decimal("-1"), True),
        (Decimal("1e99999999"), True),
        (Decimal("1.1"), False),
        (Decimal("9007199254740993"), True),
    ],
)
def test_refuse_count(value, volume):
    with pytest.raises(AlpacaCaptureRefused):
        minute._count(value, volume=volume)


def test_page_ordering(monkeypatch):
    monkeypatch.setattr(minute, "_minute", lambda obj: SimpleNamespace(start=obj["ordinal"]))
    ordered = b'{"bars":{"SPY":[{"ordinal":1},{"ordinal":2}]},"next_page_token":"more"}'
    rows, token = minute.parse_page(ordered)
    assert [row.start for row in rows] == [1, 2] and token == "more"
    for value in (b"0", b"1"):
        with pytest.raises(AlpacaCaptureRefused):
            minute.parse_page(ordered.replace(b":2", b":" + value))


def test_pagination_order_and_token_cycles(monkeypatch):
    def run(sequence):
        scripted = iter(sequence)
        monkeypatch.setattr(minute, "parse_page", lambda _: next(scripted))
        calls = []
        iterator = minute.pages(lambda token: calls.append(token) or b"opaque")
        return calls, iterator

    early, late = (SimpleNamespace(start=n) for n in (1, 2))
    calls, iterator = run([((early,), "more"), ((late,), None)])
    assert list(iterator) == [(b"opaque", (early,)), (b"opaque", (late,))]
    assert calls == [None, "more"]
    for tail in [((late,), "more"), ((early,), None), ((SimpleNamespace(start=0),), None)]:
        _, iterator = run([((early,), "more"), tail])
        assert next(iterator)[1] == (early,)
        with pytest.raises(AlpacaCaptureRefused):
            next(iterator)
    calls, iterator = run([((SimpleNamespace(start=n),), str(n)) for n in range(64)])
    for _ in range(63):
        next(iterator)
    with pytest.raises(AlpacaCaptureRefused):
        next(iterator)
    assert len(calls) == 64


def test_fetch_error_is_static():
    def fetch(_):
        raise RuntimeError("private-marker")

    with pytest.raises(AlpacaCaptureRefused) as info:
        next(minute.pages(fetch))
    assert "private-marker" not in str(info.value)
    assert info.value.__context__ is None


@pytest.mark.parametrize("rejected", [None, ("l", "o"), ("o", "h"), ("l", "c"), ("c", "h")])
def test_opaque_field_routing(monkeypatch, rejected):
    from unittest.mock import Mock, sentinel

    class Label(str):
        def __le__(self, other):
            return (self, other) != rejected

    fields = {key: Label(key) for key in ("c", "h", "l", "n", "o", "t", "v", "vw")}
    for name in ("_timestamp", "_price", "_nonnegative"):
        monkeypatch.setattr(minute, name, lambda label: label)
    monkeypatch.setattr(minute, "_count", lambda label, *, volume: (label, volume))
    construct = Mock(return_value=sentinel.record)
    monkeypatch.setattr(minute, "BenchmarkMinute", construct)
    if rejected is None:
        assert minute._minute(fields) is sentinel.record
        construct.assert_called_once_with("t", "o", "h", "l", "c", ("v", True), ("n", False), "vw")
    else:
        with pytest.raises(AlpacaCaptureRefused, match="invalid_minute_envelope"):
            minute._minute(fields)
        construct.assert_not_called()
