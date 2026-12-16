"""Offline DBN envelope checks using metadata and nonmarket control messages."""

from datetime import UTC, date, datetime, timedelta
from hashlib import sha256
from types import SimpleNamespace
from typing import Any

import databento_dbn as dbn
import pytest

from liq.data.providers.arcx_minutes import read_arcx_minutes

START = datetime(2000, 1, 3, 16, tzinfo=UTC)
END = START + timedelta(minutes=1)
START_NS = 946915200_000_000_000
KEY = "metadata-key"
FIRST = START.date()


def mapping(key=KEY, identifier="1", first=FIRST, last=date(2000, 1, 4)):
    interval = SimpleNamespace(start_date=first, end_date=last, symbol=identifier)
    return SimpleNamespace(raw_symbol=key, intervals=[interval])


def metadata(**changes):
    fields: dict[str, Any] = {
        "dataset": "ARCX.PILLAR",
        "start": START_NS,
        "end": START_NS + 60_000_000_000,
        "stype_in": dbn.SType.RAW_SYMBOL,
        "stype_out": dbn.SType.INSTRUMENT_ID,
        "schema": dbn.Schema.OHLCV_1M,
        "symbols": [KEY],
        "mappings": [mapping()],
        "limit": 2,
    }
    fields.update(changes)
    return bytes(dbn.Metadata(**fields))


def read(payload, **changes):
    fields: dict[str, Any] = {
        "expected_sha256": sha256(payload).hexdigest(),
        "symbols": (KEY,),
        "start": START,
        "end": END,
        "limit": 2,
    }
    fields.update(changes)
    return tuple(read_arcx_minutes(payload, **fields))


def test_metadata_only_yields_no_imputed_bars():
    assert START.timestamp() * 1_000_000_000 == START_NS
    assert read(metadata()) == ()


@pytest.mark.parametrize(
    "changes",
    [
        {"dataset": "metadata-other"},
        {"schema": dbn.Schema.OHLCV_1S},
        {"start": START_NS + 1},
        {"end": None},
        {"limit": None},
        {"limit": 1},
        {"stype_in": dbn.SType.PARENT},
        {"stype_out": dbn.SType.RAW_SYMBOL},
        {"ts_out": True},
        {"partial": [KEY]},
        {"not_found": [KEY]},
        {"symbols": []},
        {"symbols": [KEY, KEY]},
        {"mappings": []},
        {"mappings": [mapping(), mapping()]},
        {"mappings": [mapping(first=date(2000, 1, 4), last=date(2000, 1, 5))]},
        {"mappings": [mapping(last=START.date())]},
        {"mappings": [mapping(identifier="01")]},
        {"mappings": [mapping(identifier=str(2**32))]},
    ],
)
def test_refuses_mismatched_or_ambiguous_metadata(changes):
    with pytest.raises(ValueError):
        read(metadata(**changes))


def test_rejects_overlapping_intervals_and_shared_instrument():
    repeated = mapping()
    repeated.intervals *= 2
    with pytest.raises(ValueError):
        read(metadata(mappings=[repeated]))
    keys = (KEY, "other-key")
    with pytest.raises(ValueError):
        read(metadata(symbols=list(keys), mappings=[mapping(k) for k in keys]), symbols=keys)


@pytest.mark.parametrize(
    "changes",
    [
        {"expected_sha256": "0" * 64},
        {"symbols": ()},
        {"symbols": (KEY, KEY)},
        {"start": START.replace(tzinfo=None)},
        {"start": END},
        {"limit": True},
        {"limit": 0},
    ],
)
def test_refuses_invalid_caller_declarations(changes):
    with pytest.raises(ValueError):
        read(metadata(), **changes)


@pytest.mark.parametrize("suffix", [b"\x0e", bytes(dbn.SystemMsg(0, "control")), bytes(56)])
def test_refuses_malformed_or_unexpected_record_frames(suffix):
    with pytest.raises(ValueError):
        read(metadata() + suffix)


def test_refuses_cut_metadata_and_embedded_padding():
    header = metadata()
    with pytest.raises(ValueError):
        read(header[:-1])
    padded = header[:4] + (len(header) - 4).to_bytes(4, "little") + header[8:] + bytes(4)
    with pytest.raises(ValueError):
        read(padded)


def invalid_frame(publisher=43, instrument=1, timestamp=START_NS):
    # The price payload is deliberately invalid for every control.
    import struct

    return struct.pack("<BBHIQ", 14, 33, publisher, instrument, timestamp) + bytes(40)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"publisher": 0}, "publisher"),
        ({"instrument": 999}, "instrument ID"),
        ({"timestamp": START_NS - 1}, "timestamp"),
        ({"timestamp": START_NS + 1}, "minute start"),
        ({}, "price"),
    ],
)
def test_invalid_record_never_reaches_caller(kwargs, message):
    with pytest.raises(ValueError, match=message):
        read(metadata() + invalid_frame(**kwargs))


def test_cap_saturation_is_refused_before_reading_records():
    with pytest.raises(ValueError, match="limit"):
        read(metadata(limit=1) + invalid_frame(), limit=1)


def test_half_open_mapping_change_on_next_scheduled_day():
    next_end = END + timedelta(days=1)
    end_ns = START_NS + 86_460_000_000_000
    change = mapping()
    change.intervals += mapping(
        identifier="2", first=date(2000, 1, 4), last=date(2000, 1, 5)
    ).intervals
    assert read(metadata(end=end_ns, mappings=[change]), end=next_end) == ()
    with pytest.raises(ValueError, match="dated instrument mapping"):
        read(metadata(end=end_ns), end=next_end)


def test_malformed_native_envelopes():
    from struct import pack

    frame = invalid_frame()[:16]
    for invalid_prices in [(0, dbn.UNDEF_PRICE, 0, 0), (1, 1, 2, 1), (1, 1, 1, 2)]:
        with pytest.raises(ValueError, match="price envelope"):
            read(metadata() + frame + pack("<qqqqQ", *invalid_prices, 0))


def test_uncompressed_magic_is_required():
    with pytest.raises(ValueError, match="uncompressed"):
        read(b"invalid")


def test_duplicate_metadata_key_with_different_interval_is_refused():
    with pytest.raises(ValueError, match="ambiguous"):
        read(metadata(mappings=[mapping(identifier="2"), mapping()]))
