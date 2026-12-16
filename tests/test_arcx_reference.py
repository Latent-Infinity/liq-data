"""Wire verification with metadata and rejected non-observation frames only."""

from datetime import UTC, date, datetime, timedelta
from hashlib import sha256
from struct import pack
from types import SimpleNamespace

import databento_dbn as dbn
import pytest

from liq.data.providers.arcx_reference import reference_arcx_minutes

FIRST = datetime(2000, 1, 3, 16, tzinfo=UTC)
LAST = FIRST + timedelta(minutes=1)
NS = 946915200_000_000_000
KEY = "control-key"


def mapping(key=KEY, first=date(2000, 1, 3), last=date(2000, 1, 4), identifier="17"):
    interval = SimpleNamespace(start_date=first, end_date=last, symbol=identifier)
    return SimpleNamespace(raw_symbol=key, intervals=[interval])


def metadata(**changes):
    fields = {
        "dataset": "ARCX.PILLAR",
        "schema": dbn.Schema.OHLCV_1M,
        "start": NS,
        "end": NS + 60_000_000_000,
        "limit": 2,
        "symbols": [KEY],
        "mappings": [mapping()],
        "stype_in": dbn.SType.RAW_SYMBOL,
        "stype_out": dbn.SType.INSTRUMENT_ID,
    }
    return bytes(dbn.Metadata(**(fields | changes)))


def read(payload, **changes):
    args = {
        "expected_sha256": sha256(payload).hexdigest(),
        "symbols": (KEY,),
        "start": FIRST,
        "end": LAST,
        "limit": 2,
    }
    return list(reference_arcx_minutes(payload, **(args | changes)))


@pytest.mark.parametrize("version", [1, 2, 3])
def test_empty_sdk_metadata_covers_session_without_observations(version):
    assert read(metadata(version=version)) == []


@pytest.mark.parametrize(
    "changes",
    [
        {"dataset": "foreign"},
        {"schema": dbn.Schema.OHLCV_1S},
        {"start": NS - 1},
        {"end": None},
        {"limit": None},
        {"limit": 1},
        {"stype_in": dbn.SType.PARENT},
        {"stype_out": dbn.SType.RAW_SYMBOL},
        {"ts_out": True},
        {"symbols": [KEY, KEY]},
        {"partial": [KEY]},
        {"not_found": [KEY]},
        {"mappings": []},
        {"mappings": [mapping(), mapping()]},
        {"mappings": [mapping(key="extra")]},
        {"mappings": [mapping(identifier="017")]},
        {"mappings": [mapping(identifier="4294967296")]},
        {"mappings": [mapping(last=date(2000, 1, 3))]},
        {"mappings": [mapping(first=date(2000, 1, 4), last=date(2000, 1, 5))]},
    ],
)
def test_metadata_mismatch(changes):
    with pytest.raises(ValueError):
        read(metadata(**changes))


def test_identity_is_required_even_on_a_later_session_with_zero_records():
    end = FIRST + timedelta(days=1, minutes=1)
    with pytest.raises(ValueError, match="mapping"):
        read(metadata(end=NS + 86460_000_000_000), end=end)


def test_colliding_instrument_ids_refused_without_reading_any_observations():
    keys = [KEY, "other-key"]
    with pytest.raises(ValueError, match="mapping"):
        read(metadata(symbols=keys, mappings=[mapping(key=k) for k in keys]), symbols=tuple(keys))


@pytest.mark.parametrize(
    "position,value", [(0, 0), (3, 4), (6, 255), (25, 2), (50, 2), (55, 1), (108, 1), (-1, 255)]
)
def test_invalid_magic_version_sizes_reserved_fields_and_padding(position, value):
    buf = bytearray(metadata(version=3))
    buf[position] = value
    with pytest.raises(ValueError):
        read(bytes(buf))


def test_shortened_metadata_with_matching_outer_length():
    payload = metadata()
    for size in (0, 7, 42, 108, len(payload) - 9):
        with pytest.raises(ValueError):
            read(payload[:4] + pack("<I", size) + payload[8 : 8 + size])


@pytest.mark.parametrize(
    "changes",
    [
        {"limit": 0},
        {"limit": True},
        {"symbols": ()},
        {"symbols": (KEY, KEY)},
        {"start": FIRST.replace(tzinfo=None)},
        {"end": FIRST},
        {"start": FIRST.replace(second=1)},
        {"expected_sha256": "0" * 64},
    ],
)
def test_invalid_caller_contract(changes):
    with pytest.raises(ValueError):
        read(metadata(), **changes)


@pytest.mark.parametrize(
    "frame,reason",
    [
        (b"\0", "frame"),
        (bytes(112), "limit"),
        (bytes(56), "frame"),
        (pack("<BBHIQ", 14, 0x21, 1, 17, NS) + bytes(40), "publisher"),
        (pack("<BBHIQ", 14, 0x21, 43, 17, NS + 1) + bytes(40), "timestamp"),
        (pack("<BBHIQ", 14, 0x21, 43, 17, NS + 60_000_000_000) + bytes(40), "timestamp"),
        (pack("<BBHIQ", 14, 0x21, 43, 18, NS) + bytes(40), "instrument"),
        (pack("<BBHIQ", 14, 0x21, 43, 17, NS) + bytes(40), "price"),
    ],
)
def test_invalid_record_envelope(frame, reason):
    with pytest.raises(ValueError, match=reason):
        read(metadata() + frame)
