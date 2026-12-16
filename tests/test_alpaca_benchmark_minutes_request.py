import socket
import traceback
from datetime import UTC, date, datetime

import httpx
import pytest
from pydantic import ValidationError

from liq.data.alpaca_benchmark_capture import _BenchmarkGuard, capture_benchmark
from liq.data.alpaca_source import (
    AlpacaBarsRequest,
    AlpacaBenchmarkMinutesRequest,
    AlpacaCaptureRefused,
)
from liq.data.providers.alpaca import AlpacaProvider

QUERY = {
    "symbols": "SPY",
    "start": "2021-01-01T00:00:00Z",
    "end": "2021-07-31T23:59:00Z",
    "timeframe": "1Min",
    "adjustment": "raw",
    "asof": "-",
    "feed": "sip",
    "currency": "USD",
    "sort": "asc",
    "limit": "10000",
}


@pytest.fixture(autouse=True)
def forbid_network(monkeypatch):
    def refused(*args, **kwargs):
        pytest.fail("offline transport attempted network access")

    monkeypatch.setattr(socket.socket, "connect", refused)
    monkeypatch.setattr(socket, "getaddrinfo", refused)


def test_fixed_query(monkeypatch, tmp_path):
    provider = AlpacaProvider("placeholder", "placeholder")
    monkeypatch.setattr(provider, "DATA_BASE_URL", "https://example.invalid")
    body = b'{"bars":{},"next_page_token":null}'
    attempts = []

    def send(request):
        assert request.method == "GET"
        assert str(request.url).split("?")[0] == "https://data.alpaca.markets/v2/stocks/bars"
        assert dict(request.url.params) == QUERY
        attempts.append(1)
        assert request.headers["Accept-Encoding"] == "identity"
        assert "APCA-API-KEY-ID" in request.headers
        assert "APCA-API-SECRET-KEY" in request.headers
        return httpx.Response(
            200, headers={"content-type": "application/json"}, stream=httpx.ByteStream(body)
        )

    def direct_transport(*, trust_env, retries):
        assert trust_env is False and retries == 0
        return httpx.MockTransport(send)

    actual_client = httpx.AsyncClient

    def direct_client(**kwargs):
        assert kwargs["trust_env"] is False and kwargs["follow_redirects"] is False
        return actual_client(**kwargs)

    monkeypatch.setattr(httpx, "AsyncHTTPTransport", direct_transport)
    monkeypatch.setattr(httpx, "AsyncClient", direct_client)
    req = AlpacaBenchmarkMinutesRequest()
    assert (req.max_pages, req.max_response_bytes) == (64, 4 * 1024 * 1024)
    assert capture_benchmark(provider, tmp_path / "guard.jsonl").bodies == (body,)
    assert attempts == [1]


@pytest.mark.parametrize("callback", [None, lambda: None])
def test_missing_or_noop_guard_is_refused(callback):
    source = AlpacaProvider("placeholder", "placeholder")
    source._source_transport = httpx.MockTransport(lambda _: pytest.fail("dispatched"))
    with pytest.raises(AlpacaCaptureRefused, match="guard"):
        source.fetch_source_page(
            AlpacaBenchmarkMinutesRequest(), page_token=None, on_http_attempt=callback
        )


def test_each_continuation_must_have_a_fresh_native_record(tmp_path, monkeypatch):
    import json

    from liq.data import alpaca_benchmark_capture as capture

    log = tmp_path / "guard.jsonl"
    calls = []

    def send(request):
        lines = log.read_bytes().splitlines()
        assert len(lines) == len(calls) + 1
        assert json.loads(lines[-1])["arm_id"] == "mst_private_spy_fit"
        assert request.url.params.get("page_token") == (None if not calls else "continuation")
        calls.append(1)
        return httpx.Response(
            200, headers={"content-type": "application/json"}, stream=httpx.ByteStream(b"test")
        )

    def two_attempts(fetch):
        for token in (None, "continuation"):
            yield fetch(token), ()

    monkeypatch.setattr(capture, "pages", two_attempts)
    source = AlpacaProvider("placeholder", "placeholder")
    source._source_transport = httpx.MockTransport(send)
    assert capture_benchmark(source, log).bodies == (b"test", b"test")
    assert len(calls) == 2


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("symbol", "KHC"),
        ("start", "2020-12-31"),
        ("end", "2021-08-01"),
        ("timeframe", "1Day"),
        ("adjustment", "all"),
        ("asof", "2021-07-31"),
        ("feed", "iex"),
        ("currency", "EUR"),
        ("sort", "desc"),
        ("limit", 9999),
        ("max_pages", 65),
        ("max_response_bytes", 4194305),
        ("limit", 10000.0),
        ("max_pages", 64.0),
        ("max_response_bytes", 4194304.0),
    ],
)
def test_refuse_bad_scope(field, bad):
    provider = AlpacaProvider("placeholder", "placeholder")
    provider._source_transport = httpx.MockTransport(lambda _: pytest.fail("unexpected dispatch"))
    overrides = {field: bad}
    with pytest.raises(ValidationError):
        AlpacaBenchmarkMinutesRequest(**overrides)
    for req in (
        AlpacaBenchmarkMinutesRequest().model_copy(update=overrides),
        AlpacaBenchmarkMinutesRequest.model_construct(**overrides),
    ):
        with pytest.raises(AlpacaCaptureRefused, match="benchmark_minutes_scope"):
            provider.fetch_source_page(req, page_token=None)


def test_extra_and_subclass_refused():
    with pytest.raises(ValidationError):
        AlpacaBenchmarkMinutesRequest.model_validate({"url": "https://example.invalid"})

    class Derived(AlpacaBenchmarkMinutesRequest):
        pass

    provider = AlpacaProvider("placeholder", "placeholder")
    provider._source_transport = httpx.MockTransport(lambda _: pytest.fail("unexpected dispatch"))
    with pytest.raises(AlpacaCaptureRefused, match="benchmark_minutes_scope"):
        provider.fetch_source_page(Derived(), page_token=None)


@pytest.mark.parametrize(
    ("status", "headers", "size", "reason"),
    [
        (302, {"location": "https://example.invalid"}, 1, "http_refused"),
        (403, {}, 1, "http_refused"),
        (429, {}, 1, "http_refused"),
        (200, {"content-type": "text/plain"}, 1, "unexpected_content_type"),
        (200, {"content-encoding": "gzip"}, 1, "unexpected_content_encoding"),
        (200, {}, 4194305, "response_byte_limit"),
        (None, {}, 0, "transport_error"),
    ],
)
def test_transport_refusals(status, headers, size, reason, tmp_path):
    attempts = []

    def send(request):
        attempts.append(1)
        if status is None:
            raise httpx.ConnectError("suppressed-sentinel")
        return httpx.Response(
            status,
            headers={"content-type": "application/json"} | headers,
            stream=httpx.ByteStream(b"x" * size),
        )

    provider = AlpacaProvider("placeholder", "placeholder")
    provider._source_transport = httpx.MockTransport(send)
    with pytest.raises(AlpacaCaptureRefused, match=reason) as exc:
        provider.fetch_source_page(
            AlpacaBenchmarkMinutesRequest(),
            page_token=None,
            on_http_attempt=_BenchmarkGuard(tmp_path / "guard.jsonl"),
        )
    assert attempts == [1]
    assert exc.value.status_code == status
    assert "suppressed-sentinel" not in "".join(traceback.format_exception(exc.value))


@pytest.mark.parametrize("token", ["", "x" * 4097, False], ids=["empty", "long", "bool"])
def test_token_refused_before_dispatch(token):
    provider = AlpacaProvider("placeholder", "placeholder")
    provider._source_transport = httpx.MockTransport(lambda _: pytest.fail("unexpected dispatch"))
    with pytest.raises(AlpacaCaptureRefused, match="invalid_page_token"):
        provider.fetch_source_page(AlpacaBenchmarkMinutesRequest(), page_token=token)


def test_existing_minutes_scope_and_wire_request():
    legacy = {
        "symbol": "KHC",
        "start": datetime(2023, 4, 21, 13, 30, tzinfo=UTC),
        "end": datetime(2023, 4, 24, 19, 59, tzinfo=UTC),
        "asof": date(2023, 4, 24),
        "adjustment": "all",
        "feed": "sip",
    }
    with pytest.raises(ValidationError):
        AlpacaBarsRequest.model_validate(legacy | {"start": datetime(2021, 1, 1, tzinfo=UTC)})

    def send(request):
        assert dict(request.url.params) == QUERY | {
            "symbols": "KHC",
            "start": "2023-04-21T13:30:00Z",
            "end": "2023-04-24T19:59:00Z",
            "adjustment": "all",
            "asof": "2023-04-24",
            "limit": "1000",
        }
        return httpx.Response(
            200, headers={"content-type": "application/json"}, stream=httpx.ByteStream(b"{}")
        )

    provider = AlpacaProvider("placeholder", "placeholder")
    provider._source_transport = httpx.MockTransport(send)
    assert (
        provider.fetch_source_page(AlpacaBarsRequest.model_validate(legacy), page_token=None)
        == b"{}"
    )
