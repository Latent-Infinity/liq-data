import hashlib
import json

import httpx
import pytest

from liq.data.alpaca_benchmark_capture import capture_benchmark, delivery_sha256
from liq.data.alpaca_source import AlpacaCaptureRefused
from liq.data.lockbox import LockboxGuard
from liq.data.providers.alpaca import AlpacaProvider

EMPTY = b'{"bars":{},"next_page_token":null}'


def provider(send):
    result = AlpacaProvider("placeholder", "placeholder")
    result._source_transport = httpx.MockTransport(send)
    return result


def response(body):
    return httpx.Response(
        200, headers={"content-type": "application/json"}, stream=httpx.ByteStream(body)
    )


def test_benchmark_guard_is_durable_before_dispatch_and_exclusive(tmp_path):
    usage = tmp_path / "guard.jsonl"
    sent = []

    def send(request):
        entry = json.loads(usage.read_bytes())
        assert entry["dataset"] == "alpaca_sip_spy_1min_raw"
        assert entry["arm_id"] == "mst_private_spy_fit"
        assert entry["start"] == request.url.params["start"][:10] == "2021-01-01"
        assert entry["end"] == request.url.params["end"][:10] == "2021-07-31"
        assert entry["purpose"] == "characterization"
        assert entry["final_portfolio_review"] is False
        assert not (usage.stat().st_mode & 0o077)
        assert "page_token" not in request.url.params
        sent.append(1)
        return response(EMPTY)

    source = provider(send)
    capture = capture_benchmark(source, usage)
    assert capture.bodies == (EMPTY,)
    assert capture.delivery_sha256 == delivery_sha256((EMPTY,))
    assert capture.guard_sha256 == hashlib.sha256(usage.read_bytes()).hexdigest()
    assert EMPTY.decode() not in repr(capture)
    assert list(tmp_path.iterdir()) == [usage]
    with pytest.raises(FileExistsError):
        capture_benchmark(source, usage)
    assert sent == [1]


@pytest.mark.parametrize("drop", [True, False])
def test_missing_or_wrong_ledger_entry_denies_request(tmp_path, monkeypatch, drop):
    usage = tmp_path / "guard.jsonl"

    def broken(*args, **kwargs):
        if not drop:
            usage.write_bytes(b'{"arm_id":"other"}\n')

    monkeypatch.setattr(LockboxGuard, "assert_period_allowed", broken)
    with pytest.raises(AlpacaCaptureRefused, match="minute_fetch_refused"):
        capture_benchmark(provider(lambda _: pytest.fail("dispatched")), usage)


def test_mutation_during_request_invalidates_capture(tmp_path):
    usage = tmp_path / "guard.jsonl"

    def send(request):
        usage.write_bytes(b"")
        return response(EMPTY)

    with pytest.raises(AlpacaCaptureRefused, match="guard"):
        capture_benchmark(provider(send), usage)


def test_interrupted_page_is_not_retried(tmp_path):
    usage = tmp_path / "guard.jsonl"

    def send(request):
        raise httpx.ConnectError("private continuation")

    with pytest.raises(AlpacaCaptureRefused, match="minute_fetch_refused") as exc:
        capture_benchmark(provider(send), usage)
    assert len(usage.read_bytes().splitlines()) == 1
    assert exc.value.__context__ is None


def test_no_unwitnessed_delivery(tmp_path, monkeypatch):
    source = provider(lambda _: pytest.fail("dispatched"))
    monkeypatch.setattr(source, "fetch_source_page", lambda *_args, **_kwargs: EMPTY)
    with pytest.raises(AlpacaCaptureRefused):
        capture_benchmark(source, tmp_path / "guard.jsonl")


def test_delivery_binds_page_boundaries_and_order():
    assert len({delivery_sha256(seq) for seq in [(b"a", b"bc"), (b"ab", b"c"), (b"bc", b"a")]}) == 3
