"""In-memory, single-delivery capture for the private benchmark."""

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

from liq.data.alpaca_benchmark_minutes import pages
from liq.data.alpaca_source import AlpacaBenchmarkMinutesRequest, AlpacaCaptureRefused
from liq.data.lockbox import FoldWindows, LockboxGuard, LockboxLedger

if TYPE_CHECKING:
    from liq.data.providers.alpaca import AlpacaProvider

_SCOPE = AlpacaBenchmarkMinutesRequest()
_START = datetime.fromisoformat(_SCOPE.start).date()
_END = datetime.fromisoformat(_SCOPE.end).date()
_ARM = "mst_private_spy_fit"
_DATASET = "alpaca_sip_spy_1min_raw"
_LEDGER = LockboxLedger(
    "mst_private_spy_fit_v1",
    MappingProxyType(
        {
            _DATASET: FoldWindows(
                characterization=(_START, _END),
                lockbox_start=date(2026, 1, 1),
                allowed_purposes=frozenset({"characterization"}),
            )
        }
    ),
)


class _BenchmarkGuard:
    __slots__ = ("_guard", "_log", "_count")

    def __init__(self, usage: Path) -> None:
        usage.touch(mode=0o600, exist_ok=False)
        self._guard = LockboxGuard(usage, _LEDGER)
        self._log = b""
        self._count = 0

    def __call__(self) -> None:
        if self._count >= _SCOPE.max_pages:
            raise AlpacaCaptureRefused("benchmark_guard_limit")
        self._guard.assert_period_allowed(
            _DATASET,
            _START,
            _END,
            purpose="characterization",
            arm_id=_ARM,
            final_portfolio_review=False,
        )
        with self._guard.usage_log_path.open("rb") as handle:
            os.fsync(handle.fileno())
            log = handle.read()
        line = log.removeprefix(self._log)
        if not log.startswith(self._log) or line.count(b"\n") != 1 or not line.endswith(b"\n"):
            raise AlpacaCaptureRefused("benchmark_guard_append")
        row = json.loads(line)
        if (
            row.get("ledger_version") != _LEDGER.version
            or row.get("dataset") != _DATASET
            or row.get("arm_id") != _ARM
            or row.get("purpose") != "characterization"
            or row.get("start") != _START.isoformat()
            or row.get("end") != _END.isoformat()
            or row.get("final_portfolio_review") is not False
        ):
            raise AlpacaCaptureRefused("benchmark_guard_scope")
        self._log = log
        self._count += 1

    def receipt(self, expected: int) -> str:
        if (
            not expected
            or self._count != expected
            or self._guard.usage_log_path.read_bytes() != self._log
        ):
            raise AlpacaCaptureRefused("benchmark_guard_mismatch")
        return hashlib.sha256(self._log).hexdigest()


def delivery_sha256(bodies: tuple[bytes, ...]) -> str:
    digest = hashlib.sha256(b"alpaca-spy-minutes-v1\0")
    for body in bodies:
        digest.update(len(body).to_bytes(8, "big"))
        digest.update(hashlib.sha256(body).digest())
    return digest.hexdigest()


@dataclass(frozen=True, slots=True, repr=False)
class BenchmarkCapture:
    bodies: tuple[bytes, ...]
    delivery_sha256: str
    guard_sha256: str


def capture_benchmark(provider: "AlpacaProvider", usage: Path) -> BenchmarkCapture:
    guard = _BenchmarkGuard(usage)

    def fetch(token: str | None) -> bytes:
        return provider.fetch_source_page(_SCOPE, page_token=token, on_http_attempt=guard)

    bodies = tuple(body for body, _ in pages(fetch))
    return BenchmarkCapture(bodies, delivery_sha256(bodies), guard.receipt(len(bodies)))
