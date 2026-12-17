"""Prospective IEX ticks have a dedicated ledger and cannot serve as history."""

import json
from datetime import date
from pathlib import Path

import pytest

from liq.data.exceptions import LockboxViolationError
from liq.data.lockbox import (
    MST_IEX_LEDGER_V1,
    LockboxGuard,
    resolve_dataset,
    unreachable_datasets,
)

_KIND = "mst_iex_live_trades"
_DATASET = "alpaca_mst_iex_live_trades"
_START = date(2026, 12, 17)


def test_exact_route(tmp_path: Path) -> None:
    assert unreachable_datasets(MST_IEX_LEDGER_V1) == frozenset()
    assert set(MST_IEX_LEDGER_V1.datasets) == {_DATASET}
    assert resolve_dataset("alpaca", "AAPL", asset_class="equity") is None
    for provider, asset in (("alpaca", None), ("alpaca", "option"), ("tradestation", "equity")):
        assert resolve_dataset(provider, "AAPL", asset_class=asset, data_kind=_KIND) is None
    log = tmp_path / "usage.jsonl"
    with pytest.raises(LockboxViolationError):
        LockboxGuard(log).classify_read("alpaca", "AAPL", asset_class="equity", data_kind=_KIND)
    guard = LockboxGuard(log, ledger=MST_IEX_LEDGER_V1)
    assert guard.classify_read("alpaca", "AAPL", asset_class="equity", data_kind=_KIND) == _DATASET
    guard.assert_period_allowed(_DATASET, _START, _START, purpose="forward_accrual", arm_id="test")
    row = json.loads(log.read_bytes())
    assert row["dataset"] == _DATASET
    assert row["ledger_version"] == "mst_iex_v1"
    assert row["purpose"] == "forward_accrual"
    assert row["start"] == row["end"] == _START.isoformat()
    assert row["final_portfolio_review"] is False


@pytest.mark.parametrize(
    ("purpose", "start", "final"),
    [
        ("dev_smoke", _START, False),
        ("discovery", _START, False),
        ("validation", _START, False),
        ("characterization", _START, False),
        ("forward_accrual", date(2026, 12, 16), False),
        ("forward_accrual", _START, True),
    ],
)
def test_denials_leave_no_usage(tmp_path: Path, purpose: str, start: date, final: bool) -> None:
    log = tmp_path / "usage.jsonl"
    guard = LockboxGuard(log, ledger=MST_IEX_LEDGER_V1)
    with pytest.raises(LockboxViolationError):
        guard.assert_period_allowed(
            _DATASET, start, _START, purpose=purpose, arm_id="test", final_portfolio_review=final
        )
    assert not log.exists()
