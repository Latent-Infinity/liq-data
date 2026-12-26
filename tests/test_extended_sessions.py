"""TradeStation extended-hours minutes: own key, opt-in read views.

Oracle record `oracle-tradestation-extended-hours-storage-2026-11-24.md`, E1-E12.
Extended minutes live only under ``tradestation_extended/<SYM>/bars/1m``; the
regular tree is never written by this path. ``DataService.load`` keeps its
default and gains ``sessions="extended" | "all"``.

Store mechanics on hand-built frames, as the rest of this suite uses; no market data.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

import polars as pl
import pytest

from liq.data import extended_hours
from liq.data.exceptions import LockboxViolationError
from liq.data.extended_hours import (
    DuplicateStampConflictError,
    ExtendedOverlapMismatchError,
    split_extended,
)
from liq.data.lockbox import (
    FCE_LOCKBOX_LEDGER_V1,
    INTRADAY_CAMPAIGN_LEDGER_V1,
    STORAGE_KEY_VENUES,
    UNGOVERNED_PROVIDERS,
    LockboxGuard,
    resolve_dataset,
)
from liq.data.service import DataService
from liq.store import key_builder
from liq.store.parquet import ParquetStore

SMOKE = {"purpose": "dev_smoke", "arm_id": "liq_data_extended_session_tests"}
ET = ZoneInfo("America/New_York")
REGULAR_KEY = f"tradestation/{key_builder.bars('SPY', '1m')}"
EXTENDED_KEY = f"tradestation_extended/{key_builder.bars('SPY', '1m')}"


def _et(hh: int, mm: int, day: int = 3) -> datetime:
    return datetime(2025, 6, day, hh, mm, tzinfo=ET).astimezone(UTC)


def _bars(*stamps: datetime, close: float = 1.1) -> pl.DataFrame:
    n = len(stamps)
    return pl.DataFrame(
        {
            "timestamp": list(stamps),
            "open": [1.0] * n,
            "high": [1.2] * n,
            "low": [0.9] * n,
            "close": [close] * n,
            "volume": [100.0] * n,
        },
        schema_overrides={"timestamp": pl.Datetime("us", "UTC")},
    )


PRE = _et(8, 0)
REG_A = _et(10, 0)
REG_B = _et(15, 0)
POST = _et(17, 0)
OVERNIGHT = _et(2, 0)


def _regular_tree(root: Path) -> None:
    ParquetStore(str(root)).write(REGULAR_KEY, _bars(REG_A, REG_B))


def _extended_tree(root: Path) -> None:
    ParquetStore(str(root)).write(EXTENDED_KEY, _bars(PRE, POST))


def _log(root: Path) -> list[dict[str, object]]:
    path = root / "lockbox_usage_log.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


class _TradeStation:
    """Provider double that reports the TradeStation venue and records its calls."""

    name = "tradestation"

    def __init__(self, bars: pl.DataFrame) -> None:
        self._bars = bars
        self.calls: list[dict[str, object]] = []

    def fetch_bars(self, *args: object, **kwargs: object) -> pl.DataFrame:
        self.calls.append(kwargs)
        return self._bars


def _fetch_extended(ds: DataService, provider: _TradeStation, **kwargs: object) -> pl.DataFrame:
    with patch.object(ds, "_get_provider", return_value=provider):
        return ds.fetch(
            "tradestation_extended",
            "SPY",
            date(2025, 6, 3),
            date(2025, 6, 3),
            "1m",
            **{**SMOKE, **kwargs},  # type: ignore[arg-type]
        )


class TestDefaultReadIsUnchanged:
    """E5: the default code path, guard call, log entry and frame are today's."""

    @pytest.mark.parametrize("with_extended", [False, True])
    def test_default_equals_explicit_regular(self, tmp_path: Path, with_extended: bool) -> None:
        _regular_tree(tmp_path)
        if with_extended:
            _extended_tree(tmp_path)
        ds = DataService(data_root=tmp_path)

        default = ds.load("tradestation", "SPY", "1m", **SMOKE)
        explicit = ds.load("tradestation", "SPY", "1m", sessions="regular", **SMOKE)

        assert default.equals(explicit)
        assert default.get_column("timestamp").to_list() == [REG_A, REG_B]
        first, second = (
            {k: v for k, v in entry.items() if "time" not in k and k != "ts"}
            for entry in _log(tmp_path)
        )
        assert first == second
        assert first["dataset"] == "spy_qqq_ladder_tradestation"

    def test_iter_batches_default_is_regular(self, tmp_path: Path) -> None:
        _regular_tree(tmp_path)
        _extended_tree(tmp_path)
        ds = DataService(data_root=tmp_path)

        batches = list(ds.iter_batches("tradestation", "SPY", "1m", **SMOKE))

        assert pl.concat(batches).get_column("timestamp").to_list() == [REG_A, REG_B]


class TestOptInViews:
    """E6: ``extended`` reads the extended key; ``all`` is the disjoint union."""

    def test_extended_view(self, tmp_path: Path) -> None:
        _regular_tree(tmp_path)
        _extended_tree(tmp_path)
        ds = DataService(data_root=tmp_path)

        frame = ds.load("tradestation", "SPY", "1m", sessions="extended", **SMOKE)

        assert frame.get_column("timestamp").to_list() == [PRE, POST]

    def test_iter_batches_extended_view(self, tmp_path: Path) -> None:
        _extended_tree(tmp_path)
        ds = DataService(data_root=tmp_path)

        batches = list(ds.iter_batches("tradestation", "SPY", "1m", sessions="extended", **SMOKE))

        assert pl.concat(batches).get_column("timestamp").to_list() == [PRE, POST]

    def test_all_view_is_sorted_union(self, tmp_path: Path) -> None:
        _regular_tree(tmp_path)
        _extended_tree(tmp_path)
        ds = DataService(data_root=tmp_path)

        frame = ds.load("tradestation", "SPY", "1m", sessions="all", **SMOKE)

        assert frame.get_column("timestamp").to_list() == [PRE, REG_A, REG_B, POST]

    def test_all_view_refuses_a_shared_stamp(self, tmp_path: Path) -> None:
        _regular_tree(tmp_path)
        ParquetStore(str(tmp_path)).write(EXTENDED_KEY, _bars(PRE, REG_A))
        ds = DataService(data_root=tmp_path)

        with pytest.raises(DuplicateStampConflictError, match="both"):
            ds.load("tradestation", "SPY", "1m", sessions="all", **SMOKE)

    def test_all_view_refuses_batching(self, tmp_path: Path) -> None:
        _regular_tree(tmp_path)
        _extended_tree(tmp_path)
        ds = DataService(data_root=tmp_path)

        with pytest.raises(ValueError, match="batch"):
            ds.load("tradestation", "SPY", "1m", sessions="all", batch_size=10, **SMOKE)

    @pytest.mark.parametrize(
        ("provider", "timeframe"), [("oanda", "1m"), ("tradestation", "1d"), ("databento", "1m")]
    )
    def test_views_are_tradestation_1m_only(
        self, tmp_path: Path, provider: str, timeframe: str
    ) -> None:
        ds = DataService(data_root=tmp_path)

        with pytest.raises(ValueError, match="tradestation"):
            ds.load(provider, "SPY", timeframe, sessions="extended", **SMOKE)
        assert _log(tmp_path) == []

    def test_unknown_view_is_refused(self, tmp_path: Path) -> None:
        ds = DataService(data_root=tmp_path)

        with pytest.raises(ValueError, match="sessions"):
            ds.load("tradestation", "SPY", "1m", sessions="overnight", **SMOKE)  # type: ignore[arg-type]


class TestGovernance:
    """E2, E11 (before the ledger entry) and E12."""

    def test_venue_record(self) -> None:
        assert STORAGE_KEY_VENUES["tradestation_extended"].provider_name == "tradestation"
        assert "tradestation_extended" not in UNGOVERNED_PROVIDERS

    def test_extended_dev_smoke_read_is_logged_as_the_extended_key(self, tmp_path: Path) -> None:
        _extended_tree(tmp_path)
        ds = DataService(data_root=tmp_path)

        ds.load("tradestation", "SPY", "1m", sessions="extended", **SMOKE)

        (entry,) = _log(tmp_path)
        assert entry["dataset"] == "tradestation_extended_hours"

    def test_all_view_is_guarded_and_logged_twice(self, tmp_path: Path) -> None:
        _regular_tree(tmp_path)
        _extended_tree(tmp_path)
        ds = DataService(data_root=tmp_path)

        ds.load("tradestation", "SPY", "1m", sessions="all", **SMOKE)

        entries = _log(tmp_path)
        assert [e["dataset"] for e in entries] == [
            "spy_qqq_ladder_tradestation",
            "tradestation_extended_hours",
        ]

    def test_all_view_research_read_refused_before_any_store_read(self, tmp_path: Path) -> None:
        _regular_tree(tmp_path)
        _extended_tree(tmp_path)
        ds = DataService(data_root=tmp_path)

        with (
            patch.object(ds.store, "read", side_effect=AssertionError("store touched")),
            pytest.raises(LockboxViolationError),
        ):
            ds.load(
                "tradestation",
                "SPY",
                "1m",
                start=date(2020, 1, 1),
                end=date(2020, 12, 31),
                sessions="all",
                purpose="discovery",
                arm_id="probe",
            )


class TestOneMinuteOnly:
    """E4: no other timeframe and no aggregate on the extended key."""

    def test_load_of_extended_key_aggregate_refused(self, tmp_path: Path) -> None:
        _extended_tree(tmp_path)
        ds = DataService(data_root=tmp_path)

        with pytest.raises(ValueError, match="1m"):
            ds.load("tradestation_extended", "SPY", "1d", **SMOKE)
        assert not ds.store.exists(f"tradestation_extended/{key_builder.bars('SPY', '1d')}")

    def test_fetch_of_other_timeframe_refused(self, tmp_path: Path) -> None:
        ds = DataService(data_root=tmp_path)
        provider = _TradeStation(_bars(PRE))

        with (
            patch.object(ds, "_get_provider", return_value=provider),
            pytest.raises(ValueError, match="1m"),
        ):
            ds.fetch(
                "tradestation_extended", "SPY", date(2025, 6, 3), date(2025, 6, 3), "5m", **SMOKE
            )
        assert provider.calls == []

    def test_backfill_refused(self, tmp_path: Path) -> None:
        ds = DataService(data_root=tmp_path)

        with pytest.raises(ValueError, match="backfill"):
            ds.backfill(
                "tradestation_extended", "SPY", date(2025, 6, 3), date(2025, 6, 3), "1m", **SMOKE
            )


class TestTemplateIsBoundToTheKey:
    """E3: the key decides the template; the regular key only ever gets ``Default``."""

    def test_regular_key_sends_default(self, tmp_path: Path) -> None:
        ds = DataService(data_root=tmp_path)
        provider = _TradeStation(_bars(REG_A))

        with patch.object(ds, "_get_provider", return_value=provider):
            ds.fetch("tradestation", "SPY", date(2025, 6, 3), date(2025, 6, 3), "1m", **SMOKE)

        assert provider.calls == [{"timeframe": "1m", "sessiontemplate": "Default"}]

    def test_the_extended_key_is_bound_to_the_probe_selected_template(self) -> None:
        assert extended_hours.SESSION_TEMPLATES == {
            "tradestation": "Default",
            "tradestation_extended": "USEQPreAndPost",
        }

    def test_extended_key_refused_while_no_template_is_fixed(self, tmp_path: Path) -> None:
        ds = DataService(data_root=tmp_path)
        provider = _TradeStation(_bars(PRE))

        with (
            patch.dict(extended_hours.SESSION_TEMPLATES, {"tradestation_extended": None}),
            patch.object(ds, "_get_provider", return_value=provider),
            pytest.raises(ValueError, match="template"),
        ):
            ds.fetch(
                "tradestation_extended", "SPY", date(2025, 6, 3), date(2025, 6, 3), "1m", **SMOKE
            )
        assert provider.calls == []

    def test_extended_key_sends_its_template(self, tmp_path: Path) -> None:
        ds = DataService(data_root=tmp_path)
        provider = _TradeStation(_bars(PRE))

        _fetch_extended(ds, provider)

        assert provider.calls == [{"timeframe": "1m", "sessiontemplate": "USEQPreAndPost"}]


class TestExtendedWrite:
    """E1 and E9 through ``DataService.fetch`` on the extended key."""

    def test_writes_only_extended_minutes_and_never_the_regular_tree(self, tmp_path: Path) -> None:
        _regular_tree(tmp_path)
        before = ParquetStore(str(tmp_path)).read(REGULAR_KEY)
        ds = DataService(data_root=tmp_path)
        provider = _TradeStation(_bars(OVERNIGHT, PRE, REG_A, POST))

        returned = _fetch_extended(ds, provider)

        stored = ds.store.read(EXTENDED_KEY).get_column("timestamp").to_list()
        assert stored == [PRE, POST]
        assert returned.get_column("timestamp").to_list() == [PRE, POST]
        assert ds.store.read(REGULAR_KEY).equals(before)

    def test_a_session_without_stored_regular_rows_writes_nothing(self, tmp_path: Path) -> None:
        ds = DataService(data_root=tmp_path)
        provider = _TradeStation(_bars(PRE, REG_A, POST))

        returned = _fetch_extended(ds, provider)

        assert returned.is_empty()
        assert not ds.store.exists(EXTENDED_KEY)
        assert ds.last_extended_counts is not None
        assert ds.last_extended_counts.unverified_extended == 2

    def test_regular_mismatch_writes_nothing(self, tmp_path: Path) -> None:
        _regular_tree(tmp_path)
        ds = DataService(data_root=tmp_path)
        provider = _TradeStation(pl.concat([_bars(PRE), _bars(REG_A, close=1.15)]))

        with pytest.raises(ExtendedOverlapMismatchError, match="differing=1"):
            _fetch_extended(ds, provider)
        assert not ds.store.exists(EXTENDED_KEY)

    def test_matching_overlap_writes(self, tmp_path: Path) -> None:
        _regular_tree(tmp_path)
        ds = DataService(data_root=tmp_path)
        provider = _TradeStation(_bars(PRE, REG_A, POST))

        _fetch_extended(ds, provider)

        assert ds.store.read(EXTENDED_KEY).height == 2


class TestSplitExtended:
    """The pure E1/E9 kernel."""

    def test_counts(self) -> None:
        fetched = _bars(PRE, REG_A, _et(11, 0), POST)
        stored = _bars(REG_A, REG_B)

        extended, counts = split_extended(fetched, stored)

        assert extended.get_column("timestamp").to_list() == [PRE, POST]
        assert (counts.matched, counts.differing, counts.store_only, counts.fetch_only) == (
            1,
            0,
            1,
            1,
        )

    def test_exact_duplicates_are_dropped(self) -> None:
        extended, _ = split_extended(_bars(PRE, PRE, REG_A, POST), _bars(REG_A))

        assert extended.get_column("timestamp").to_list() == [PRE, POST]

    def test_conflicting_duplicates_refused(self) -> None:
        fetched = pl.concat([_bars(PRE), _bars(PRE, close=2.0)])

        with pytest.raises(DuplicateStampConflictError):
            split_extended(fetched, _bars())

    def test_differing_regular_row_refused(self) -> None:
        with pytest.raises(ExtendedOverlapMismatchError):
            split_extended(_bars(REG_A, close=2.0), _bars(REG_A))

    def test_extended_minutes_need_a_matched_regular_minute_that_session(self) -> None:
        other_pre, other_reg = _et(8, 0, day=4), _et(10, 0, day=4)
        fetched = _bars(PRE, REG_A, POST, other_pre, other_reg)

        extended, counts = split_extended(fetched, _bars(REG_A))

        assert extended.get_column("timestamp").to_list() == [PRE, POST]
        assert counts.unverified_extended == 1
        assert counts.fetch_only == 1  # the unstored regular minute does not verify its session

    def test_a_post_minute_ending_after_midnight_utc_belongs_to_its_new_york_session(self) -> None:
        late = _et(20, 0)  # 00:00 UTC on the next calendar day
        assert late.date() != REG_A.date()

        extended, counts = split_extended(_bars(REG_A, late), _bars(REG_A))

        assert extended.get_column("timestamp").to_list() == [late]
        assert counts.unverified_extended == 0

    def test_no_stored_regular_rows_keeps_nothing(self) -> None:
        extended, counts = split_extended(_bars(PRE, REG_A, POST), _bars())

        assert extended.is_empty()
        assert counts.unverified_extended == 2

    def test_empty_fetch(self) -> None:
        extended, counts = split_extended(_bars(), _bars(REG_A))

        assert extended.is_empty()
        assert counts.store_only == 1


class TestDepthProbe:
    """E7: the coverage probe takes a template and reports session counts only."""

    def test_probe_passes_the_template_and_counts_sessions(self, tmp_path: Path) -> None:
        ds = DataService(data_root=tmp_path)
        provider = _TradeStation(_bars(PRE, REG_A, REG_B, POST))

        with patch.object(ds, "_get_provider", return_value=provider):
            observation = ds.probe_bar_coverage(
                "tradestation",
                "SPY",
                date(2025, 6, 3),
                date(2025, 6, 3),
                timeframe="1m",
                purpose="dev_smoke",
                arm_id="tradestation_ext_depth_probe",
                asset_class="equity",
                sessiontemplate="USEQPreAndPost",
            )

        assert provider.calls == [{"timeframe": "1m", "sessiontemplate": "USEQPreAndPost"}]
        record = observation.to_dict()
        assert (record["pre_count"], record["regular_count"], record["post_count"]) == (1, 2, 1)
        assert record["earliest_bar_end_et"] == "08:00"
        assert record["latest_bar_end_et"] == "17:00"

    def test_probe_without_template_keeps_its_record_shape(self, tmp_path: Path) -> None:
        ds = DataService(data_root=tmp_path)
        provider = _TradeStation(_bars(REG_A))

        with patch.object(ds, "_get_provider", return_value=provider):
            observation = ds.probe_bar_coverage(
                "tradestation",
                "SPY",
                date(2025, 6, 3),
                date(2025, 6, 3),
                timeframe="1m",
                purpose="dev_smoke",
                arm_id="tradestation_ext_depth_probe",
                asset_class="equity",
            )

        assert provider.calls == [{"timeframe": "1m"}]
        assert "pre_count" not in observation.to_dict()

    def test_template_only_for_tradestation(self, tmp_path: Path) -> None:
        ds = DataService(data_root=tmp_path)

        with pytest.raises(ValueError, match="tradestation"):
            ds.probe_bar_coverage(
                "databento",
                "SPY",
                date(2025, 6, 3),
                date(2025, 6, 3),
                timeframe="1m",
                purpose="dev_smoke",
                arm_id="probe",
                asset_class="equity",
                sessiontemplate="USEQPre",
            )


EXTENDED_DATASET = "tradestation_extended_hours"


def _s() -> date:
    """The backfill start the depth probe selected, as the ledger records it."""
    windows = INTRADAY_CAMPAIGN_LEDGER_V1.datasets[EXTENDED_DATASET].characterization
    assert windows is not None
    return windows[0]


class TestLedgerEntry:
    """The extended dataset's ledger entry, routing and window matrix."""

    def test_entry_is_characterization_and_forward_accrual_only(self) -> None:
        windows = INTRADAY_CAMPAIGN_LEDGER_V1.datasets[EXTENDED_DATASET]

        assert windows.characterization == (_s(), date(2025, 12, 31))
        assert windows.forward_accrual_start == date(2026, 1, 1)
        assert windows.allowed_purposes == frozenset({"characterization", "forward_accrual"})
        assert (windows.discovery, windows.validation, windows.lockbox_start) == (None, None, None)

    @pytest.mark.parametrize(
        ("symbol", "asset_class", "data_kind", "expected"),
        [
            ("AAPL", None, "bars", EXTENDED_DATASET),
            ("SPY", None, "bars", EXTENDED_DATASET),
            ("QQQ", None, "bars", EXTENDED_DATASET),
            ("AAPL", "equity", "bars", EXTENDED_DATASET),
            ("AAPL", "future", "bars", None),
            ("AAPL", "month_end_book", "bars", None),
            ("AAPL", "index_recon_book", "bars", None),
            ("AAPL", "short_interest_book", "bars", None),
            ("AAPL", "option", "bars", None),
            ("@MBT", None, "bars", None),
            ("AAPL", None, "security_master", None),
        ],
    )
    def test_routing(
        self, symbol: str, asset_class: str | None, data_kind: str, expected: str | None
    ) -> None:
        got = resolve_dataset(
            "tradestation_extended", symbol, asset_class=asset_class, data_kind=data_kind
        )
        assert got == expected

    def test_regular_routing_is_unchanged(self) -> None:
        assert resolve_dataset("tradestation", "SPY") == "spy_qqq_ladder_tradestation"
        assert resolve_dataset("tradestation", "AAPL") == "tradestation_cohort_1m"

    def test_other_ledgers_do_not_declare_it(self, tmp_path: Path) -> None:
        guard = LockboxGuard(tmp_path / "log.jsonl", ledger=FCE_LOCKBOX_LEDGER_V1)

        with pytest.raises(LockboxViolationError):
            guard.classify_read("tradestation_extended", "AAPL")


def _read(ds: DataService, view: str, start: date, end: date, purpose: str) -> pl.DataFrame:
    if view == "direct":
        return ds.load(
            "tradestation_extended", "SPY", "1m", start, end, purpose=purpose, arm_id="t"
        )
    return ds.load(
        "tradestation", "SPY", "1m", start, end, sessions="extended", purpose=purpose, arm_id="t"
    )


@pytest.mark.parametrize("view", ["extended", "direct"])
class TestWindowMatrix:
    """Each purpose and window through DataService, by view and by direct key."""

    def test_characterization_inside_the_window_is_admitted_and_logged(
        self, tmp_path: Path, view: str
    ) -> None:
        _extended_tree(tmp_path)
        ds = DataService(data_root=tmp_path)

        _read(ds, view, _s(), date(2025, 12, 31), "characterization")

        (entry,) = _log(tmp_path)
        assert (entry["dataset"], entry["ledger_version"]) == (
            EXTENDED_DATASET,
            "intraday_campaign_v1.3",
        )

    @pytest.mark.parametrize(
        ("purpose", "start", "end"),
        [
            ("characterization", None, date(2025, 6, 30)),  # starts the day before S
            ("characterization", date(2025, 6, 1), date(2026, 1, 2)),
            ("discovery", date(2025, 6, 1), date(2025, 6, 30)),
            ("validation", date(2025, 6, 1), date(2025, 6, 30)),
            ("forward_accrual", date(2025, 12, 31), date(2026, 1, 31)),
        ],
    )
    def test_refused(
        self, tmp_path: Path, view: str, purpose: str, start: date | None, end: date
    ) -> None:
        _extended_tree(tmp_path)
        ds = DataService(data_root=tmp_path)
        start = start or _s() - timedelta(days=1)

        with pytest.raises(LockboxViolationError):
            _read(ds, view, start, end, purpose)
        assert _log(tmp_path) == []

    def test_forward_accrual_from_2026_is_admitted(self, tmp_path: Path, view: str) -> None:
        _extended_tree(tmp_path)
        ds = DataService(data_root=tmp_path)

        _read(ds, view, date(2026, 1, 1), date(2026, 1, 31), "forward_accrual")

        assert [e["dataset"] for e in _log(tmp_path)] == [EXTENDED_DATASET]


class TestAllViewUnderTheEntry:
    """E12: the union view guards both datasets."""

    def test_characterization_is_refused_by_the_regular_dataset(self, tmp_path: Path) -> None:
        _regular_tree(tmp_path)
        _extended_tree(tmp_path)
        ds = DataService(data_root=tmp_path)

        with pytest.raises(LockboxViolationError):
            ds.load(
                "tradestation",
                "SPY",
                "1m",
                _s(),
                date(2025, 12, 31),
                sessions="all",
                purpose="characterization",
                arm_id="t",
            )


# --- Regular overlap on 2026-and-later sessions tolerates a sub-majority revision -----------
# Oracle record `oracle-tradestation-extended-backfill-e19-disposition-2026-11-29.md`, B9-B10.


def _session(day: date, regular: int, differing: int, *, volume_only: bool = False):
    """One session's fetch (pre, ``regular`` minutes, post) and its stored regular rows.

    The first ``differing`` fetched regular minutes differ from the stored ones, in
    close (or, with ``volume_only``, only in volume).
    """
    at = [
        datetime(day.year, day.month, day.day, 10, i, tzinfo=ET).astimezone(UTC)
        for i in range(regular)
    ]
    pre = datetime(day.year, day.month, day.day, 8, 0, tzinfo=ET).astimezone(UTC)
    post = datetime(day.year, day.month, day.day, 17, 0, tzinfo=ET).astimezone(UTC)
    stored = _bars(*at)
    revised = pl.col("timestamp").is_in(at[:differing])
    column, value = ("volume", 150.0) if volume_only else ("close", 1.15)
    fresh = stored.with_columns(
        pl.when(revised).then(value).otherwise(pl.col(column)).alias(column)
    )
    return pl.concat([_bars(pre), fresh, _bars(post)]), stored


JAN_2 = date(2026, 1, 2)  # the first 2026 session
DEC_31 = date(2025, 12, 31)


class TestRevisionTolerantOverlap:
    def test_just_below_half_differing_writes(self) -> None:
        fetched, stored = _session(JAN_2, 3, 1)

        extended, counts = split_extended(fetched, stored)

        assert extended.height == 2
        assert (counts.matched, counts.price_differing, counts.volume_only_differing) == (2, 1, 0)
        assert counts.hold is None

    def test_exactly_half_differing_blocks(self) -> None:
        fetched, stored = _session(JAN_2, 4, 2)

        with pytest.raises(ExtendedOverlapMismatchError) as caught:
            split_extended(fetched, stored)

        assert caught.value.counts.hold == "basis"
        assert (caught.value.counts.matched, caught.value.counts.price_differing) == (2, 2)

    def test_a_2025_session_with_one_differing_row_still_blocks(self) -> None:
        fetched, stored = _session(DEC_31, 4, 1)

        with pytest.raises(ExtendedOverlapMismatchError) as caught:
            split_extended(fetched, stored)

        assert caught.value.counts.hold == "differing"
        assert caught.value.counts.price_differing == 1

    def test_a_session_at_half_is_dropped_and_one_just_below_is_kept(self) -> None:
        sessions = [
            _session(date(2026, 6, 2), 4, 2),  # half: dropped
            _session(date(2026, 6, 3), 3, 1),  # just below half: kept
            _session(date(2026, 6, 4), 4, 0),
            _session(date(2026, 6, 5), 4, 0),
        ]  # 3 of 15 differ across the chunk: not the basis signature
        fetched = pl.concat([s[0] for s in sessions])
        stored = pl.concat([s[1] for s in sessions])

        extended, counts = split_extended(fetched, stored)

        days = set(
            extended.get_column("timestamp").dt.convert_time_zone("America/New_York").dt.date()
        )
        assert days == {date(2026, 6, 3), date(2026, 6, 4), date(2026, 6, 5)}
        assert counts.unverified_extended == 2
        assert (counts.matched, counts.price_differing, counts.hold) == (12, 3, None)

    def test_volume_only_differences_are_counted_apart(self) -> None:
        fetched, stored = _session(JAN_2, 3, 1, volume_only=True)

        _, counts = split_extended(fetched, stored)

        assert (counts.price_differing, counts.volume_only_differing) == (0, 1)

    def test_a_repeated_stored_stamp_with_differing_values_blocks(self) -> None:
        fetched, stored = _session(JAN_2, 4, 0)
        stored = pl.concat([stored, stored.head(1).with_columns(pl.lit(1.15).alias("close"))])

        with pytest.raises(ExtendedOverlapMismatchError) as caught:
            split_extended(fetched, stored)

        assert caught.value.counts.hold == "duplicate_stamp"

    def test_a_repeated_fetched_stamp_with_differing_values_reports_its_hold(self) -> None:
        fetched, stored = _session(JAN_2, 4, 0)
        fetched = pl.concat([fetched, fetched.head(1).with_columns(pl.lit(2.0).alias("close"))])

        with pytest.raises(DuplicateStampConflictError) as caught:
            split_extended(fetched, stored)

        assert caught.value.counts.hold == "duplicate_stamp"

    def test_no_2026_overlap_is_not_a_block(self) -> None:
        fetched, _ = _session(JAN_2, 2, 0)

        extended, counts = split_extended(fetched, _bars())

        assert extended.is_empty()
        assert (counts.fetch_only, counts.unverified_extended, counts.hold) == (2, 2, None)


class TestOverlapCountsReachTheLog:
    """The fetch path records and logs the counts whether or not the chunk is written."""

    def test_on_a_write(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        _regular_tree(tmp_path)
        ds = DataService(data_root=tmp_path)

        with caplog.at_level("INFO", logger="liq.data.service"):
            _fetch_extended(ds, _TradeStation(_bars(PRE, REG_A, POST)))

        assert ds.last_extended_counts is not None
        assert ds.last_extended_counts.matched == 1
        assert "matched=1 price_differing=0 volume_only_differing=0" in caplog.text

    def test_on_a_mismatch(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        _regular_tree(tmp_path)
        ds = DataService(data_root=tmp_path)
        provider = _TradeStation(pl.concat([_bars(PRE), _bars(REG_A, close=1.15)]))

        with (
            caplog.at_level("INFO", logger="liq.data.service"),
            pytest.raises(ExtendedOverlapMismatchError),
        ):
            _fetch_extended(ds, provider)

        assert ds.last_extended_counts is not None
        assert ds.last_extended_counts.hold == "differing"
        assert "matched=0 price_differing=1 volume_only_differing=0" in caplog.text
        assert "hold=differing" in caplog.text
