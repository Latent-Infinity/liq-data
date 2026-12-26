"""The TradeStation extended-hours depth probe: sample and pre-declared rules (E7).

Selection rules are exercised on hand-built count cells; no market data.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from liq.data.extended_depth_probe import (
    PROBE_ARM,
    TEMPLATES,
    ProbeCell,
    main,
    probe_sessions,
    probe_symbols,
    run_probe,
    select_start,
    select_template,
    store_symbols,
)


def _cell(symbol: str, session: date, template: str, pre: int, reg: int, post: int) -> ProbeCell:
    return ProbeCell(symbol, session, template, pre, reg, post, None, None)


class TestSample:
    def test_sessions_are_first_on_or_after_jan_and_jul_15(self) -> None:
        sessions = probe_sessions(2024, 2025)

        # 2024-01-15 is MLK day; 2024-07-15 a Monday; 2025-01-15 Wed; 2025-07-15 Tue.
        assert sessions == [
            date(2024, 1, 16),
            date(2024, 7, 15),
            date(2025, 1, 15),
            date(2025, 7, 15),
        ]

    def test_default_span_is_2010_to_2025(self) -> None:
        sessions = probe_sessions()

        assert len(sessions) == 32
        assert sessions[0].year == 2010
        assert sessions[-1].year == 2025

    def test_symbols_are_spy_aapl_and_three_positions_after_exclusions(self) -> None:
        listed = ["@ES", "CL", "ES", *(f"S{i:03d}" for i in range(500))]

        assert probe_symbols(listed) == ("SPY", "AAPL", "S100", "S250", "S400")

    def test_fixed_symbols_are_not_counted_twice(self) -> None:
        listed = sorted(["SPY", "AAPL", *(f"S{i:03d}" for i in range(500))])

        symbols = probe_symbols(listed)

        assert symbols[:2] == ("SPY", "AAPL")
        assert len(set(symbols)) == 5

    def test_store_symbols_lists_only_1m_trees(self, tmp_path: Path) -> None:
        for name, timeframe in [("AAPL", "1m"), ("MSFT", "1d"), ("SPY", "1m")]:
            (tmp_path / "tradestation" / name / "bars" / timeframe).mkdir(parents=True)

        assert store_symbols(tmp_path) == ["AAPL", "SPY"]


def _err(symbol: str, session: date, template: str, error: str = "ProviderError") -> ProbeCell:
    return ProbeCell(symbol, session, template, None, None, None, None, None, error)


D = date(2024, 1, 16)


def _four(symbol: str = "SPY", session: date = D) -> list[ProbeCell]:
    return [
        _cell(symbol, session, "Default", 0, 390, 0),
        _cell(symbol, session, "USEQPre", 300, 390, 0),
        _cell(symbol, session, "USEQPost", 0, 390, 200),
        _cell(symbol, session, "USEQPreAndPost", 300, 390, 200),
    ]


def _replace(cells: list[ProbeCell], template: str, cell: ProbeCell) -> list[ProbeCell]:
    return [cell if c.template == template else c for c in cells]


class TestTemplateRule:
    def test_picks_the_template_matching_default_regular_with_most_pre_and_post(self) -> None:
        assert select_template(_four()) == "USEQPreAndPost"

    def test_a_symbol_erroring_identically_under_every_template_does_not_disqualify(self) -> None:
        cells = _four() + [_err("SNOW", D, t) for t in TEMPLATES]

        assert select_template(cells) == "USEQPreAndPost"

    def test_regular_mismatch_disqualifies(self) -> None:
        cells = _replace(
            _four(), "USEQPreAndPost", _cell("SPY", D, "USEQPreAndPost", 300, 389, 200)
        )

        assert select_template(cells) is None  # pre and post maxima now split

    def test_template_error_where_default_served_disqualifies(self) -> None:
        cells = _replace(_four(), "USEQPreAndPost", _err("SPY", D, "USEQPreAndPost"))

        assert select_template(cells) is None

    def test_template_count_where_default_errored_disqualifies(self) -> None:
        cells = _replace(_four(), "Default", _err("SPY", D, "Default"))

        assert select_template(cells) is None

    def test_differing_error_types_disqualify(self) -> None:
        cells = _four() + [_err("SNOW", D, t) for t in TEMPLATES]
        cells = [
            _err("SNOW", D, "USEQPreAndPost", "TimeoutError")
            if (c.symbol, c.template) == ("SNOW", "USEQPreAndPost")
            else c
            for c in cells
        ]

        assert select_template(cells) is None

    def test_a_missing_default_cell_disqualifies(self) -> None:
        cells = [c for c in _four() if c.template != "Default"]

        assert select_template(cells) is None

    def test_a_tie_on_totals_is_unresolved(self) -> None:
        cells = _replace(_four(), "USEQPre", _cell("SPY", D, "USEQPre", 300, 390, 200))

        assert select_template(cells) is None

    def test_a_unique_winner_with_no_post_minutes_is_unresolved(self) -> None:
        cells = [
            _cell("SPY", D, "Default", 0, 390, 0),
            _cell("SPY", D, "USEQPre", 300, 390, 0),
            _cell("SPY", D, "USEQPost", 0, 389, 200),
            _cell("SPY", D, "USEQPreAndPost", 300, 389, 200),
        ]

        assert select_template(cells) is None

    def test_unresolved_when_no_extended_minutes(self) -> None:
        cells = [_cell("SPY", D, t, 0, 390, 0) for t in TEMPLATES]

        assert select_template(cells) is None


class TestStartRule:
    """Depth: the fixed liquid symbols carry pre and post; others need any extended minute
    on a session where Default served regular minutes."""

    SYMBOLS = ("SPY", "AAPL", "THIN")

    def _grid(self, sessions: list[date], **overrides: tuple[int, int, int] | str) -> list:
        """Default (0, 390, 0) and template T (5, 390, 5) for every symbol and session;
        ``overrides`` maps ``"SYM_YYYYMMDD"`` (or ``"SYM_YYYYMMDD_Default"``) to counts
        or an error type."""
        cells = []
        for symbol in self.SYMBOLS:
            for d in sessions:
                for template, counts in (("Default", (0, 390, 0)), ("T", (5, 390, 5))):
                    key = f"{symbol}_{d:%Y%m%d}" + ("_Default" if template == "Default" else "")
                    value = overrides.get(key, counts)
                    if isinstance(value, str):
                        cells.append(_err(symbol, d, template, value))
                    else:
                        cells.append(_cell(symbol, d, template, *value))
        return cells

    def _start(self, cells: list, sessions: list[date]) -> date | None:
        return select_start(cells, "T", self.SYMBOLS, sessions)

    def test_all_served_starts_at_the_first_january(self) -> None:
        sessions = probe_sessions(2010, 2012)
        assert self._start(self._grid(sessions), sessions) == date(2010, 1, 15)

    def test_thin_symbol_without_pre_but_with_post_does_not_bind(self) -> None:
        sessions = probe_sessions(2010, 2012)
        cells = self._grid(sessions, THIN_20110715=(0, 390, 3))
        assert self._start(cells, sessions) == date(2010, 1, 15)

    def test_thin_symbol_with_no_extended_minute_binds(self) -> None:
        sessions = probe_sessions(2010, 2012)
        cells = self._grid(sessions, THIN_20110715=(0, 390, 0))
        assert self._start(cells, sessions) == date(2012, 1, 17)

    def test_default_errored_and_zero_regular_sessions_are_skipped(self) -> None:
        sessions = probe_sessions(2010, 2012)
        cells = self._grid(
            sessions,
            THIN_20100115_Default="ProviderError",
            THIN_20100115="ProviderError",
            THIN_20110715_Default=(0, 0, 0),
            THIN_20110715=(0, 0, 0),
        )
        assert self._start(cells, sessions) == date(2010, 1, 15)

    def test_fixed_symbol_without_pre_binds(self) -> None:
        sessions = probe_sessions(2010, 2012)
        cells = self._grid(sessions, SPY_20110715=(0, 390, 5))
        assert self._start(cells, sessions) == date(2012, 1, 17)

    def test_template_error_where_default_served_binds(self) -> None:
        sessions = probe_sessions(2010, 2012)
        cells = self._grid(sessions, THIN_20110715="ProviderError")
        assert self._start(cells, sessions) == date(2012, 1, 17)

    def test_a_missing_required_cell_binds(self) -> None:
        sessions = probe_sessions(2010, 2012)
        cells = [
            c
            for c in self._grid(sessions)
            if (c.symbol, c.session, c.template) != ("THIN", date(2011, 7, 15), "T")
        ]
        assert self._start(cells, sessions) == date(2012, 1, 17)

    def test_a_missing_default_cell_for_a_thin_symbol_binds(self) -> None:
        sessions = probe_sessions(2010, 2012)
        cells = [
            c
            for c in self._grid(sessions)
            if (c.symbol, c.session, c.template) != ("THIN", date(2011, 7, 15), "Default")
        ]
        assert self._start(cells, sessions) == date(2012, 1, 17)

    def test_a_failure_in_the_last_january_is_none(self) -> None:
        sessions = probe_sessions(2010, 2012)
        cells = self._grid(sessions, SPY_20120117=(5, 390, 0))
        assert self._start(cells, sessions) is None

    def test_fixed_symbols_must_be_in_the_sample(self) -> None:
        sessions = probe_sessions(2010, 2011)
        with pytest.raises(ValueError, match="SPY"):
            select_start([], "T", ("THIN",), sessions)


class TestReselect:
    FIXTURE = Path(__file__).parent / "fixtures" / "extended_probe_reselect.json"

    def test_applies_the_rules_to_a_recorded_output_without_any_provider(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        before = self.FIXTURE.read_bytes()
        with patch("liq.data.service.DataService", side_effect=AssertionError("constructed")):
            assert main(["--reselect", str(self.FIXTURE)]) == 0

        assert capsys.readouterr().out.strip() == "template=USEQPreAndPost start=2010-01-15"
        assert self.FIXTURE.read_bytes() == before


class TestRun:
    def test_every_cell_is_a_declared_template_probe(self) -> None:
        ds = MagicMock()
        ds.probe_bar_coverage.return_value.pre_count = 1
        ds.probe_bar_coverage.return_value.regular_count = 2
        ds.probe_bar_coverage.return_value.post_count = 3
        ds.probe_bar_coverage.return_value.earliest_bar_end_et = "04:01"
        ds.probe_bar_coverage.return_value.latest_bar_end_et = "20:00"

        cells = run_probe(ds, ("SPY",), [date(2024, 1, 16)], ("Default", "USEQPre"))

        assert [(c.template, c.pre, c.regular, c.post) for c in cells] == [
            ("Default", 1, 2, 3),
            ("USEQPre", 1, 2, 3),
        ]
        kwargs = ds.probe_bar_coverage.call_args.kwargs
        assert kwargs["purpose"] == "dev_smoke"
        assert kwargs["arm_id"] == PROBE_ARM
        assert kwargs["sessiontemplate"] == "USEQPre"

    def test_a_failed_cell_is_recorded_not_raised(self) -> None:
        ds = MagicMock()
        ds.probe_bar_coverage.side_effect = RuntimeError("boom")

        (cell,) = run_probe(ds, ("SPY",), [date(2024, 1, 16)], ("Default",))

        assert cell.error == "RuntimeError"
        assert cell.pre is None


def test_templates_are_the_four_declared() -> None:
    assert TEMPLATES == ("Default", "USEQPre", "USEQPost", "USEQPreAndPost")


@pytest.mark.parametrize("bad", [2009, 2026])
def test_probe_span_is_bounded(bad: int) -> None:
    with pytest.raises(ValueError, match="2010"):
        probe_sessions(bad, bad)
