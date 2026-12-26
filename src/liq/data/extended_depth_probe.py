"""How far back TradeStation serves extended-hours 1m minutes, and with which template.

A timestamp-only probe (Oracle record
``oracle-tradestation-extended-hours-storage-2026-11-24.md``, E7): every cell is
a ``DataService.probe_bar_coverage`` call that returns counts and New York
bar-end clock times, never a value. The sample and both selection rules are
fixed here, before the probe runs.

Run: ``uv run python -m liq.data.extended_depth_probe --out <file.json>``.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any

from liq.data.calendar import regular_sessions
from liq.data.providers.tradestation import TradeStationProvider

PROBE_ARM = "tradestation_ext_depth_probe"
TEMPLATES = ("Default", "USEQPre", "USEQPost", "USEQPreAndPost")
FIXED_SYMBOLS = ("SPY", "AAPL")
#: 0-based positions in the sorted, exclusion-filtered store symbol list.
POSITIONS = (100, 250, 400)
FIRST_YEAR, LAST_YEAR = 2010, 2025


@dataclass(frozen=True)
class ProbeCell:
    """One (symbol, session, template) probe: counts and clock times only."""

    symbol: str
    session: date
    template: str
    pre: int | None
    regular: int | None
    post: int | None
    earliest_bar_end_et: str | None
    latest_bar_end_et: str | None
    error: str | None = None


def probe_sessions(first_year: int = FIRST_YEAR, last_year: int = LAST_YEAR) -> list[date]:
    """The first XNYS session on or after 15 January and 15 July of each year."""
    if first_year < FIRST_YEAR or last_year > LAST_YEAR:
        raise ValueError(f"the probe span is fixed at {FIRST_YEAR}-{LAST_YEAR}")
    return [
        regular_sessions(date(year, month, 15), date(year, month, 31))[0]
        for year in range(first_year, last_year + 1)
        for month in (1, 7)
    ]


def store_symbols(data_root: Path) -> list[str]:
    """Symbols with a ``tradestation/<SYM>/bars/1m`` tree (directory names only)."""
    base = data_root / "tradestation"
    return sorted(p.parent.parent.name for p in base.glob("*/bars/1m") if p.is_dir())


def probe_symbols(listed: Iterable[str]) -> tuple[str, ...]:
    """SPY, AAPL and the symbols at :data:`POSITIONS` after the backfill exclusions."""
    eligible = sorted(
        s
        for s in listed
        if not s.startswith("@")
        and s.upper() not in TradeStationProvider.AMBIGUOUS_BARE_FUTURES_ROOTS
    )
    chosen = (*FIXED_SYMBOLS, *(eligible[i] for i in POSITIONS))
    if len(set(chosen)) != len(chosen):
        raise ValueError(f"probe sample collides with a fixed symbol: {chosen}")
    return chosen


def run_probe(
    ds: Any,
    symbols: Sequence[str],
    sessions: Sequence[date],
    templates: Sequence[str] = TEMPLATES,
) -> list[ProbeCell]:
    """Probe every cell; a failed cell is recorded by exception type, not raised."""
    cells = []
    for symbol in symbols:
        for session in sessions:
            for template in templates:
                try:
                    obs = ds.probe_bar_coverage(
                        "tradestation",
                        symbol,
                        session,
                        session,
                        timeframe="1m",
                        purpose="dev_smoke",
                        arm_id=PROBE_ARM,
                        asset_class="equity",
                        sessiontemplate=template,
                    )
                except Exception as exc:  # noqa: BLE001 -- recorded per cell, decided by the rules
                    cells.append(
                        ProbeCell(
                            symbol,
                            session,
                            template,
                            None,
                            None,
                            None,
                            None,
                            None,
                            type(exc).__name__,
                        )
                    )
                    continue
                cells.append(
                    ProbeCell(
                        symbol,
                        session,
                        template,
                        obs.pre_count,
                        obs.regular_count,
                        obs.post_count,
                        obs.earliest_bar_end_et,
                        obs.latest_bar_end_et,
                    )
                )
    return cells


def _totals(cells: Iterable[ProbeCell], template: str) -> tuple[int, int]:
    rows = [c for c in cells if c.template == template]
    return sum(c.pre or 0 for c in rows), sum(c.post or 0 for c in rows)


def _reproduces_default(cell: ProbeCell, default: ProbeCell | None) -> bool:
    """Same regular count when both served, or the same error type when both errored."""
    if default is None:
        return False
    if cell.error is None and default.error is None:
        return cell.regular is not None and cell.regular == default.regular
    return cell.error is not None and cell.error == default.error


def select_template(cells: Sequence[ProbeCell]) -> str | None:
    """The template that reproduces ``Default`` in every cell (same regular count, or
    the same error type where both errored) and whose pre and post totals are both
    the largest and non-zero; ``None`` when that does not resolve."""
    default = {(c.symbol, c.session): c for c in cells if c.template == "Default"}
    qualifying = [
        t
        for t in TEMPLATES[1:]
        if all(
            _reproduces_default(c, default.get((c.symbol, c.session)))
            for c in cells
            if c.template == t
        )
    ]
    if not qualifying:
        return None
    totals = {t: _totals(cells, t) for t in qualifying}
    best_pre = max(pre for pre, _ in totals.values())
    best_post = max(post for _, post in totals.values())
    winners = [t for t, (pre, post) in totals.items() if pre == best_pre and post == best_post]
    if len(winners) != 1 or best_pre == 0 or best_post == 0:
        return None
    return winners[0]


def _extended(cell: ProbeCell | None) -> tuple[int, int] | None:
    """``(pre, post)`` of a served cell; ``None`` for a missing or errored one."""
    if cell is None or cell.error is not None:
        return None
    return cell.pre or 0, cell.post or 0


def _session_holds(
    by_key: dict[tuple[str, date, str], ProbeCell],
    template: str,
    symbols: Sequence[str],
    session: date,
) -> bool:
    for symbol in symbols:
        counts = _extended(by_key.get((symbol, session, template)))
        if symbol in FIXED_SYMBOLS:
            if counts is None or min(counts) == 0:
                return False
            continue
        default = by_key.get((symbol, session, "Default"))
        if default is None:
            return False
        if default.error is not None or not default.regular:
            continue  # nothing was served that session, so it says nothing about depth
        if counts is None or sum(counts) == 0:
            return False
    return True


def select_start(
    cells: Sequence[ProbeCell],
    template: str,
    symbols: Sequence[str],
    sessions: Sequence[date],
) -> date | None:
    """The first January probe session from which, in every later declared session,
    the fixed liquid symbols carry both pre and post minutes and every other symbol
    with a served regular session carries some extended minute; ``None`` if none.

    This measures how far back extended minutes are served, not whether a thin
    name happened to trade outside regular hours on a sampled day."""
    missing = [s for s in FIXED_SYMBOLS if s not in symbols]
    if missing:
        raise ValueError(f"the start rule needs the fixed symbols {missing} in the sample")
    by_key = {(c.symbol, c.session, c.template): c for c in cells}
    ordered = sorted(sessions)  # declared, so a missing cell fails its session
    for i, session in enumerate(ordered):
        if session.month == 1 and all(
            _session_holds(by_key, template, symbols, later) for later in ordered[i:]
        ):
            return session
    return None


def _load_cells(path: Path) -> tuple[list[ProbeCell], list[str], list[date]]:
    record = json.loads(path.read_text())
    cells = [
        replace(ProbeCell(**c), session=date.fromisoformat(c["session"])) for c in record["cells"]
    ]
    return cells, record["symbols"], [date.fromisoformat(s) for s in record["sessions"]]


def reselect(path: Path) -> tuple[str | None, date | None]:
    """Apply the selection rules to a recorded probe output; no provider, no write."""
    cells, symbols, sessions = _load_cells(path)
    template = select_template(cells)
    return template, select_start(cells, template, symbols, sessions) if template else None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--reselect", type=Path, help="re-apply the rules to a recorded output")
    args = parser.parse_args(argv)
    if args.reselect is not None:
        template, start = reselect(args.reselect)
        print(f"template={template} start={start}")
        return 0
    from liq.data.service import DataService

    ds = DataService()
    symbols = probe_symbols(store_symbols(ds.data_root))
    sessions = probe_sessions()
    cells = run_probe(ds, symbols, sessions)
    template = select_template(cells)
    start = select_start(cells, template, symbols, sessions) if template else None
    record = {
        "arm_id": PROBE_ARM,
        "symbols": list(symbols),
        "sessions": [s.isoformat() for s in sessions],
        "templates": list(TEMPLATES),
        "selected_template": template,
        "selected_start": start.isoformat() if start else None,
        "cells": [asdict(c) | {"session": c.session.isoformat()} for c in cells],
    }
    args.out.write_text(json.dumps(record, indent=2) + "\n")
    print(
        f"template={template} start={start} cells={len(cells)} "
        f"errors={sum(c.error is not None for c in cells)}"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
