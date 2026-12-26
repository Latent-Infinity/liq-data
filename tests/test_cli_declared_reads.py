"""liq-data's own read tools go through ``DataService`` with a declared purpose.

Each tool must print exactly what it printed when it read the store directly,
and each read must now leave a ``dev_smoke`` entry, naming the tool, in the
lockbox usage log. The frames are hand-built mechanics fixtures, not market
evidence; the expected outputs under ``fixtures/cli_declared_reads/`` were
captured from the direct-read implementation on the same fixtures. One cell
differs by design: the ``info`` listing and ``health-report`` showed the key's
third segment (always ``bars``) as the timeframe and now show the timeframe.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest
from typer.testing import CliRunner

from liq.data.cli import app
from liq.data.cli_qa import app as qa_app
from liq.data.lockbox import USAGE_LOG_FILENAME
from liq.data.settings import get_settings
from liq.store import key_builder
from liq.store.parquet import ParquetStore

runner = CliRunner()
GOLDEN = Path(__file__).parent / "fixtures" / "cli_declared_reads"
ENV = {"COLUMNS": "200"}


def _bars(start: datetime, closes: list[float], *, skip: int | None = None) -> pl.DataFrame:
    stamps = [start + timedelta(minutes=i) for i in range(len(closes) + (skip is not None))]
    if skip is not None:
        del stamps[skip]
    return pl.DataFrame(
        {
            "timestamp": stamps,
            "open": closes,
            "high": [c + 1.0 for c in closes],
            "low": [c - 1.0 for c in closes],
            "close": closes,
            "volume": [10.0 * (i + 1) for i in range(len(closes))],
        }
    ).with_columns(pl.col("timestamp").dt.replace_time_zone("UTC"))


def _seed() -> Path:
    root = get_settings().data_root
    store = ParquetStore(str(root))
    start = datetime(2024, 3, 4, 23, 58)
    store.write(
        f"tradestation/{key_builder.bars('AAA', '1m')}", _bars(start, [1.0, 2.0, 3.0, 4.0], skip=2)
    )
    store.write(
        f"tradestation/{key_builder.bars('BBB', '1m')}", _bars(start, [1.5, 2.5, 3.5, 4.5, 5.5])
    )
    return root


def _log(root: Path) -> list[dict[str, object]]:
    path = root / USAGE_LOG_FILENAME
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# (golden name, CLI app, argv, arm id, reads logged)
CASES = [
    ("info_list", app, ["info"], "liq_data_info_cli", 2),
    ("info_symbol", app, ["info", "tradestation", "AAA"], "liq_data_info_cli", 1),
    ("stats", app, ["stats", "tradestation", "AAA"], "liq_data_info_cli", 1),
    ("validate", app, ["validate", "tradestation", "AAA"], "liq_data_validate_cli", 1),
    ("health_report", app, ["health-report"], "liq_data_validate_cli", 2),
    ("audit", app, ["audit", "tradestation", "AAA"], "liq_data_validate_cli", 1),
    (
        "compare",
        app,
        ["compare", "tradestation:AAA", "tradestation:BBB"],
        "liq_data_compare_cli",
        2,
    ),
    ("qa", qa_app, ["tradestation/AAA/bars/1m"], "liq_data_qa_cli", 1),
]


@pytest.mark.parametrize(("name", "cli", "argv", "arm_id", "reads"), CASES)
def test_output_unchanged_and_read_logged(
    name: str, cli: object, argv: list[str], arm_id: str, reads: int
) -> None:
    root = _seed()

    result = runner.invoke(cli, argv, env=ENV)  # ty: ignore[invalid-argument-type]

    assert result.exit_code == 0, result.output
    assert result.output == (GOLDEN / f"{name}.txt").read_text()
    entries = _log(root)
    assert len(entries) == reads
    assert {(e["purpose"], e["arm_id"]) for e in entries} == {("dev_smoke", arm_id)}


@pytest.mark.parametrize(("name", "cli", "argv", "arm_id", "reads"), CASES)
def test_research_purpose_is_refused_before_anything_is_read(
    name: str, cli: object, argv: list[str], arm_id: str, reads: int
) -> None:
    del arm_id, reads
    root = _seed()

    result = runner.invoke(cli, [*argv, "--purpose", "discovery"], env=ENV)  # ty: ignore[invalid-argument-type]

    assert _log(root) == []
    if name == "info_list":
        # The listing reports a failed key in that key's row, as it always has.
        assert result.exit_code == 0
        assert "Error" in result.output
    else:
        assert result.exit_code == 1
        assert "Read refused" in result.output


def test_missing_key_message_unchanged_and_nothing_logged() -> None:
    root = _seed()

    result = runner.invoke(app, ["info", "tradestation", "ZZZ"], env=ENV)

    assert result.exit_code == 1
    assert "Data not found: tradestation/ZZZ/bars/1m" in result.output
    assert _log(root) == []


@pytest.mark.parametrize(
    ("cli", "argv"),
    [
        (app, ["info"]),
        (app, ["info", "tradestation", "AAA", "-t", "1d"]),
        (app, ["stats", "tradestation", "AAA", "-t", "1d"]),
        (app, ["validate", "tradestation", "AAA", "-t", "1d"]),
        (app, ["health-report"]),
        (app, ["audit", "tradestation", "AAA", "-t", "1d"]),
        (app, ["compare", "tradestation:AAA", "tradestation:BBB", "-t", "1d"]),
        (qa_app, ["tradestation/AAA/bars/1d"]),
    ],
)
def test_reading_a_stored_aggregate_never_rewrites_it(cli: object, argv: list[str]) -> None:
    """A read tool must not trigger DataService's refresh of a stale aggregate.

    Unbounded ``DataService.load`` rebuilds a stored non-1m key from fresher 1m
    bars and overwrites it; the direct-read tools never wrote, so neither may
    the migrated ones.
    """
    root = _seed()
    store = ParquetStore(str(root))
    daily = _bars(datetime(2024, 3, 1), [1.0]).with_columns(pl.col("timestamp").dt.offset_by("-1d"))
    for symbol in ("AAA", "BBB"):
        store.write(f"tradestation/{key_builder.bars(symbol, '1d')}", daily)
    before = {p: p.read_bytes() for p in root.rglob("*.parquet") if "/bars/1d/" in str(p)}

    result = runner.invoke(cli, argv, env=ENV)  # ty: ignore[invalid-argument-type]

    after = {p: p.read_bytes() for p in root.rglob("*.parquet") if "/bars/1d/" in str(p)}
    assert result.exit_code == 0, result.output
    assert after == before
