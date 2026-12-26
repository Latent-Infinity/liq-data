"""Only the store layer reads parquet; everything else reads through ``DataService``.

A read that bypasses ``DataService`` declares no purpose and leaves no lockbox
usage-log entry. This scans ``src/liq/data`` for calls that read stored
parquet -- a read method on anything named ``*store*``, or a polars/pyarrow
parquet reader -- and fails on any module outside the allow-list below.
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "liq" / "data"
STORE_READS = {"read", "read_latest", "get_date_range", "iter_batches", "scan"}
PARQUET_READS = {"read_parquet", "scan_parquet", "read_table", "ParquetFile", "dataset"}

#: Module -> why it may read parquet without ``DataService``. Every entry must
#: still read directly (checked below), so a migrated module drops off the list.
ALLOWED: dict[str, str] = {
    "service.py": "the store layer itself: DataService owns the guarded reads",
    "manifest.py": "its own coverage-manifest file, not stored bars",
    "universes.py": "constituent snapshot files, not stored bars",
    "instruments.py": "the instruments/<provider> instrument list, not stored bars",
    "providers/databento.py": "the persisted Databento symbology table, not stored bars",
    "updater.py": (
        "IncrementalUpdater reads only first/last dates (get_date_range) of a legacy "
        "'<asset_class>/<symbol>' key on an injected store; DataService has no "
        "declared date-range read, reported as an API gap"
    ),
}


def _named_store(node: ast.expr) -> bool:
    if isinstance(node, ast.Name):
        return "store" in node.id.lower()
    if isinstance(node, ast.Attribute):
        return "store" in node.attr.lower()
    if isinstance(node, ast.Call):
        return _named_store(node.func)
    return False


def _direct_reads(path: Path) -> list[int]:
    lines = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            if attr in PARQUET_READS or (attr in STORE_READS and _named_store(node.func.value)):
                lines.append(node.lineno)
    return sorted(lines)


def _offenders() -> dict[str, list[int]]:
    found = {str(p.relative_to(SRC)): _direct_reads(p) for p in sorted(SRC.rglob("*.py"))}
    return {module: lines for module, lines in found.items() if lines}


def test_no_module_outside_the_store_layer_reads_parquet_directly() -> None:
    unexpected = {m: lines for m, lines in _offenders().items() if m not in ALLOWED}
    assert unexpected == {}, f"direct parquet reads outside DataService: {unexpected}"


def test_allow_list_has_no_stale_entries() -> None:
    assert set(ALLOWED) - set(_offenders()) == set()


def test_scanner_detects_a_direct_store_read(tmp_path: Path) -> None:
    probe = tmp_path / "probe.py"
    probe.write_text(
        "store = get_store()\ndf = store.read('k')\nx = get_store().get_date_range('k')\n"
    )
    assert _direct_reads(probe) == [2, 3]
