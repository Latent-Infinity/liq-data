"""Pytest fixtures for liq.data tests."""

import hashlib
import shutil
from collections.abc import Iterator, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import cast

import polars as pl
import pytest

from liq.data.providers.base import PRICE_DTYPE, VOLUME_DTYPE
from liq.store import ParquetStore, key_builder


def _noop_persist_env_value(*_args: object, **_kwargs: object) -> None:
    return None


@pytest.fixture(autouse=True)
def _hermetic_data_root(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[None]:
    """Point the default data root at a throwaway directory for every test.

    ``DATA_ROOT`` in the developer's ``.env`` names the real store, so a test
    that constructs ``DataService()`` without an explicit ``data_root`` reads
    and writes there. Its declared reads then append to the production lockbox
    usage ledger, which makes that ledger's entry counts, date ranges and arm
    coverage a function of how often somebody ran the suite rather than of
    research activity. The ledger is append-only by design and cannot be
    cleaned up afterwards, so the isolation has to happen before the write.

    An environment variable is used rather than a patch of ``LiqDataSettings``
    because it is the same channel production configuration travels through, so
    nothing in the settings chain is bypassed by the test harness. The cached
    settings and store are cleared on both sides of the test so neither a
    previously cached real root leaks in nor a temporary root leaks out.

    Tests marked ``realdata`` deliberately resolve against the real store and
    are exempt; they are opt-in behind ``RUN_REALDATA=1``.
    """
    import liq.data.settings as _settings

    if request.node.get_closest_marker("realdata") is not None:
        yield
        return

    monkeypatch.setenv("DATA_ROOT", str(tmp_path_factory.mktemp("hermetic_data_root")))
    _settings.get_settings.cache_clear()
    _settings.get_store.cache_clear()
    try:
        yield
    finally:
        _settings.get_settings.cache_clear()
        _settings.get_store.cache_clear()


@pytest.fixture(autouse=True)
def _no_implicit_dotenv(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """Stop settings built by a test from parsing the working directory's ``.env``.

    ``LiqDataSettings`` declares ``env_file=".env"``, which pydantic-settings
    resolves against the cwd at every instantiation, so a test that builds
    settings without ``_env_file=None`` loads the developer's credentials and
    configuration into the test process. Clearing the class default covers bare
    ``LiqDataSettings()``, ``get_settings()``, ``DataService()`` and subclasses
    defined while it is applied, and an explicit ``_env_file=`` still loads. It
    reaches neither child processes nor subclasses created at import time.

    Tests marked ``realdata`` are exempt, as for ``_hermetic_data_root``.
    """
    import liq.data.settings as _settings

    if request.node.get_closest_marker("realdata") is not None:
        yield
        return

    # SettingsConfigDict is a TypedDict, which setitem's Mapping[K, V] cannot express.
    config = cast(dict[str, object], _settings.LiqDataSettings.model_config)
    monkeypatch.setitem(config, "env_file", None)
    _settings.get_settings.cache_clear()
    try:
        yield
    finally:
        _settings.get_settings.cache_clear()


@pytest.fixture(autouse=True)
def _block_real_env_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent any test from writing the developer's real .env file.

    A provider that mocks the OAuth refresh endpoint will receive a fake
    rotated refresh token and, under the default
    ``tradestation_persist_refresh_token=True`` setting, will call
    ``persist_env_value`` to write it. That's destructive in a dev shell
    where the real ``.env`` is on disk - the user has already lost a
    working refresh token to this exact path. Hard-block at the
    test-isolation layer.
    """
    import liq.data.settings as _settings

    monkeypatch.setattr(_settings, "persist_env_value", _noop_persist_env_value)


@pytest.fixture
def approved_bars(tmp_path: Path) -> Mapping[str, pl.DataFrame]:
    fixture_root = Path(__file__).parent / "fixtures/approved/ingestion"
    store_root = tmp_path / "approved_source"
    frames: dict[str, pl.DataFrame] = {}
    for symbol, filename, digest, size, rows, first, last in (
        (
            "KHC",
            "khc_20230421-20230424.parquet",
            "d4479cdb37c33a93fd445f4311c9b773de3fee95fd619903bb06fd90234afb30",
            6633,
            449,
            "2023-04-21T19:01:00+00:00",
            "2023-04-24T20:00:00+00:00",
        ),
        (
            "PCAR",
            "pcar_20241021-20241022.parquet",
            "f9aae36d6f4d7ebb5e4580f134c51e9a991d74498066b5aab9ed19d269982003",
            14643,
            779,
            "2024-10-21T13:31:00+00:00",
            "2024-10-22T20:00:00+00:00",
        ),
    ):
        source = fixture_root / filename
        content = source.read_bytes()
        assert len(content) == size
        assert hashlib.sha256(content).hexdigest() == digest
        key = f"tradestation/{key_builder.bars(symbol, '1m')}"
        target = store_root / key / "approved.parquet"
        target.parent.mkdir(parents=True)
        shutil.copyfile(source, target)
        frame = ParquetStore(str(store_root)).read(key)
        assert frame.schema == {
            "timestamp": pl.Datetime("us", "UTC"),
            "open": PRICE_DTYPE,
            "high": PRICE_DTYPE,
            "low": PRICE_DTYPE,
            "close": PRICE_DTYPE,
            "volume": VOLUME_DTYPE,
        }
        assert frame.height == rows
        timestamps = frame.get_column("timestamp")
        assert timestamps.is_sorted() and timestamps.null_count() == 0
        assert timestamps.min() == datetime.fromisoformat(first)
        assert timestamps.max() == datetime.fromisoformat(last)
        frames[symbol] = frame.head(3)
    return frames


@pytest.fixture
def sample_bars_data(approved_bars: Mapping[str, pl.DataFrame]) -> list[dict]:
    return approved_bars["KHC"].to_dicts()


@pytest.fixture
def sample_bars_df(approved_bars: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
    return approved_bars["KHC"].head(2)


@pytest.fixture
def sample_instruments_df() -> pl.DataFrame:
    """Provide sample instruments DataFrame."""
    return pl.DataFrame(
        {
            "symbol": ["EUR_USD", "GBP_USD", "USD_JPY"],
            "name": ["Euro/US Dollar", "British Pound/US Dollar", "US Dollar/Japanese Yen"],
            "asset_class": ["forex", "forex", "forex"],
            "base_currency": ["EUR", "GBP", "USD"],
            "quote_currency": ["USD", "USD", "JPY"],
        }
    )
