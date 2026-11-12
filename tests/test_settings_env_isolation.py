"""Settings built by a test never resolve the working directory's dotenv file.

``LiqDataSettings`` declares ``env_file=".env"``, which pydantic-settings resolves
against the cwd at every instantiation. The harness clears that default, so each
check records the ``env_file`` handed to the dotenv source through a spy that
opens no file and contributes no values.
"""

from pathlib import Path
from typing import Any

import pydantic_settings.main as settings_main
import pytest
from pydantic_settings import BaseSettings, DotEnvSettingsSource

from liq.data.service import DataService
from liq.data.settings import LiqDataSettings, get_settings

# Read at import, before any fixture touches the class config.
PRODUCTION_ENV_FILE = LiqDataSettings.model_config.get("env_file")


@pytest.fixture
def dotenv_paths(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """Record the ``env_file`` each settings build passes to its dotenv source."""
    recorded: list[object] = []

    class RecordingDotEnvSource(DotEnvSettingsSource):
        def __init__(
            self, settings_cls: type[BaseSettings], env_file: object = None, **kwargs: Any
        ) -> None:
            recorded.append(env_file)
            super().__init__(settings_cls, None, **kwargs)

        def __call__(self) -> dict[str, Any]:
            return {}

    monkeypatch.setattr(settings_main, "DotEnvSettingsSource", RecordingDotEnvSource)
    return recorded


def test_bare_settings_resolve_no_dotenv_path(dotenv_paths: list[object]) -> None:
    LiqDataSettings()
    assert dotenv_paths == [None]


def test_cached_settings_resolve_no_dotenv_path(dotenv_paths: list[object]) -> None:
    get_settings()
    assert dotenv_paths == [None]


def test_data_service_settings_resolve_no_dotenv_path(
    dotenv_paths: list[object], tmp_path: Path
) -> None:
    DataService(data_root=tmp_path)
    assert dotenv_paths == [None]


def test_subclass_defined_in_test_scope_resolves_no_dotenv_path(
    dotenv_paths: list[object],
) -> None:
    class LocalSettings(LiqDataSettings):
        pass

    LocalSettings()
    assert dotenv_paths == [None]


def test_production_default_is_the_cwd_dotenv() -> None:
    assert PRODUCTION_ENV_FILE == ".env"


def test_explicit_env_file_still_loads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    env_file = tmp_path / "neutral.envfile"
    env_file.write_text("LOG_LEVEL=DEBUG\n", encoding="utf-8")

    # Passed by mapping: ty synthesizes __init__ from fields and omits _env_file.
    explicit: dict[str, Any] = {"_env_file": env_file}

    assert LiqDataSettings(**explicit).log_level == "DEBUG"
