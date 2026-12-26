import hashlib
import json
from datetime import date
from decimal import Decimal, localcontext
from pathlib import Path

import pytest
from pydantic import ValidationError

from liq.data.fundamentals.observations import (
    FundamentalObservation,
    ObservationRefusal,
    reconcile_reported_quarter,
)

FIXTURES = Path(__file__).parents[1] / "fixtures" / "approved" / "cash_conversion"


def observation(name: str) -> FundamentalObservation:
    packet = json.loads((FIXTURES / "observations.json").read_text())
    return FundamentalObservation.model_validate(packet["records"][name])


def test_fixture_provenance_and_permitted_dates() -> None:
    packet = json.loads((FIXTURES / "observations.json").read_text())
    assert packet["usage"] == "ENGINEERING_FIXTURE_ONLY"
    for source in packet["files"]:
        assert (
            hashlib.sha256((FIXTURES / source["path"]).read_bytes()).hexdigest() == source["sha256"]
        )
    for record in packet["records"].values():
        parsed = FundamentalObservation.model_validate(record)
        assert parsed.availability_date <= date(2024, 12, 31)
        assert parsed.period_end <= date(2024, 12, 31)
        assert parsed.source.sha256 in {source["sha256"] for source in packet["files"]}


def test_quarter_matches_reported_source_and_keeps_all_provenance() -> None:
    current, prior, reported = (
        observation(f"msft_{part}") for part in ("current", "prior", "quarter")
    )

    result = reconcile_reported_quarter(current, prior, reported)

    assert result.value_usd == Decimal("11173000000")
    assert result.availability_date == date(2023, 1, 24)
    assert result.inputs == (current, prior, reported)
    assert tuple(item.context_precision for item in result.inputs) == (
        "aggregate_period",
        "aggregate_period",
        "table_header",
    )


def test_held_apart_nvda_discrepancy_is_refused_without_tolerance() -> None:
    current, prior, reported = (
        observation(f"nvda_{part}") for part in ("current", "prior", "quarter")
    )

    with pytest.raises(ObservationRefusal) as error:
        reconcile_reported_quarter(current, prior, reported)

    assert error.value.reason == "quarter_mismatch"
    assert error.value.derived == Decimal("2248000000")
    assert error.value.reported == Decimal("2249000000")
    assert "quarter_mismatch" in str(error.value)


@pytest.mark.parametrize("name", ["msft_assets", "msft_net_income"])
def test_assets_and_income_preserve_scale_and_source_precision(name: str) -> None:
    result = observation(name)

    assert result.scale == 6
    assert result.precision == "rounded_millions"
    assert result.context_precision == "table_header"


@pytest.mark.parametrize(
    "field,value",
    [
        ("cik", "0000000000"),
        ("accession_number", "invalid"),
        ("unit", "EUR"),
        ("value", "NaN"),
        ("value", "Infinity"),
        ("scale", 100),
        ("scale", True),
        ("context_scope", "ambiguous"),
        ("context_precision", "unknown"),
        ("period_start", "2023-01-01"),
        ("availability_date", "2022-01-01"),
        ("unexpected", "ignored"),
        ("form", "10-Q/A"),
    ],
)
def test_invalid_mutations_are_rejected(field: str, value: str | int | bool) -> None:
    payload = observation("msft_current").model_dump(mode="json")
    payload[field] = value

    with pytest.raises(ValidationError):
        FundamentalObservation.model_validate(payload)


@pytest.mark.parametrize(
    "field", ["source", "availability_date", "context_precision", "precision", "period_start"]
)
def test_missing_required_metadata_is_rejected(field: str) -> None:
    payload = observation("msft_current").model_dump(mode="json")
    del payload[field]

    with pytest.raises(ValidationError):
        FundamentalObservation.model_validate(payload)


@pytest.mark.parametrize(
    "field,value", [("locator", " "), ("sha256", "bad"), ("url", "file:///secret")]
)
def test_invalid_source_metadata_is_rejected(field: str, value: str) -> None:
    payload = observation("msft_current").model_dump(mode="json")
    payload["source"][field] = value

    with pytest.raises(ValidationError):
        FundamentalObservation.model_validate(payload)


@pytest.mark.parametrize("vintage", ["comparative", "amended"])
def test_nonoriginal_vintages_remain_representable_but_cannot_be_subtracted(vintage: str) -> None:
    payload = observation("msft_prior").model_dump(mode="json")
    payload["vintage"] = vintage
    if vintage == "amended":
        payload["form"] = "10-Q/A"
    prior = FundamentalObservation.model_validate(payload)

    with pytest.raises(ObservationRefusal) as error:
        reconcile_reported_quarter(observation("msft_current"), prior, observation("msft_quarter"))

    assert error.value.reason == "non_original"


@pytest.mark.parametrize(
    "part,field,value",
    [
        ("prior", "period_start", "2022-06-30"),
        ("prior", "period_end", "2022-12-31"),
        ("prior", "cik", "0001045810"),
        ("prior", "concept", "NetIncomeLoss"),
        ("quarter", "period_start", "2022-10-02"),
        ("quarter", "period_end", "2022-12-30"),
        ("quarter", "kind", "cumulative"),
    ],
)
def test_incompatible_period_or_identity_is_refused(part: str, field: str, value: str) -> None:
    records = {key: observation(f"msft_{key}") for key in ("current", "prior", "quarter")}
    payload = records[part].model_dump(mode="json")
    payload[field] = value
    payload["availability_date"] = "2023-01-24"
    records[part] = FundamentalObservation.model_validate(payload)

    with pytest.raises(ObservationRefusal):
        reconcile_reported_quarter(records["current"], records["prior"], records["quarter"])


@pytest.mark.parametrize(
    "field,value",
    [("value", "0"), ("value", "-1"), ("period_start", "2022-01-01"), ("kind", "quarter")],
)
def test_invalid_asset_observation_is_rejected(field: str, value: str) -> None:
    payload = observation("msft_assets").model_dump(mode="json")
    payload[field] = value

    with pytest.raises(ValidationError):
        FundamentalObservation.model_validate(payload)


def test_arithmetic_is_independent_of_ambient_decimal_precision() -> None:
    current, prior, reported = (
        observation(f"msft_{part}") for part in ("current", "prior", "quarter")
    )

    with localcontext() as context:
        context.prec = 3
        result = reconcile_reported_quarter(current, prior, reported)

    assert result.value_usd == Decimal("11173000000")
