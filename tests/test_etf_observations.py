"""Real download labels and explicitly invalid metadata controls."""

import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from liq.data.etf_observations import (
    ETFDownloadObservation,
    ETFObservationRefusal,
    ETFSourceExcerpt,
    extract_download_observations,
)

FIXTURE = Path(__file__).parent / "fixtures" / "approved" / "etf_reset_pressure"


@pytest.fixture
def source() -> ETFSourceExcerpt:
    metadata = json.loads((FIXTURE / "downloads.json").read_text())
    metadata["content"] = (FIXTURE / "downloads.txt").read_text()
    return ETFSourceExcerpt.model_validate(metadata)


def test_real_download_labels_are_observations_without_fund_days(source: ETFSourceExcerpt) -> None:
    observations = extract_download_observations(source)
    assert [(row.kind, row.label, row.download_host) for row in observations] == [
        ("historical_nav", "Historical NAVs (.csv)", "accounts.profunds.com"),
        ("split_history", "Split History (.csv)", "accounts.profunds.com"),
    ]
    assert all(row.source == source for row in observations)
    assert all(row.fund_identity is None and row.exact_endpoint is None for row in observations)
    assert source.first_public_at is None and source.effective_from is None


def test_reviewed_normalization_keeps_semantics_without_renderer_syntax(
    source: ETFSourceExcerpt,
) -> None:
    normalized = (FIXTURE / "downloads-normalized.txt").read_text()
    metadata = json.loads((FIXTURE / "downloads-normalized.json").read_text())
    observed = ETFSourceExcerpt.model_validate(metadata | {"content": normalized})
    assert [
        (row.kind, row.label, row.download_host) for row in extract_download_observations(observed)
    ] == [(row.kind, row.label, row.download_host) for row in extract_download_observations(source)]
    assert observed.source_capture_sha256 == source.source_capture_sha256


def test_real_descriptors_refuse_scientific_eligibility(source: ETFSourceExcerpt) -> None:
    rows = extract_download_observations(source)
    assert len(rows) == 2
    for row in rows:
        with pytest.raises(ETFObservationRefusal, match="engineering_fixture_only"):
            row.require_scientific_eligibility()


def test_capture_does_not_backdate_public_availability(source: ETFSourceExcerpt) -> None:
    assert not source.observed_by(datetime(2024, 12, 31, tzinfo=UTC))
    assert not source.observed_by(source.retrieved_at - timedelta(microseconds=1))
    assert source.observed_by(source.retrieved_at)
    assert source.observed_by(source.retrieved_at + timedelta(days=1))


def test_later_revision_metadata_does_not_rewrite_prior_observation(
    source: ETFSourceExcerpt,
) -> None:
    # Invalid-control metadata models a later capture, not a claimed issuer correction.
    revised = ETFSourceExcerpt.model_validate(
        source.model_dump()
        | {
            "source_capture_sha256": "a" * 64,
            "supersedes_capture_sha256": source.source_capture_sha256,
            "retrieved_at": source.retrieved_at + timedelta(days=1),
        }
    )
    assert source.observed_by(source.retrieved_at)
    assert not revised.observed_by(source.retrieved_at)
    assert revised.observed_by(revised.retrieved_at)
    assert source.supersedes_capture_sha256 is None
    assert revised.first_public_at is None


@pytest.mark.parametrize("field", ["first_public_at", "effective_from"])
def test_unobserved_publication_or_effective_time_cannot_be_injected(
    source: ETFSourceExcerpt, field: str
) -> None:
    with pytest.raises(ValidationError):
        ETFSourceExcerpt.model_validate(source.model_dump() | {field: source.retrieved_at})


def test_naive_capture_and_decision_times_are_refused(source: ETFSourceExcerpt) -> None:
    with pytest.raises(ValidationError):
        ETFSourceExcerpt.model_validate(
            source.model_dump() | {"retrieved_at": source.retrieved_at.replace(tzinfo=None)}
        )
    with pytest.raises(ETFObservationRefusal, match="timezone_required"):
        source.observed_by(source.retrieved_at.replace(tzinfo=None))


def test_capture_timestamp_is_normalized_to_utc(source: ETFSourceExcerpt) -> None:
    observed = ETFSourceExcerpt.model_validate(
        source.model_dump() | {"retrieved_at": "2026-11-15T21:17:43-08:00"}
    )
    assert observed.retrieved_at == source.retrieved_at
    assert observed.retrieved_at.tzinfo is UTC


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("sha256", "0" * 64),
        ("source_capture_sha256", "invalid"),
        ("locator", " "),
        ("content", ""),
        ("source_url", "https://example.invalid/data-downloads"),
        ("representation", "original_html"),
        ("purpose", "SCIENTIFIC_INPUT"),
    ],
)
def test_invalid_provenance_is_refused(source: ETFSourceExcerpt, field: str, value: str) -> None:
    with pytest.raises(ValidationError):
        ETFSourceExcerpt.model_validate(source.model_dump() | {field: value})


def test_capture_cannot_supersede_itself(source: ETFSourceExcerpt) -> None:
    with pytest.raises(ValidationError, match="self_revision"):
        ETFSourceExcerpt.model_validate(
            source.model_dump() | {"supersedes_capture_sha256": source.source_capture_sha256}
        )


@pytest.mark.parametrize("field", ["nav", "assets", "shares", "flow", "reset", "split_factor"])
def test_quantities_are_not_part_of_descriptor_contract(
    source: ETFSourceExcerpt, field: str
) -> None:
    with pytest.raises(ValidationError):
        ETFSourceExcerpt.model_validate(source.model_dump() | {field: "INVALID_CONTROL"})


def test_observation_must_match_source_label_and_host(source: ETFSourceExcerpt) -> None:
    row = extract_download_observations(source)[0]
    for changes in (
        {"label": "Split History (.csv)"},
        {"download_host": "example.invalid"},
        {"kind": "flow"},
        {"fund_identity": "SSO"},
        {"exact_endpoint": "https://accounts.profunds.com/unobserved.csv"},
    ):
        with pytest.raises(ValidationError):
            ETFDownloadObservation.model_validate(row.model_dump() | changes)


def test_split_descriptor_is_not_a_flow_observation(source: ETFSourceExcerpt) -> None:
    split = extract_download_observations(source)[1]
    assert split.kind == "split_history"
    with pytest.raises(ValidationError):
        ETFDownloadObservation.model_validate(split.model_dump() | {"kind": "flow"})


def test_missing_download_passage_is_refused(source: ETFSourceExcerpt) -> None:
    content = source.content.splitlines()[0] + "\n"
    with pytest.raises(ValidationError, match="reviewed_descriptor_absent"):
        ETFSourceExcerpt.model_validate(
            source.model_dump()
            | {"content": content, "sha256": hashlib.sha256(content.encode()).hexdigest()}
        )
    subset = ETFSourceExcerpt.model_validate(
        source.model_dump()
        | {
            "content": content,
            "sha256": hashlib.sha256(content.encode()).hexdigest(),
            "reviewed_labels": ["Historical NAVs (.csv)"],
        }
    )
    rows = extract_download_observations(subset)
    assert len(rows) == 1 and rows[0].kind == "historical_nav"
    with pytest.raises(ValidationError, match="descriptor_source_mismatch"):
        ETFDownloadObservation.model_validate(
            rows[0].model_dump() | {"kind": "split_history", "label": "Split History (.csv)"}
        )


@pytest.mark.parametrize("mutation", ["duplicate", "invalid_descriptor_control"])
def test_rehashed_invalid_excerpt_remains_refused(source: ETFSourceExcerpt, mutation: str) -> None:
    metadata = source.model_dump()
    if mutation == "duplicate":
        metadata["reviewed_labels"] = [source.reviewed_labels[0]] * 2
    else:
        metadata["content"] = mutation
        metadata["sha256"] = hashlib.sha256(mutation.encode()).hexdigest()
    with pytest.raises(ValidationError):
        ETFSourceExcerpt.model_validate(metadata)
