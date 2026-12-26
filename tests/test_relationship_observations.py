"""Real rendered disclosures; metadata changes are invalid rejection controls."""

import json
from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError

from liq.data.relationship_observations import (
    RelationshipObservation,
    RelationshipRefusal,
    RelationshipSource,
)

FIXTURES = Path(__file__).parent / "fixtures/approved/customer_supplier"
EVENT = "https://investor.gm.com/events/event-details/general-motors-company-q1-2020-earnings-conference-call"


def source(name: str) -> RelationshipSource:
    metadata = json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))
    return RelationshipSource(
        **metadata["source"], content=(FIXTURES / f"{name}.txt").read_text(encoding="utf-8")
    )


@pytest.mark.parametrize("name", ["aptv-2019", "bwa-2019", "aptv-2020", "bwa-2020"])
def test_reviewed_real_customer_mentions_preserve_source_and_unknowns(name: str) -> None:
    # Given independently retained real names and their source representation.
    record = source(name)
    expected = json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))
    # When each reviewed literal customer mention is recorded.
    observations = [
        RelationshipObservation(source=record, customer_literal=literal)
        for literal in expected["provenance"]["expected_customers"]
    ]
    # Then neither entity identity, intervals nor availability is inferred.
    assert [row.customer_literal for row in observations] == expected["provenance"][
        "expected_customers"
    ]
    assert all(row.source == record for row in observations)
    assert all(
        row.customer_entity_id is None and row.effective_from is None for row in observations
    )
    assert all(row.effective_until is None and row.first_public_at is None for row in observations)
    assert all(row.direction == "supplier_to_customer" for row in observations)


def test_changed_source_content_refuses_before_observation() -> None:
    # Given a valid real excerpt, with its content changed as an invalid control.
    payload = source("aptv-2019").model_dump()
    payload["content"] += "\nINVALID MUTATION\n"
    # When the changed representation crosses the boundary.
    with pytest.raises(ValidationError, match="source_digest_mismatch"):
        # Then its original digest cannot validate the changed bytes.
        RelationshipSource.model_validate(payload)


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("sha256", "0" * 64),
        ("source_url", "https://example.com/report.htm"),
        (
            "source_url",
            "https://www.sec.gov/Archives/edgar/data/1521332/000152133220000012/other.htm",
        ),
        (
            "source_url",
            "https://www.sec.gov/Archives/edgar/data/1521332/000152133220000012/../other.htm",
        ),
        ("issuer_cik", "0000908255"),
        ("accession", "0001521332-21-000009"),
        ("published_on", "2019-12-31"),
        ("published_on", "2020-02-02"),
        ("locator", " "),
        ("representation", "original_html"),
        ("purpose", "SCIENTIFIC_ADMITTED"),
    ],
)
def test_invalid_provenance_metadata_is_refused(field: str, invalid: str) -> None:
    # Given an explicitly invalid mutation of one real source field.
    payload = source("aptv-2019").model_dump(mode="json")
    payload[field] = invalid
    # When the source contract is parsed.
    with pytest.raises(ValidationError):
        # Then no observation can use the altered provenance.
        RelationshipSource.model_validate(payload)


def test_competitor_name_does_not_become_customer() -> None:
    # Given Lear's actual appearance in Aptiv's competitor table.
    record = source("aptv-2020-competitors")
    # When it is submitted as a customer observation.
    with pytest.raises(ValidationError, match="reviewed_role_is_not_customer"):
        # Then the role annotation is preserved, not inverted.
        RelationshipObservation(source=record, customer_literal="Lear Corporation")


@pytest.mark.parametrize("literal", ["", " ", "Stellantis", "General Motors Com"])
def test_absent_or_partial_customer_literal_is_refused(literal: str) -> None:
    # Given the real original Aptiv customer table.
    record = source("aptv-2019")
    # When a missing or truncated name is submitted as an invalid control.
    with pytest.raises(ValidationError):
        # Then substring fragments cannot become named relationships.
        RelationshipObservation(source=record, customer_literal=literal)


def test_later_merger_name_cannot_backfill_earlier_observation() -> None:
    # Given distinct original publication vintages.
    earlier = RelationshipObservation(
        source=source("aptv-2019"), customer_literal="Fiat Chrysler Automobiles N.V."
    )
    later = RelationshipObservation(source=source("bwa-2020"), customer_literal="Stellantis")
    # When visibility is checked before the later report's publication.
    visibility = (earlier.known_on(date(2020, 4, 28)), later.known_on(date(2020, 4, 28)))
    # Then the later fiscal-year label cannot rewrite the earlier observation.
    assert visibility == (True, False)
    assert earlier.customer_literal == "Fiat Chrysler Automobiles N.V."
    assert later.known_on(date(2021, 2, 22))


def test_shared_real_customer_event_identity_is_not_supplier_specific() -> None:
    # Given two disclosed suppliers tagged with the same real customer advisory.
    aptiv = RelationshipObservation(
        source=source("aptv-2019"), customer_literal="General Motors Company", event_identity=EVENT
    )
    borgwarner = RelationshipObservation(
        source=source("bwa-2019"), customer_literal="General Motors", event_identity=EVENT
    )
    # When observation event identifiers are grouped.
    events = {aptiv.event_identity, borgwarner.event_identity}
    # Then supplier multiplicity does not manufacture extra event identities.
    assert events == {EVENT}
    assert aptiv.customer_literal != borgwarner.customer_literal


def test_unresolved_observation_refuses_scientific_eligibility() -> None:
    # Given a real named observation with unresolved identity and clock.
    observation = RelationshipObservation(
        source=source("aptv-2019"), customer_literal="Ford Motor Company"
    )
    # When scientific eligibility is requested.
    with pytest.raises(RelationshipRefusal) as caught:
        observation.require_scientific_eligibility()
    # Then the missing evidence and absent admission remain explicit.
    assert caught.value.reasons == (
        "engineering_fixture_only",
        "customer_identity_unresolved",
        "first_public_time_unresolved",
        "effective_interval_unresolved",
    )


@pytest.mark.parametrize("field", ["customer_literal", "event_identity"])
def test_observation_is_immutable(field: str) -> None:
    # Given a valid original observation.
    observation = RelationshipObservation(
        source=source("aptv-2019"), customer_literal="Ford Motor Company"
    )
    # When a caller attempts to overwrite its literal identity.
    with pytest.raises(ValidationError, match="frozen_instance"):
        # Then later information cannot mutate the existing observation.
        setattr(observation, field, "Stellantis")


@pytest.mark.parametrize(
    "names", [("Absent customer",), (" ",), ("Ford Motor Company", "Ford Motor Company")]
)
def test_invalid_reviewed_name_annotations_are_refused(names: tuple[str, ...]) -> None:
    payload = source("aptv-2019").model_dump()
    payload["reviewed_names"] = names
    with pytest.raises(ValidationError):
        RelationshipSource.model_validate(payload)


def test_whitespace_event_identity_is_refused() -> None:
    with pytest.raises(ValidationError, match="event_identity_required"):
        RelationshipObservation(
            source=source("aptv-2019"), customer_literal="Ford Motor Company", event_identity=" "
        )


@pytest.mark.parametrize(
    "field", ["customer_entity_id", "effective_from", "effective_until", "first_public_at"]
)
def test_unverified_identity_or_time_cannot_be_injected(field: str) -> None:
    payload = RelationshipObservation(
        source=source("aptv-2019"), customer_literal="Ford Motor Company"
    ).model_dump()
    payload[field] = "INVALID CONTROL"
    with pytest.raises(ValidationError):
        RelationshipObservation.model_validate(payload)
