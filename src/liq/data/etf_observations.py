"""Non-price issuer download observations; no historical source admission."""

import hashlib
import re
from datetime import UTC, datetime
from typing import Literal, Never, Self, assert_never

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictStr,
    field_validator,
    model_validator,
)


class ETFObservationRefusal(ValueError):
    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


class ETFSourceExcerpt(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)
    source_url: Literal["https://www.proshares.com/resources/data-downloads"]
    source_capture_sha256: StrictStr = Field(pattern=r"^[0-9a-f]{64}$")
    sha256: StrictStr = Field(pattern=r"^[0-9a-f]{64}$")
    locator: StrictStr = Field(min_length=1)
    representation: Literal["web_rendered_excerpt", "reviewed_normalized_excerpt"]
    reviewed_labels: tuple[Literal["Historical NAVs (.csv)", "Split History (.csv)"], ...] = Field(
        min_length=1, max_length=2
    )
    purpose: Literal["ENGINEERING_FIXTURE_ONLY"]
    content: StrictStr = Field(min_length=1, max_length=16384)
    retrieved_at: AwareDatetime
    retrieval_precision: Literal["capture_completion_upper_bound"]
    supersedes_capture_sha256: StrictStr | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    first_public_at: None = None
    effective_from: None = None

    @field_validator("retrieved_at")
    @classmethod
    def normalize_utc(cls, value: datetime) -> datetime:
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def verify_representation(self) -> Self:
        if not self.locator.strip():
            raise ETFObservationRefusal("locator_required")
        if hashlib.sha256(self.content.encode("utf-8")).hexdigest() != self.sha256:
            raise ETFObservationRefusal("source_digest_mismatch")
        if len(set(self.reviewed_labels)) != len(self.reviewed_labels):
            raise ETFObservationRefusal("duplicate_reviewed_descriptor")
        if not re.search(r"(?<![\w.-])accounts\.profunds\.com(?![\w.-])", self.content):
            raise ETFObservationRefusal("reviewed_host_absent")
        for label in self.reviewed_labels:
            if label not in self.content:
                raise ETFObservationRefusal("reviewed_descriptor_absent")
        if self.supersedes_capture_sha256 == self.source_capture_sha256:
            raise ETFObservationRefusal("self_revision")
        return self

    def observed_by(self, at: datetime) -> bool:
        """Order capture receipts only; this never establishes historical publication."""
        if at.utcoffset() is None:
            raise ETFObservationRefusal("timezone_required")
        return self.retrieved_at <= at


class ETFDownloadObservation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)
    source: ETFSourceExcerpt
    kind: Literal["historical_nav", "split_history"]
    label: StrictStr
    download_host: Literal["accounts.profunds.com"]
    fund_identity: None = None
    exact_endpoint: None = None

    @model_validator(mode="after")
    def verify_descriptor(self) -> Self:
        match self.kind:
            case "historical_nav":
                expected = "Historical NAVs (.csv)"
            case "split_history":
                expected = "Split History (.csv)"
            case unreachable:
                assert_never(unreachable)
        if self.label != expected or self.label not in self.source.reviewed_labels:
            raise ETFObservationRefusal("descriptor_source_mismatch")
        return self

    def require_scientific_eligibility(self) -> Never:
        raise ETFObservationRefusal("engineering_fixture_only: identity_and_publication_unresolved")


def extract_download_observations(source: ETFSourceExcerpt) -> tuple[ETFDownloadObservation, ...]:
    observations: list[ETFDownloadObservation] = []
    for label in source.reviewed_labels:
        match label:
            case "Historical NAVs (.csv)":
                kind = "historical_nav"
            case "Split History (.csv)":
                kind = "split_history"
            case unreachable:
                assert_never(unreachable)
        observations.append(
            ETFDownloadObservation(
                source=source,
                kind=kind,
                label=label,
                download_host="accounts.profunds.com",
            )
        )
    return tuple(observations)
