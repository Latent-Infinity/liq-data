"""Reviewed disclosure observations; never scientific source admission."""

import hashlib
import re
from datetime import date
from typing import Literal, Never, Self, assert_never

from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator, model_validator


class RelationshipRefusal(ValueError):
    """An observation lacks the evidence required for scientific use."""

    def __init__(self, reasons: tuple[str, ...]) -> None:
        self.reasons = reasons
        super().__init__(", ".join(reasons))


class RelationshipSource(BaseModel):
    """A hash-bound excerpt with human-reviewed role and literal-name annotations.

    Annotation validation checks consistency, not semantic truth or source admission.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    issuer_cik: StrictStr = Field(pattern=r"^[0-9]{10}$")
    accession: StrictStr = Field(pattern=r"^[0-9]{10}-[0-9]{2}-[0-9]{6}$")
    source_url: StrictStr
    published_on: date
    role: Literal["customer", "competitor", "joint_venture"]
    representation: Literal["reviewed_web_excerpt"]
    purpose: Literal["ENGINEERING_FIXTURE_ONLY"]
    locator: StrictStr = Field(min_length=1)
    sha256: StrictStr = Field(pattern=r"^[0-9a-f]{64}$")
    content: StrictStr = Field(min_length=1, max_length=4 * 1024 * 1024)
    reviewed_names: tuple[StrictStr, ...] = Field(min_length=1)

    @field_validator("locator")
    @classmethod
    def locator_is_nonblank(cls, value: str) -> str:
        if not value.strip():
            raise RelationshipRefusal(("source_locator_required",))
        return value

    @model_validator(mode="after")
    def verify_representation(self) -> Self:
        if hashlib.sha256(self.content.encode("utf-8")).hexdigest() != self.sha256:
            raise RelationshipRefusal(("source_digest_mismatch",))
        prefix = (
            f"https://www.sec.gov/Archives/edgar/data/{int(self.issuer_cik)}/"
            f"{self.accession.replace('-', '')}/"
        )
        if not int(self.issuer_cik) or not re.fullmatch(
            re.escape(prefix) + r"[A-Za-z0-9_-][A-Za-z0-9_.-]*\.htm", self.source_url
        ):
            raise RelationshipRefusal(("source_identity_mismatch",))
        if self.source_url not in self.content:
            raise RelationshipRefusal(("source_identity_mismatch",))
        if self.accession not in self.content or self.published_on.isoformat() not in self.content:
            raise RelationshipRefusal(("publication_evidence_mismatch",))
        if len(set(self.reviewed_names)) != len(self.reviewed_names):
            raise RelationshipRefusal(("duplicate_reviewed_name",))
        for name in self.reviewed_names:
            if not name.strip() or not re.search(
                r"(?<!\w)" + re.escape(name) + r"(?!\w)", self.content
            ):
                raise RelationshipRefusal(("reviewed_name_absent",))
        return self


class RelationshipObservation(BaseModel):
    """A literal customer mention without a resolved tradable edge."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: RelationshipSource
    customer_literal: StrictStr
    direction: Literal["supplier_to_customer"] = "supplier_to_customer"
    event_identity: StrictStr | None = Field(default=None, min_length=1)
    customer_entity_id: None = None
    effective_from: None = None
    effective_until: None = None
    first_public_at: None = None

    @model_validator(mode="after")
    def verify_customer(self) -> Self:
        match self.source.role:
            case "customer":
                pass
            case "competitor" | "joint_venture":
                raise RelationshipRefusal(("reviewed_role_is_not_customer",))
            case unreachable:
                assert_never(unreachable)
        if self.customer_literal not in self.source.reviewed_names:
            raise RelationshipRefusal(("customer_literal_not_reviewed",))
        if self.event_identity is not None and not self.event_identity.strip():
            raise RelationshipRefusal(("event_identity_required",))
        return self

    def known_on(self, filing_calendar_date: date) -> bool:
        """Compare filing calendar dates only; this proves no intraday availability."""
        return self.source.published_on <= filing_calendar_date

    def require_scientific_eligibility(self) -> Never:
        """Refuse adoption until a separate admitted contract resolves the unknowns."""
        raise RelationshipRefusal(
            (
                "engineering_fixture_only",
                "customer_identity_unresolved",
                "first_public_time_unresolved",
                "effective_interval_unresolved",
            )
        )
