"""Source-bound accounting observations; structural checks grant no research admission."""

from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal, localcontext
from typing import Literal, Self, assert_never

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator


class ObservationRefusal(ValueError):
    def __init__(
        self,
        reason: str,
        *,
        derived: Decimal | None = None,
        reported: Decimal | None = None,
    ) -> None:
        self.reason = reason
        self.derived = derived
        self.reported = reported
        super().__init__(reason)


class ObservationSource(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    url: HttpUrl
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    locator: str = Field(min_length=1)
    representation: Literal["companyfacts_projection", "rendered_excerpt", "original_filing"]


class FundamentalObservation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    cik: str = Field(pattern=r"^[0-9]{10}$")
    accession_number: str = Field(pattern=r"^[0-9]{10}-[0-9]{2}-[0-9]{6}$")
    form: Literal["10-K", "10-Q", "10-K/A", "10-Q/A", "earnings_release"]
    vintage: Literal["original", "comparative", "amended"]
    concept: Literal["NetCashProvidedByUsedInOperatingActivities", "NetIncomeLoss", "Assets"]
    kind: Literal["cumulative", "quarter", "instant"]
    period_start: date | None
    period_end: date
    value: Decimal = Field(allow_inf_nan=False, max_digits=30, decimal_places=6)
    scale: int = Field(strict=True, ge=-12, le=12)
    precision: Literal["reported_integer", "rounded_millions"]
    unit: Literal["USD"]
    context_scope: Literal["entity_total"]
    context_precision: Literal["aggregate_period", "table_header", "xbrl_context"]
    availability_date: date
    source: ObservationSource

    @model_validator(mode="after")
    def validate_observation(self) -> Self:
        if int(self.cik) == 0 or self.availability_date < self.period_end:
            raise ObservationRefusal("invalid_identity_or_availability")
        if self.form.endswith("/A") != (self.vintage == "amended"):
            raise ObservationRefusal("amendment_vintage_mismatch")
        match self.kind:
            case "instant":
                if self.concept != "Assets" or self.period_start is not None or self.value <= 0:
                    raise ObservationRefusal("invalid_assets")
            case "cumulative" | "quarter":
                if (
                    self.concept == "Assets"
                    or self.period_start is None
                    or self.period_start > self.period_end
                ):
                    raise ObservationRefusal("invalid_duration")
            case unreachable:
                assert_never(unreachable)
        return self


@dataclass(frozen=True, slots=True)
class ReportedQuarterReconciliation:
    value_usd: Decimal
    availability_date: date
    inputs: tuple[FundamentalObservation, FundamentalObservation, FundamentalObservation]


def reconcile_reported_quarter(
    current: FundamentalObservation,
    previous: FundamentalObservation,
    reported: FundamentalObservation,
) -> ReportedQuarterReconciliation:
    """Subtract comparable cumulative values only when the reported quarter agrees exactly.

    Preserve all three source records and their latest date-only availability.
    Agreement checks reported representations, not original-vintage source truth.
    """
    observations = (current, previous, reported)
    if any(item.vintage != "original" for item in observations):
        raise ObservationRefusal("non_original")
    if len({(item.cik, item.concept, item.unit, item.context_scope) for item in observations}) != 1:
        raise ObservationRefusal("incomparable")
    if (
        (current.kind, previous.kind, reported.kind) != ("cumulative", "cumulative", "quarter")
        or current.period_start != previous.period_start
        or previous.period_end >= current.period_end
        or reported.period_start != previous.period_end + timedelta(days=1)
        or reported.period_end != current.period_end
    ):
        raise ObservationRefusal("period_mismatch")
    with localcontext() as context:
        context.prec = 80
        derived = (
            current.value * Decimal(10) ** current.scale
            - previous.value * Decimal(10) ** previous.scale
        )
        expected = reported.value * Decimal(10) ** reported.scale
        if derived != expected:
            raise ObservationRefusal("quarter_mismatch", derived=derived, reported=expected)
    return ReportedQuarterReconciliation(
        derived, max(item.availability_date for item in observations), observations
    )
