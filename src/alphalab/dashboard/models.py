"""Dashboard request and response contracts."""

from datetime import date, datetime
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
Category = Annotated[str, StringConstraints(strip_whitespace=True, max_length=120)]
Tag = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=60)]
Tags = Annotated[list[Tag], Field(max_length=30)]


class RequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AlphaCreate(RequestModel):
    name: Name
    category: Category | None = None
    tags: Tags = Field(default_factory=list)


class AlphaPatch(RequestModel):
    name: Name | None = None
    category: Category | None = None
    tags: Tags | None = None

    @field_validator("name", "tags")
    @classmethod
    def reject_null(cls, value):
        if value is None:
            raise ValueError("omit this field to retain its existing value")
        return value


class AlphaResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    category: str | None
    tags: list[str]
    status: str


class EvaluationRequest(RequestModel):
    expression: Annotated[str, StringConstraints(min_length=1, max_length=16_384)]
    universe: Annotated[str, StringConstraints(to_upper=True, strip_whitespace=True, min_length=1, max_length=20)]
    startDate: date
    endDate: date

    @field_validator("expression")
    @classmethod
    def require_expression(cls, expression: str) -> str:
        if not expression.strip():
            raise ValueError("enter an alpha expression")
        return expression

    @model_validator(mode="after")
    def validate_window(self) -> Self:
        if self.startDate > self.endDate:
            raise ValueError("startDate must be on or before endDate")
        return self


class DashboardConfig(BaseModel):
    startDate: date
    endDate: date
    universes: list[str]


class VersionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    version: int = Field(validation_alias="version_num")
    expression: str
    universe: str | None
    startDate: date | None = Field(validation_alias="start_date")
    endDate: date | None = Field(validation_alias="end_date")
    created_at: datetime | None


class MetricValues(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    sharpe: float
    turnover: float
    fitness: float
    returns: float
    drawdown: float
    margin_bps: float
    long_count: float
    short_count: float


class OverallMetrics(MetricValues):
    days: int


class YearlyMetrics(MetricValues):
    year: int


class PnlPoint(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    date: date
    pnl: float
    cumulative: float


class InstrumentValue(BaseModel):
    id: str
    value: float | str | None


class PreviewRow(BaseModel):
    name: str
    date: date
    instruments: list[InstrumentValue]


class CorrelationResponse(BaseModel):
    id: str
    name: str
    correlation: float
    blocking: bool


class EvaluationResponse(BaseModel):
    metrics: OverallMetrics
    yearly: list[YearlyMetrics]
    pnl: list[PnlPoint]
    preview: list[PreviewRow]
    correlations: list[CorrelationResponse]


class SubmissionResponse(BaseModel):
    passed: bool
    correlations: list[CorrelationResponse]
