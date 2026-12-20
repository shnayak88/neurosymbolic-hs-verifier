"""Typed boundary between probabilistic extraction and symbolic verification."""

from typing import Annotated, Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field

Value = TypeVar("Value")
Percentage = Annotated[float, Field(ge=0, le=100, allow_inf_nan=False)]


class CitedField(BaseModel, Generic[Value]):
    model_config = ConfigDict(extra="forbid")

    value: Value | None = None
    citation: str | None = None


class ExtractedAttributes(BaseModel):
    model_config = ConfigDict(extra="forbid")

    product_type: CitedField[str] | None = None
    material: CitedField[str] | None = None
    material_percentage: CitedField[Percentage] | None = None
    metals_type: CitedField[str] | None = None
    fine_or_fashion: CitedField[str] | None = None
    pearl_type: CitedField[str] | None = None


class AuditStep(BaseModel):
    rule_id: str
    outcome: Literal["pass", "conflict", "missing"]
    detail: str


class AuditDecision(BaseModel):
    code: str
    status: Literal["verified", "rule_conflict", "abstain_missing_facts"]
    trace: list[AuditStep] = Field(default_factory=list)