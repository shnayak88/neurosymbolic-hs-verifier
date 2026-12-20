"""Deterministic evaluation of the configured illustrative rules."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

from hs_verifier.schemas import AuditDecision, AuditStep, ExtractedAttributes
from hs_verifier.tree import CodeTree

RuleField = Literal[
    "product_type", "material", "material_percentage", "metals_type", "fine_or_fashion", "pearl_type"
]
UNKNOWN_VALUES = {"", "none", "null", "unknown", "n/a", "not specified"}


class Rule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    code_prefix: str
    kind: Literal["exclusion", "required", "abstain_if"]
    field: RuleField | None = None
    equals: str | None = None
    gte: float | None = None
    present: Literal[True] | None = None
    any_present: list[RuleField] | None = None

    @model_validator(mode="after")
    def validate_predicate(self) -> "Rule":
        if sum(value is not None for value in (self.equals, self.gte, self.present, self.any_present)) != 1:
            raise ValueError("A rule must specify exactly one predicate")
        if self.any_present is not None:
            if self.field is not None or not self.any_present or self.kind != "required":
                raise ValueError("any_present requires a nonempty field list and a required rule")
        elif self.field is None:
            raise ValueError("A field is required for this predicate")
        if self.present and self.kind != "required":
            raise ValueError("Presence predicates must be required")
        if self.kind == "abstain_if" and self.equals is None:
            raise ValueError("abstain_if requires a text equality predicate")
        if self.gte is not None and self.field != "material_percentage":
            raise ValueError("gte requires material_percentage")
        if self.equals is not None and self.field == "material_percentage":
            raise ValueError("material_percentage does not support text equality")
        return self


def attribute_value(attributes: ExtractedAttributes, name: RuleField) -> str | float | None:
    field = getattr(attributes, name)
    value = field.value if field is not None else None
    if isinstance(value, str):
        value = value.strip().casefold()
        return None if value in UNKNOWN_VALUES else value
    return value


class Verifier:
    def __init__(self, path: str | Path) -> None:
        self.tree = CodeTree.from_yaml(path)
        with Path(path).open(encoding="utf-8") as source:
            data = yaml.safe_load(source)
        self.rules = [Rule.model_validate(rule) for rule in data["rules"]]
        if len({rule.id for rule in self.rules}) != len(self.rules):
            raise ValueError("Rule IDs must be unique")
        if any(not self.tree.contains(rule.code_prefix) for rule in self.rules):
            raise ValueError("Each rule must reference a code in the hierarchy")

    def verify(self, code: str, attributes: ExtractedAttributes) -> AuditDecision:
        if len(code) != 10 or not self.tree.contains(code):
            return AuditDecision(
                code=code,
                status="rule_conflict",
                trace=[AuditStep(rule_id="hierarchy", outcome="conflict", detail="Unknown or incomplete code")],
            )

        trace = [AuditStep(rule_id="hierarchy", outcome="pass", detail="Valid 10-digit path")]
        for rule in self.rules:
            if not code.startswith(rule.code_prefix):
                continue
            if rule.any_present is not None:
                present = [name for name in rule.any_present if attribute_value(attributes, name) is not None]
                trace.append(AuditStep(
                    rule_id=rule.id,
                    outcome="pass" if present else "missing",
                    detail=f"At least one required: {', '.join(rule.any_present)}",
                ))
                continue
            value = attribute_value(attributes, rule.field)
            if value is None:
                trace.append(AuditStep(rule_id=rule.id, outcome="missing", detail=f"{rule.field} is unknown"))
                continue
            if rule.present:
                matches = True
            elif rule.equals is not None:
                matches = value == rule.equals.strip().casefold()
            else:
                matches = value >= rule.gte
            if rule.kind == "abstain_if":
                trace.append(AuditStep(
                    rule_id=rule.id,
                    outcome="missing" if matches else "pass",
                    detail=f"{rule.field}={value!r}",
                ))
                continue
            passes = not matches if rule.kind == "exclusion" else matches
            trace.append(AuditStep(
                rule_id=rule.id,
                outcome="pass" if passes else "conflict",
                detail=f"{rule.field}={value!r}",
            ))

        outcomes = {step.outcome for step in trace}
        status = (
            "abstain_missing_facts" if "missing" in outcomes
            else "rule_conflict" if "conflict" in outcomes
            else "verified"
        )
        return AuditDecision(code=code, status=status, trace=trace)