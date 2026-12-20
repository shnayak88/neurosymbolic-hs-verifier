from pathlib import Path

import pytest

from hs_verifier.extractor import Extractor, normalize_hscodecomp_attributes
from hs_verifier.schemas import ExtractedAttributes
from hs_verifier.verifier import Verifier

RULES_PATH = Path(__file__).resolve().parents[1] / "configs/rules/chapter_71.yaml"

OBSERVED_CODES = (
    "7101223000", "7103991000", "7104991000", "7113111000", "7113112000",
    "7113115000", "7113195025", "7113195090", "7116101000", "7116102500",
    "7116200500", "7116201500", "7116204000", "7117192000", "7117193000",
    "7117199000", "7117902000", "7117907500", "7117909000",
)


def test_observed_paths_are_present_and_other_paths_rejected():
    tree = Verifier(RULES_PATH).tree
    for code in OBSERVED_CODES:
        assert all(tree.contains(code[:length]) for length in (2, 4, 6, 8, 10))
    assert not tree.contains("7117199999")


@pytest.mark.parametrize(("code", "raw", "expected"), [
    ("7117199000", {"Material": "Metal", "Metals Type": "Copper"}, "verified"),
    ("7116102500", {"Material": "Pearl", "Metals Type": "Copper", "Fine or Fashion": "Fashion"},
     "abstain_missing_facts"),
    ("7116102500", {"Material": "Natural Pearl", "Metals Type": "Copper"}, "verified"),
])
def test_dataset_examples_and_explicit_pearl_origin(code, raw, expected):
    attributes = normalize_hscodecomp_attributes(raw)
    decision = Verifier(RULES_PATH).verify(code, attributes)

    assert decision.status == expected


@pytest.mark.parametrize(("code", "raw"), [
    ("7117199000", {"Metals Type": "Copper"}),
    ("7117199000", {"Material": "Metal", "Fine or Fashion": "Fashion"}),
    ("7116102500", {"Material": "Pearl"}),
    ("7117199000", {"Material": "Pearl", "Metals Type": "Copper"}),
    ("7113115000", {"Material": "Silver"}),
])
def test_missing_required_facts_abstain(code, raw):
    decision = Verifier(RULES_PATH).verify(code, normalize_hscodecomp_attributes(raw))

    assert decision.status == "abstain_missing_facts"
    assert any(step.outcome == "missing" for step in decision.trace)


@pytest.mark.parametrize(("code", "material"), [
    ("7117199000", "Natural Pearl"),
    ("7117199000", "Cultured Pearl"),
    ("7116102500", "Imitation Pearl"),
    ("7116102500", "Simulated Pearl"),
])
def test_explicit_material_conflicts(code, material):
    attributes = normalize_hscodecomp_attributes({"Material": material, "Metals Type": "Copper"})
    decision = Verifier(RULES_PATH).verify(code, attributes)

    assert decision.status == "rule_conflict"
    assert any(step.outcome == "conflict" for step in decision.trace)


def test_unknown_code_is_rejected():
    decision = Verifier(RULES_PATH).verify("7117199999", ExtractedAttributes())
    assert decision.status == "rule_conflict"


def test_normalizes_hscodecomp_fields_without_guessing():
    attributes = normalize_hscodecomp_attributes({
        "Material": " Metal ",
        "Metals Type": "Copper",
        "Fine or Fashion": "Fashion",
        "Item Type": "PENDANTS",
    })

    assert attributes.material.value == "metal"
    assert attributes.material.citation == "Material:  Metal "
    assert attributes.metals_type.value == "copper"
    assert attributes.fine_or_fashion.value == "fashion"
    assert attributes.product_type.value == "pendants"
    assert attributes.pearl_type is None


def test_normalization_treats_unknown_values_as_missing():
    attributes = normalize_hscodecomp_attributes({
        "Material": None,
        "Metals Type": "None",
        "Fine or Fashion": "unknown",
        "Item Type": "",
    })

    assert attributes == ExtractedAttributes()


def test_live_opt_in_records_and_replays(tmp_path):
    request = {"description": "a copper pendant"}
    expected = normalize_hscodecomp_attributes({"Material": "Metal"})
    assert Extractor(tmp_path, mode="live", provider=lambda request: expected).extract(request) == expected
    assert Extractor(tmp_path).extract(request) == expected