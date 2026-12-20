import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from hs_verifier.extractor import Extractor
from hs_verifier.schemas import CitedField, ExtractedAttributes
from hs_verifier.tree import CodeTree
from hs_verifier.verifier import Verifier

RULES_PATH = Path(__file__).resolve().parents[1] / "configs/rules/hts_subset.yaml"
FIXTURES_PATH = Path(__file__).resolve().parents[1] / "data/fixtures/sample_products.jsonl"


def test_tree_accepts_only_configured_hierarchy_paths():
    tree = CodeTree.from_yaml(RULES_PATH)

    assert all(tree.contains(code) for code in ("61", "6109", "610910", "61091000", "6109100010"))
    assert not tree.contains("6109100020")
    assert not tree.contains("61091")


@pytest.mark.parametrize("record", [json.loads(line) for line in FIXTURES_PATH.read_text().splitlines()])
def test_synthetic_product_decisions(record):
    decision = Verifier(RULES_PATH).verify(
        record["code"], ExtractedAttributes.model_validate(record["attributes"])
    )

    assert decision.status == record["expected_status"]
    assert len(decision.trace) == 4
    assert decision.trace[0].rule_id == "hierarchy"


def test_cited_fields_verify_with_complete_trace():
    attributes = ExtractedAttributes(
        product_type=CitedField(value="shirt", citation="T-shirt"),
        material=CitedField(value="cotton", citation="cotton"),
        material_percentage=CitedField(value=100, citation="100% cotton"),
    )

    decision = Verifier(RULES_PATH).verify("6109100010", attributes)

    assert decision.status == "verified"
    assert [step.rule_id for step in decision.trace] == [
        "hierarchy",
        "chapter_61_excludes_footwear",
        "chapter_61_requires_cotton",
        "chapter_61_cotton_threshold",
    ]
    assert all(step.outcome == "pass" for step in decision.trace)
    assert [attributes.product_type.citation, attributes.material.citation,
            attributes.material_percentage.citation] == ["T-shirt", "cotton", "100% cotton"]


def test_cited_field_rejects_extra_keys():
    with pytest.raises(ValidationError):
        CitedField(value="cotton", citation="cotton", source="unexpected")


@pytest.mark.parametrize("code", ["6109100020", "610910", "not-a-code"])
def test_invalid_or_incomplete_code_is_rejected(code):
    decision = Verifier(RULES_PATH).verify(code, ExtractedAttributes())

    assert decision.status == "rule_conflict"
    assert decision.trace[0].outcome == "conflict"


def test_missing_fact_takes_precedence_over_a_known_conflict():
    attributes = ExtractedAttributes.model_validate({"product_type": {"value": "footwear"}})

    decision = Verifier(RULES_PATH).verify("6109100010", attributes)

    assert decision.status == "abstain_missing_facts"
    assert {step.outcome for step in decision.trace} == {"pass", "conflict", "missing"}


def test_material_threshold_conflict():
    attributes = ExtractedAttributes.model_validate({
        "product_type": {"value": "shirt"},
        "material": {"value": "cotton"},
        "material_percentage": {"value": 49},
    })

    decision = Verifier(RULES_PATH).verify("6109100010", attributes)

    assert decision.status == "rule_conflict"
    assert decision.trace[-1].outcome == "conflict"


def test_null_attribute_abstains():
    attributes = ExtractedAttributes.model_validate({
        "product_type": {"value": "shirt"},
        "material": {"value": "cotton"},
        "material_percentage": None,
    })

    decision = Verifier(RULES_PATH).verify("6109100010", attributes)

    assert decision.status == "abstain_missing_facts"
    assert decision.trace[-1].outcome == "missing"


def test_replay_cache_round_trip_without_live_api(tmp_path):
    request = {"description": "A cotton shirt", "model": "synthetic"}
    expected = ExtractedAttributes(material=CitedField(value="cotton", citation="cotton"))
    recorder = Extractor(tmp_path, mode="record", provider=lambda request: expected)
    recorder.extract(request)

    replay = Extractor(tmp_path)
    assert replay.extract(dict(reversed(list(request.items())))) == expected
    with pytest.raises(FileNotFoundError):
        replay.extract({"description": "Different product"})


def test_replay_miss_does_not_invoke_provider(tmp_path):
    def provider(request):
        pytest.fail("Replay must not call a provider")

    replay = Extractor(tmp_path / "data" / "cache", mode="replay", provider=provider)
    with pytest.raises(FileNotFoundError, match="No extraction replay"):
        replay.extract({"description": "uncached"})