import io
import json

import pytest

from hs_verifier.extractor import Extractor
from hs_verifier.schemas import CitedField, ExtractedAttributes
from scripts import ch71_extract


@pytest.fixture
def product():
    return {
        "product_name": "Pearl pendant, 100% cotton",
        "product_attributes": {"Material": "Pearl", "Fine or Fashion": "Fashion"},
        **{f"cate_lv{level}_desc": "Jewelry" for level in range(1, 6)},
    }


@pytest.mark.parametrize(("field", "value", "citation"), [
    ("material", "pearl", None),
    ("material", "pearl", " "),
    ("material", "silver", "Pearl"),
    ("material", "pearl", "Pearl pendant, 100% cotton invented"),
    ("fine_or_fashion", "fine", "Fashion"),
    ("pearl_type", "natural", "Pearl"),
    ("material_percentage", 100, "100% cotton"),
])
def test_rejects_ungrounded_or_unstated_values(product, field, value, citation):
    attributes = ExtractedAttributes.model_validate({
        field: {"value": value, "citation": citation},
    })
    with pytest.raises(ValueError):
        ch71_extract.validate_grounding(attributes, product)


def test_grounding_accepts_verbatim_facts_and_leaves_unstated_fields_null(product):
    attributes = ExtractedAttributes(
        material=CitedField(value="pearl", citation="Pearl"),
        fine_or_fashion=CitedField(value="fashion", citation="Fashion"),
    )
    ch71_extract.validate_grounding(attributes, product)
    assert attributes.pearl_type is None
    assert attributes.material_percentage is None


def test_grounded_percentage_requires_explicit_material_composition(product):
    attributes = ExtractedAttributes(
        material=CitedField(value="cotton", citation="cotton"),
        material_percentage=CitedField(value=100, citation="100% cotton"),
    )
    ch71_extract.validate_grounding(attributes, product)
    attributes.material_percentage.citation = "100%"
    with pytest.raises(ValueError, match="material percentage"):
        ch71_extract.validate_grounding(attributes, product)


@pytest.mark.parametrize("category", [None, "None", "unknown", ""])
def test_missing_fine_or_fashion_is_constrained_to_null(product, category):
    product["product_attributes"]["Fine or Fashion"] = category
    schema = ch71_extract.response_schema(product)
    assert schema["properties"]["fine_or_fashion"] == {"type": "null"}


def test_explicit_pearl_origin_has_grounded_canonical_choices(product):
    product["product_attributes"]["Material"] = "Natural Pearl"
    schema = ch71_extract.response_schema(product)
    options = schema["properties"]["pearl_type"]["anyOf"]
    assert options[0] == {"type": "null"}
    assert options[1]["properties"]["value"] == {"const": "natural"}
    assert options[1]["properties"]["citation"] == {"enum": ["Natural Pearl"]}


def test_unstated_percentage_and_pearl_origin_are_constrained_to_null(product):
    product["product_name"] = "Pearl pendant"
    schema = ch71_extract.response_schema(product, constrained=True)
    assert schema["properties"]["pearl_type"] == {"type": "null"}
    assert schema["properties"]["material_percentage"] == {"type": "null"}


def test_ollama_request_uses_schema_and_does_not_send_code(monkeypatch, product):
    request = ch71_extract.build_request(
        {**product, "task_id": 1, "hs_code": "7116102500"},
        "test-model", "http://localhost:11434/v1",
    )
    captured = {}

    class FakeOpener:
        def open(self, http_request, timeout):
            captured["url"] = http_request.full_url
            captured["body"] = json.loads(http_request.data)
            captured["timeout"] = timeout
            return io.BytesIO(json.dumps({
                "choices": [{"finish_reason": "stop", "message": {"content": "{}"}}],
            }).encode())

    monkeypatch.setattr(ch71_extract, "build_opener", lambda *handlers: FakeOpener())
    assert ch71_extract.ollama_provider(request) == ExtractedAttributes()
    assert captured["url"] == "http://localhost:11434/v1/chat/completions"
    schema = captured["body"]["response_format"]["json_schema"]["schema"]
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(ExtractedAttributes.model_fields)
    for definition in schema["$defs"].values():
        assert definition["required"] == ["value", "citation"]
        assert definition["properties"]["citation"] == {"type": "string", "minLength": 1}
        assert definition["properties"]["value"]["type"] != "null"
    assert "7116102500" not in captured["body"]["messages"][1]["content"]


def test_18_row_record_then_replay_without_provider(tmp_path):
    calibration = json.loads(ch71_extract.INPUT.read_text(encoding="utf-8"))
    calls = []

    def provider(request):
        calls.append(request["task_id"])
        return ExtractedAttributes()

    kwargs = {"cache_dir": tmp_path, "model": "mock-model", "base_url": "http://localhost:11434/v1"}
    recorded = ch71_extract.extract_calibration(calibration, mode="record", provider=provider, **kwargs)
    assert len(calls) == len(set(calls)) == 18
    assert len(list(tmp_path.glob("*.json"))) == 18

    def forbidden(request):
        pytest.fail("Replay must not call a provider")

    replayed = ch71_extract.extract_calibration(calibration, mode="replay", provider=forbidden, **kwargs)
    assert replayed == recorded
    resumed = ch71_extract.extract_calibration(
        calibration, mode="record", provider=forbidden, resume=True, **kwargs
    )
    assert resumed == recorded
    assert all(row["extracted_attributes"]["pearl_type"] is None for row in replayed["rows"])
    assert all(row["extracted_attributes"]["material_percentage"] is None for row in replayed["rows"])


def test_replay_accepts_previous_schema_request_without_provider(tmp_path):
    calibration = json.loads(ch71_extract.INPUT.read_text(encoding="utf-8"))
    recorder = Extractor(tmp_path, mode="record", provider=lambda request: ExtractedAttributes())
    for item in calibration["rows"]:
        recorder.extract(ch71_extract.build_request(item["row"], "mock", "http://localhost:11434/v1"))

    def forbidden(request):
        pytest.fail("Replay must not call a provider")

    result = ch71_extract.extract_calibration(
        calibration, cache_dir=tmp_path, mode="replay", model="mock",
        base_url="http://localhost:11434/v1", provider=forbidden,
    )
    assert result["total"] == 18


def test_partial_replay_is_labeled_and_never_calls_provider(tmp_path):
    calibration = json.loads(ch71_extract.INPUT.read_text(encoding="utf-8"))
    recorder = Extractor(tmp_path, mode="record", provider=lambda request: ExtractedAttributes())
    for item in calibration["rows"][:2]:
        recorder.extract(ch71_extract.build_request(item["row"], "mock", "http://localhost:11434/v1"))

    def forbidden(request):
        pytest.fail("Replay must not call a provider")

    kwargs = {
        "cache_dir": tmp_path, "model": "mock", "base_url": "http://localhost:11434/v1",
        "provider": forbidden, "first": 2,
    }
    result = ch71_extract.extract_calibration(calibration, mode="replay", **kwargs)
    assert result["total"] == 2
    assert result["expected_total"] == 18
    assert result["complete"] is False
    assert [row["task_id"] for row in result["rows"]] == [1, 233]
    with pytest.raises(ValueError, match="requires replay mode"):
        ch71_extract.extract_calibration(calibration, mode="record", **kwargs)


def test_invalid_response_is_not_cached(tmp_path):
    calibration = json.loads(ch71_extract.INPUT.read_text(encoding="utf-8"))

    def provider(request):
        return ExtractedAttributes(material=CitedField(value="gold", citation="invented"))

    with pytest.raises(ValueError, match="citation is not verbatim"):
        ch71_extract.extract_calibration(
            calibration, cache_dir=tmp_path, mode="record", model="mock",
            base_url="http://localhost:11434/v1", provider=provider,
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("base_url", [
    "https://example.com/v1", "http://user:password@localhost/v1",
    "http://localhost/v1?redirect=example.com",
])
def test_remote_or_credentialed_provider_is_rejected(base_url):
    with pytest.raises(ValueError, match="LLM base URL"):
        ch71_extract.local_base_url(base_url)
