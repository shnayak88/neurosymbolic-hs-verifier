import json

import pytest

from hs_verifier.schemas import CitedField, ExtractedAttributes
from scripts import run_difficulty_extraction as runner


def input_rows(path):
    rows = [
        {
            "task_id": i,
            "hs_code": "7117199000" if i % 2 == 0 else "6109100010",
            "product_name": "Metal pendant",
            "product_attributes": {"Material": "Metal"},
        }
        for i in range(100)
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return rows


def test_record_resume_and_offline_replay_with_grounding_error(tmp_path):
    source = tmp_path / "input.jsonl"
    input_rows(source)
    calls = []

    def provider(request):
        task_id = int(request["task_id"])
        calls.append(task_id)
        if task_id == 2:
            raise RuntimeError("interrupted")
        citation = "invented" if task_id == 1 else "Metal"
        return ExtractedAttributes(material=CitedField(value="Metal", citation=citation))

    options = {
        "input_path": source, "cache_dir": tmp_path / "cache",
        "output": tmp_path / "audit.json", "check_model": lambda *_args, **_kwargs: None,
    }
    with pytest.raises(RuntimeError, match="interrupted"):
        runner.run(mode="record", provider=provider, **options)
    assert calls == [0, 1, 2]
    assert not options["output"].exists()

    resumed_calls = []

    def resumed_provider(request):
        resumed_calls.append(int(request["task_id"]))
        return ExtractedAttributes(material=CitedField(value="Metal", citation="Metal"))

    recorded = runner.run(mode="record", resume=True, provider=resumed_provider, **options)
    assert resumed_calls == list(range(2, 100))
    assert recorded["extraction_successes"] == 99
    assert recorded["extraction_errors"] == 1
    assert recorded["rows"][1]["error"]["type"] == "GroundingError"
    assert recorded["rows"][0]["verification"]["status"] == "evaluated"
    assert recorded["rows"][3]["verification"]["status"] == "not_configured"
    expected = options["output"].read_bytes()

    def forbidden(*_args, **_kwargs):
        raise AssertionError("Offline replay contacted the model")

    replayed = runner.run(mode="replay", provider=forbidden, **{**options, "check_model": forbidden})
    assert replayed == recorded
    assert options["output"].read_bytes() == expected

    source.write_text(source.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises((ValueError, json.JSONDecodeError)):
        runner.run(mode="replay", provider=forbidden, **options)


def test_record_requires_clean_cache_and_protects_input(tmp_path):
    source = tmp_path / "input.jsonl"
    input_rows(source)
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "existing").write_text("keep", encoding="utf-8")
    options = {
        "input_path": source, "cache_dir": cache, "output": tmp_path / "audit.json",
        "check_model": lambda *_args, **_kwargs: None,
    }
    with pytest.raises(ValueError, match="empty cache"):
        runner.run(mode="record", **options)
    with pytest.raises(ValueError, match="must not overwrite"):
        runner.run(mode="record", **{**options, "output": source})
