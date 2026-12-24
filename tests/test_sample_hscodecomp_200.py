import hashlib
import json

import pytest

from scripts import sample_hscodecomp_200 as sampler


def make_row(identifier, stratum):
    attributes = {"Material": "Metal", "Metals Type": "Copper"}
    title = "Pendant"
    code = "6109100010"
    if stratum == "medium":
        attributes["Material"] = "None"
    elif stratum == "hard":
        attributes = {"Material": None, "Metals Type": "None"}
        title = "Pearl pendant"
        code = "7116102500"
    return {
        "task_id": identifier, "hs_code": code, "product_name": title,
        "product_attributes": attributes,
    }


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def paths(directory):
    return {
        "input_path": directory / "input.jsonl",
        "out_diff": directory / "diff.jsonl",
        "out_holdout": directory / "holdout.jsonl",
        "manifest_path": directory / "manifest.json",
    }


@pytest.mark.parametrize(
    "value",
    [None, "", " None ", "NULL", "n/a", "na", "unknown", "noenname_null", "others",
     "None,None", "n/a; null", [], [None, "NA"]],
)
def test_missing_sentinels(value):
    assert sampler.is_missing(value)
    assert not sampler.is_missing("None,Copper")
    assert not sampler.is_missing("gold/silver")


def test_scoring_normalizes_keys_and_uses_only_input_facts():
    row = {
        "product_name": "Pearl gold necklace",
        "product_attributes": {
            " Material ": "Plastic/Silk", "Metal Type": "Copper",
            "Hign-concerned Chemical": "None",
        },
        "llm_output": "Pearl gold",
    }
    score = sampler.score_row(row, "7116102500")
    assert score["stratum"] == "hard"
    assert set(score["signals"]) == {
        "composite_material", "pearl_title_material_mismatch",
        "metal_title_attribute_mismatch", "schema_key_quirk", "complex_heading",
    }
    assert score["score"] == 7
    assert {"key_alias", "key_format"} <= set(score["schema_quirks"])
    row["product_attributes"] = {"Material": "None,None", "Metals Type": "n/a;unknown"}
    score = sampler.score_row(row, "6109100010")
    assert "missing_material" in score["signals"]
    assert "missing_metals_type" in score["signals"]
    assert "composite_material" not in score["signals"]
    assert "composite_metals_type" not in score["signals"]


def test_exact_samples_pins_quarantine_and_reproducibility(tmp_path):
    files = paths(tmp_path)
    rows = [make_row(i, ("easy", "medium", "hard")[i % 3]) for i in range(300)]
    write_rows(files["input_path"], rows)
    with files["input_path"].open("ab") as handle:
        handle.write(b'{"truncated":\n')
        handle.write(b"\xff\n")
        handle.write(b"[]\n")
        handle.write(json.dumps(rows[0]).encode() + b"\n")
        handle.write(b'{"task_id": 301, "hs_code": "bad"}\n')
    options = {**files, "pins": [["0,1", "2"]], "seed": 42}
    first = sampler.create_splits(**options)
    first_bytes = [files[name].read_bytes() for name in ("out_diff", "out_holdout", "manifest_path")]
    second = sampler.create_splits(**options)
    assert first_bytes == [files[name].read_bytes() for name in ("out_diff", "out_holdout", "manifest_path")]
    assert first == second
    assert first["input"]["total_lines"] == 305
    assert first["input"]["valid_rows"] == 300
    assert [item["line"] for item in first["input"]["quarantined"]] == [301, 302, 303, 304, 305]
    assert first["diff"]["strata"] == {"easy": 30, "medium": 40, "hard": 30}
    assert first["holdout_population"]["headings"] == {"6109": 130, "7116": 70}
    assert first["holdout_population"]["heading_allocation"] == {"6109": 65, "7116": 35}
    assert first["holdout"]["headings"] == {"6109": 65, "7116": 35}
    diff = [json.loads(line) for line in first_bytes[0].splitlines()]
    holdout = [json.loads(line) for line in first_bytes[1].splitlines()]
    diff_ids = {row["task_id"] for row in diff}
    holdout_ids = {row["task_id"] for row in holdout}
    assert len(diff) == len(diff_ids) == len(holdout) == len(holdout_ids) == 100
    assert not diff_ids & holdout_ids
    assert {0, 1, 2} <= diff_ids
    assert {item["task_id"] for item in first["diff"]["selection"] if item["pinned"]} == {0, 1, 2}
    assert first["diff"]["sha256"] == hashlib.sha256(first_bytes[0]).hexdigest()
    assert first["holdout"]["sha256"] == hashlib.sha256(first_bytes[1]).hexdigest()
    assert all(row == rows[row["task_id"]] for row in diff + holdout)


def test_largest_remainder_ties_and_insufficient_strata(tmp_path):
    assert sampler.largest_remainder({"7116": 1, "6109": 1, "7117": 1}, 2) == {
        "7116": 1, "6109": 1, "7117": 0,
    }
    files = paths(tmp_path)
    rows = [make_row(i, "easy" if i < 10 else "medium" if i < 110 else "hard") for i in range(210)]
    write_rows(files["input_path"], rows)
    result = sampler.create_splits(**files, pins=[[str(i) for i in range(45, 90)]])
    assert result["diff"]["rows"] == result["holdout"]["rows"] == 100
    assert result["diff"]["strata"]["easy"] == 10
    assert result["diff"]["strata"]["medium"] >= 45
    assert len([item for item in result["diff"]["selection"] if item["pinned"]]) == 45


def test_invalid_inputs_fail_before_writing_outputs(tmp_path):
    files = paths(tmp_path)
    write_rows(files["input_path"], [make_row(i, "easy") for i in range(199)])
    with pytest.raises(ValueError, match="at least 200"):
        sampler.create_splits(**files)
    assert not files["out_diff"].exists()
    assert not files["manifest_path"].exists()
    write_rows(files["input_path"], [make_row(i, "easy") for i in range(200)])
    with pytest.raises(ValueError, match="absent or quarantined"):
        sampler.create_splits(**files, pins=[["not-a-task"]])
    with pytest.raises(ValueError, match="unique"):
        sampler.create_splits(**files, pins=[["1,01"]])
    with pytest.raises(ValueError, match="paths must be distinct"):
        sampler.create_splits(**{**files, "out_diff": files["input_path"]})
