import pytest

from scripts import ch71_baseline


def test_baseline_counts_statuses_and_schema_errors():
    rows = [
        {"task_id": 1, "hs_code": "7117199000",
         "product_attributes": {"Material": "Metal", "Metals Type": "Copper"}},
        {"task_id": 2, "hs_code": "7116102500",
         "product_attributes": {"Material": "Imitation Pearl", "Metals Type": "Copper"}},
        {"task_id": 3, "hs_code": "7116102500",
         "product_name": "Natural pearl, 100%",
         "product_attributes": {"Material": "Pearl", "Metals Type": "Copper"}},
        {"task_id": 4, "hs_code": "7113115000", "product_attributes": "invalid JSON"},
        {"task_id": 5, "hs_code": "6109100010", "product_attributes": {}},
    ]

    baseline, _ = ch71_baseline.build_baseline(rows, "source hash")

    assert baseline["total"] == 4
    assert baseline["counts"] == {
        "verified": 1, "rule_conflict": 1, "abstain_missing_facts": 1,
        "schema_normalizer_error": 1,
    }
    assert all(rate == 0.25 for rate in baseline["rates"].values())
    assert baseline["results"][2]["normalized_attributes"]["pearl_type"] is None
    assert baseline["results"][2]["normalized_attributes"]["material_percentage"] is None
    assert baseline["results"][3]["error"] == "product_attributes must be an object"


def test_calibration_selects_exact_ids_and_rejects_changed_code(monkeypatch):
    rows = [{"task_id": 1, "hs_code": "7113115000",
             "product_attributes": {"Material": "Metal", "Fine or Fashion": "Fashion"}}]
    monkeypatch.setattr(ch71_baseline, "CALIBRATION", ((1, "711311", "review Fashion"),))
    baseline, chapter_rows = ch71_baseline.build_baseline(rows, "source hash")
    calibration = ch71_baseline.build_calibration(baseline, chapter_rows)

    assert calibration["rows"][0]["row"] == rows[0]
    result = calibration["rows"][0]["baseline"]
    assert result["status"] == "abstain_missing_facts"
    assert "7113_missing_or_non_fine_category_not_checked" in result["review_flags"]

    rows[0]["hs_code"] = "7117199000"
    with pytest.raises(ValueError, match="missing or not in 711311"):
        ch71_baseline.build_calibration(baseline, chapter_rows)
