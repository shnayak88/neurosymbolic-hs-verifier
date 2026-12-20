import json

import pytest

from scripts import download_hscodecomp


@pytest.mark.parametrize("value", [12345678, "0012345678"])
def test_normalize_hs_code(value):
    assert download_hscodecomp.normalize_hs_code(value) == "0012345678"


@pytest.mark.parametrize("value", [-1, 12345678901, None, "12.34"])
def test_reject_invalid_hs_code(value):
    with pytest.raises(ValueError):
        download_hscodecomp.normalize_hs_code(value)


def test_download_all_splits_and_preserve_malformed_attributes(tmp_path, monkeypatch, capsys):
    dataset = {
        "test": [
            {"hs_code": 12345678, "product_attributes": '{"Material":"cotton"}'},
            {"hs_code": 112345678, "product_attributes": "invalid JSON"},
        ],
        "other": [{"hs_code": 9912345678, "product_attributes": None}],
    }
    monkeypatch.setattr(download_hscodecomp, "load_dataset", lambda *args, **kwargs: dataset)
    output_path = tmp_path / "raw" / "hscodecomp.jsonl"

    download_hscodecomp.main(output_path)

    rows = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
    assert [row["hs_code"] for row in rows] == ["0012345678", "0112345678", "9912345678"]
    assert rows[0]["product_attributes"] == {"Material": "cotton"}
    assert rows[1]["product_attributes"] == "invalid JSON"
    assert rows[2]["product_attributes"] is None
    output = capsys.readouterr()
    assert "Total rows: 3" in output.out
    assert "malformed product_attributes" in output.err