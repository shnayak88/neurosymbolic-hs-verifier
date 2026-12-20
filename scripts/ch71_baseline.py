"""Reproduce the deterministic Chapter 71 baseline and review slice."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from pydantic import ValidationError

from hs_verifier.extractor import normalize_hscodecomp_attributes
from hs_verifier.verifier import Verifier

ROOT = Path(__file__).resolve().parents[1]
RULES_PATH = ROOT / "configs/rules/chapter_71.yaml"
STATUSES = ("verified", "rule_conflict", "abstain_missing_facts", "schema_normalizer_error")

# Task IDs are from the locally downloaded HSCodeComp rows, not reviewed labels.
CALIBRATION = (
    (1, "711610", "ambiguous pearl; title mentions natural"),
    (233, "711610", "ambiguous pearl without metal"),
    (261, "711610", "explicit natural pearl without jewelry context"),
    (269, "710122", "pearl origin only in title"),
    (8, "710399", "stone labeled Fashion"),
    (70, "710399", "missing material labeled Fine"),
    (236, "710399", "named stone labeled Fashion"),
    (249, "710499", "synthetic-stone code with unspecified category"),
    (42, "711311", "missing material and Fine/Fashion"),
    (58, "711311", "missing Fine/Fashion"),
    (238, "711319", "precious jewelry labeled Fashion"),
    (247, "711311", "precious jewelry labeled Fashion"),
    (234, "711620", "missing material and metal labeled Fine"),
    (253, "711620", "missing material and metal labeled Fine"),
    (2, "711620", "stone jewelry labeled Fashion"),
    (53, "711719", "missing metal and Fine/Fashion"),
    (248, "711719", "missing material"),
    (264, "711719", "missing material, metal, and Fine/Fashion"),
)


def review_flags(code, attributes):
    flags = []
    category = attributes.fine_or_fashion
    category_value = category.value if category is not None else None
    if code.startswith("7113") and category_value != "fine":
        flags.append("7113_missing_or_non_fine_category_not_checked")
    if code.startswith("711620") and category_value in ("fine", "fashion"):
        flags.append("711620_fine_fashion_not_distinguished")
    if code.startswith("710122") and attributes.pearl_type is None:
        flags.append("710122_pearl_origin_not_checked")
    if code.startswith(("710399", "710499")):
        flags.append("stone_type_not_checked_for_code")
    if code.startswith("711610") and attributes.material_percentage is None:
        flags.append("711610_material_percentage_not_checked")
    return flags


def build_baseline(rows, source_sha256, rules_path=RULES_PATH):
    verifier = Verifier(rules_path)
    results = []
    chapter_rows = {}
    counts = Counter()
    flags = Counter()
    for line_number, row in enumerate(rows, start=1):
        if not isinstance(row, dict) or not isinstance(row.get("hs_code"), str):
            raise TypeError(f"Invalid row or hs_code on input line {line_number}")
        code = row["hs_code"]
        if not code.startswith("71"):
            continue
        task_id = row["task_id"]
        if task_id in chapter_rows:
            raise ValueError(f"Duplicate Chapter 71 task_id: {task_id}")
        chapter_rows[task_id] = row
        result = {"source_line": line_number, "task_id": task_id, "code": code}
        raw = row.get("product_attributes")
        try:
            if not isinstance(raw, dict):
                raise TypeError("product_attributes must be an object")
            attributes = normalize_hscodecomp_attributes(raw)
        except (ValidationError, TypeError) as error:
            result.update(status="schema_normalizer_error", error=str(error))
        else:
            decision = verifier.verify(code, attributes)
            row_flags = review_flags(code, attributes)
            flags.update(row_flags)
            result.update(
                status=decision.status,
                normalized_attributes=attributes.model_dump(),
                trace=[step.model_dump() for step in decision.trace],
                review_flags=row_flags,
            )
        counts[result["status"]] += 1
        results.append(result)

    total = len(results)
    if not total:
        raise ValueError("No Chapter 71 rows found")
    baseline = {
        "source_sha256": source_sha256,
        "rules_sha256": hashlib.sha256(Path(rules_path).read_bytes()).hexdigest(),
        "total": total,
        "rates_denominator": "all Chapter 71 rows, including errors",
        "counts": {status: counts[status] for status in STATUSES},
        "rates": {status: counts[status] / total for status in STATUSES},
        "review_flags_note": (
            "Potential policy/normalizer gaps for human review, not adjudicated mismatches "
            "or accuracy labels; verified only means configured checks passed."
        ),
        "review_flag_counts": dict(sorted(flags.items())),
        "results": results,
    }
    return baseline, chapter_rows


def build_calibration(baseline, chapter_rows):
    results = {result["task_id"]: result for result in baseline["results"]}
    selected = []
    for task_id, prefix, reason in CALIBRATION:
        row = chapter_rows.get(task_id)
        if row is None or not row["hs_code"].startswith(prefix):
            raise ValueError(f"Calibration task {task_id} missing or not in {prefix}")
        selected.append({"reason": reason, "row": row, "baseline": results[task_id]})
    return {
        "source_sha256": baseline["source_sha256"],
        "rules_sha256": baseline["rules_sha256"],
        "selection_note": "Purposeful edge-case sample; not a random sample or human-reviewed labels.",
        "total": len(selected),
        "rows": selected,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/raw/hscodecomp.jsonl")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts")
    args = parser.parse_args()

    source = args.input.read_bytes()
    rows = [json.loads(line) for line in source.splitlines()]
    baseline, chapter_rows = build_baseline(rows, hashlib.sha256(source).hexdigest())
    calibration = build_calibration(baseline, chapter_rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, output in (
        ("ch71_baseline.json", baseline),
        ("ch71_calibration_18.json", calibration),
    ):
        path = args.output_dir / name
        path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {path}")
    print(f"Chapter 71 counts: {baseline['counts']}")


if __name__ == "__main__":
    main()
