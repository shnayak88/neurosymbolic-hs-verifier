"""Download and normalize HSCodeComp into a local JSON Lines file."""

import json
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from datasets import load_dataset

DATASET = "ATH-MaaS/HSCodeComp"
OUTPUT_PATH = Path(__file__).resolve().parents[1] / "data/raw/hscodecomp.jsonl"


def normalize_hs_code(value: Any) -> str:
    code = str(value)
    if not code.isascii() or not code.isdigit() or len(code) > 10:
        raise ValueError(f"Invalid HS code: {value!r}")
    return code.zfill(10)


def main(output_path: Path = OUTPUT_PATH) -> None:
    dataset = load_dataset(DATASET, streaming=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    counts: Counter[str] = Counter()
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    malformed_attributes = 0
    total = 0
    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output_path.parent, delete=False
        ) as output:
            temporary_path = Path(output.name)
            for split in dataset.values():
                for original in split:
                    row = dict(original)
                    row["hs_code"] = normalize_hs_code(row["hs_code"])
                    attributes = row.get("product_attributes")
                    if isinstance(attributes, str):
                        try:
                            row["product_attributes"] = json.loads(attributes)
                        except json.JSONDecodeError:
                            malformed_attributes += 1
                    chapter = row["hs_code"][:2]
                    counts[chapter] += 1
                    total += 1
                    if len(examples[chapter]) < 2:
                        examples[chapter].append(row)
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
        temporary_path.replace(output_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    if malformed_attributes:
        print(
            f"Warning: {malformed_attributes} malformed product_attributes values "
            "were kept as original strings.",
            file=sys.stderr,
        )
    print(f"Total rows: {total}")
    print("Top 10 HS chapters:")
    for chapter, count in counts.most_common(10):
        print(f"  {chapter}: {count}")
    if counts:
        chapter = counts.most_common(1)[0][0]
        print(f"Examples from chapter {chapter}:")
        for row in examples[chapter]:
            print(json.dumps(row, ensure_ascii=False, indent=2))
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()