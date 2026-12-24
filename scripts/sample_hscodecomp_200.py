"""Create deterministic difficulty and conditional holdout samples from HSCodeComp."""

import argparse
import hashlib
import json
import math
import random
import re
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SENTINELS = {"", "none", "null", "n/a", "na", "unknown", "noenname_null", "others"}
ALIASES = {
    "materials": "material",
    "main material": "material",
    "metal type": "metals type",
    "hign-concerned chemical": "high-concerned chemical",
    "high concerned chemical": "high-concerned chemical",
}
TARGETS = {"easy": 30, "medium": 40, "hard": 30}
WEIGHTS = {
    "missing_material": 2,
    "missing_metals_type": 1,
    "composite_material": 1,
    "composite_metals_type": 1,
    "pearl_title_material_mismatch": 2,
    "metal_title_attribute_mismatch": 2,
    "schema_key_quirk": 1,
    "complex_heading": 1,
}
METAL_PATTERNS = {
    "gold": r"\bgold\b",
    "silver": r"\bsilver\b",
    "copper": r"\bcopper\b",
    "brass": r"\bbrass\b",
    "zinc": r"\bzinc\b",
    "steel": r"\bsteel\b",
    "platinum": r"\bplatinum\b",
    "titanium": r"\btitanium\b",
    "tungsten": r"\btungsten\b",
    "iron": r"\biron\b",
    "aluminum": r"\balumini?um\b",
}


def task_key(value):
    if isinstance(value, bool):
        raise TypeError("task_id must be an integer or nonempty string")
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str) and value.strip():
        value = value.strip()
        return str(int(value)) if re.fullmatch(r"-?[0-9]+", value) else value
    raise ValueError("task_id must be an integer or nonempty string")


def normalize_code(value):
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise TypeError("hs_code must be an integer or digit string")
    code = str(value).strip()
    if not code.isascii() or not code.isdigit() or len(code) > 10:
        raise ValueError("hs_code must contain 1 to 10 ASCII digits")
    return code.zfill(10)


def is_missing(value):
    if value is None:
        return True
    if isinstance(value, str):
        return all(part.strip().casefold() in SENTINELS for part in re.split(r"[,;]", value))
    if isinstance(value, (list, tuple)):
        return not value or all(is_missing(item) for item in value)
    if isinstance(value, dict):
        return not value
    return False


def normalize_attributes(raw):
    fields = defaultdict(list)
    quirks = []
    if not isinstance(raw, dict):
        return fields, ["product_attributes_not_object"]
    for key, value in raw.items():
        if not isinstance(key, str):
            quirks.append("non_string_key")
            continue
        normalized = " ".join(key.strip().casefold().replace("_", " ").split())
        canonical = ALIASES.get(normalized, normalized)
        if canonical != normalized:
            quirks.append("key_alias")
        if key != key.strip() or "  " in key or "_" in key:
            quirks.append("key_format")
        if fields[canonical]:
            quirks.append("duplicate_normalized_key")
        fields[canonical].append(value)
        if canonical in ("material", "metals type") and value is not None and not isinstance(value, str):
            quirks.append("non_string_material_or_metal")
    return fields, sorted(set(quirks))


def known_text(values):
    return " ".join(value for value in values if isinstance(value, str) and not is_missing(value))


def score_row(row, code):
    fields, quirks = normalize_attributes(row.get("product_attributes"))
    material = fields.get("material", [])
    metals = fields.get("metals type", [])
    material_text, metal_text = known_text(material), known_text(metals)
    title = row.get("product_name")
    if not isinstance(title, str):
        title = ""
        quirks = sorted(set(quirks + ["product_name_not_string"]))

    signals = []
    if not material or all(is_missing(value) for value in material):
        signals.append("missing_material")
    if not metals or all(is_missing(value) for value in metals):
        signals.append("missing_metals_type")
    if any(re.search(r"[,/+]", value) for value in material if isinstance(value, str) and not is_missing(value)):
        signals.append("composite_material")
    if any(re.search(r"[,/+]", value) for value in metals if isinstance(value, str) and not is_missing(value)):
        signals.append("composite_metals_type")
    if re.search(r"\bpearls?\b", title, re.IGNORECASE) and not re.search(
        r"\bpearls?\b", material_text, re.IGNORECASE
    ):
        signals.append("pearl_title_material_mismatch")
    title_metals = {
        metal for metal, pattern in METAL_PATTERNS.items() if re.search(pattern, title, re.IGNORECASE)
    }
    attribute_metals = {
        metal for metal, pattern in METAL_PATTERNS.items()
        if re.search(pattern, f"{material_text} {metal_text}", re.IGNORECASE)
    }
    if title_metals and attribute_metals and title_metals.isdisjoint(attribute_metals):
        signals.append("metal_title_attribute_mismatch")
    if quirks:
        signals.append("schema_key_quirk")
    if code.startswith(("7116", "7117")):
        signals.append("complex_heading")
    score = sum(WEIGHTS[signal] for signal in signals)
    stratum = "easy" if score <= 1 else "medium" if score <= 3 else "hard"
    return {"score": score, "stratum": stratum, "signals": signals, "schema_quirks": quirks}


def reject_nonfinite(value):
    raise ValueError(f"non-finite JSON number: {value}")


def finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"out-of-range JSON number: {value}")
    return number


def load_rows(path):
    rows, quarantined, seen = [], [], {}
    digest = hashlib.sha256()
    total_lines = 0
    with path.open("rb") as source:
        for line_number, raw_line in enumerate(source, 1):
            total_lines = line_number
            digest.update(raw_line)
            try:
                text = raw_line.decode("utf-8")
                row = json.loads(text, parse_constant=reject_nonfinite, parse_float=finite_float)
                if not isinstance(row, dict):
                    raise TypeError("row must be a JSON object")
                identifier = task_key(row.get("task_id"))
                code = normalize_code(row.get("hs_code"))
                if identifier in seen:
                    raise ValueError(f"duplicate task_id; first seen on line {seen[identifier]}")
            except (UnicodeDecodeError, ValueError, TypeError) as error:
                detail = error.msg if isinstance(error, json.JSONDecodeError) else str(error)
                quarantined.append({"line": line_number, "reason": detail})
                print(f"Quarantined line {line_number}: {detail}", file=sys.stderr)
                continue
            seen[identifier] = line_number
            rows.append({
                "row": row, "task_key": identifier, "code": code, "line": line_number,
                **score_row(row, code),
            })
    return rows, {
        "sha256": digest.hexdigest(),
        "total_lines": total_lines,
        "valid_rows": len(rows),
        "quarantined_count": len(quarantined),
        "quarantined": quarantined,
    }


def parse_pins(groups):
    pins = []
    for group in groups or []:
        for value in group:
            for item in value.split(","):
                pins.append(task_key(item))
    if len(set(pins)) != len(pins):
        raise ValueError("Pinned task IDs must be unique")
    if len(pins) > 100:
        raise ValueError("At most 100 task IDs can be pinned")
    return pins


def choose_difficulty(rows, pins, rng):
    by_id = {row["task_key"]: row for row in rows}
    missing = [key for key in pins if key not in by_id]
    if missing:
        raise ValueError(f"Pinned task IDs are absent or quarantined: {', '.join(missing)}")
    pin_set = set(pins)
    strata = {name: [row for row in rows if row["stratum"] == name] for name in TARGETS}
    selected = {name: [row for row in strata[name] if row["task_key"] in pin_set] for name in TARGETS}
    pools = {name: [row for row in strata[name] if row["task_key"] not in pin_set] for name in TARGETS}
    allocation = {name: len(selected[name]) for name in TARGETS}
    while sum(allocation.values()) < 100:
        available = [name for name in TARGETS if allocation[name] < len(strata[name])]
        if not available:
            raise ValueError("Fewer than 100 eligible rows for the difficulty split")
        deficits = [name for name in available if allocation[name] < TARGETS[name]]
        if deficits:
            choice = max(deficits, key=lambda name: TARGETS[name] - allocation[name])
        else:
            choice = max(available, key=lambda name: len(strata[name]) - allocation[name])
        allocation[choice] += 1
    for name in TARGETS:
        needed = allocation[name] - len(selected[name])
        selected[name].extend(rng.sample(pools[name], needed))
    selected_keys = {row["task_key"] for group in selected.values() for row in group}
    return [row for row in rows if row["task_key"] in selected_keys]


def largest_remainder(counts, sample_size):
    total = sum(counts.values())
    if sample_size < 0 or sample_size > total:
        raise ValueError("Sample size exceeds the available population")
    if total == 0:
        return {key: 0 for key in counts}
    allocation = {key: count * sample_size // total for key, count in counts.items()}
    left = sample_size - sum(allocation.values())
    ranking = sorted(counts, key=lambda key: (-(counts[key] * sample_size % total), key))
    for key in ranking:
        if left == 0:
            break
        if allocation[key] < counts[key]:
            allocation[key] += 1
            left -= 1
    if left:
        raise ValueError("Could not allocate the requested sample")
    return allocation


def choose_holdout(rows, rng):
    groups = defaultdict(list)
    for row in rows:
        groups[row["code"][:4]].append(row)
    counts = {key: len(groups[key]) for key in sorted(groups)}
    allocation = largest_remainder(counts, 100)
    selected_keys = {
        row["task_key"]
        for heading in sorted(groups)
        for row in rng.sample(groups[heading], allocation[heading])
    }
    return [row for row in rows if row["task_key"] in selected_keys], counts, allocation


def distribution(rows, key):
    counts = Counter(row["code"][:4] if key == "heading" else row["stratum"] for row in rows)
    if key == "stratum":
        return {name: counts[name] for name in TARGETS}
    return dict(sorted(counts.items()))


def jsonl_bytes(rows):
    return b"".join(
        (json.dumps(row["row"], ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
        .encode("utf-8")
        for row in rows
    )


def display_path(path):
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def write_outputs(outputs):
    temporary = []
    try:
        for path, content in outputs:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, mode="wb", delete=False) as handle:
                temporary.append((Path(handle.name), path))
                handle.write(content)
        for temp_path, destination in temporary:
            temp_path.replace(destination)
    finally:
        for temp_path, _ in temporary:
            temp_path.unlink(missing_ok=True)


def create_splits(*, input_path, out_diff, out_holdout, manifest_path, seed=42, pins=None):
    input_path, out_diff, out_holdout, manifest_path = map(
        Path, (input_path, out_diff, out_holdout, manifest_path)
    )
    paths = [input_path.resolve(), out_diff.resolve(), out_holdout.resolve(), manifest_path.resolve()]
    if len(set(paths)) != len(paths):
        raise ValueError("Input and output paths must be distinct")
    pins = parse_pins(pins)
    rows, input_stats = load_rows(input_path)
    if len(rows) < 200:
        raise ValueError(f"Need at least 200 unique eligible rows; found {len(rows)}")
    rng = random.Random(seed)
    diff = choose_difficulty(rows, pins, rng)
    diff_keys = {row["task_key"] for row in diff}
    remaining = [row for row in rows if row["task_key"] not in diff_keys]
    holdout, population_headings, heading_allocation = choose_holdout(remaining, rng)
    holdout_keys = {row["task_key"] for row in holdout}
    if len(diff) != 100 or len(holdout) != 100 or diff_keys & holdout_keys:
        raise ValueError("Split size or task_id disjointness invariant failed")
    diff_content, holdout_content = jsonl_bytes(diff), jsonl_bytes(holdout)

    def split_metadata(path, selected, content):
        return {
            "path": display_path(path),
            "rows": len(selected),
            "sha256": hashlib.sha256(content).hexdigest(),
            "strata": distribution(selected, "stratum"),
            "headings": distribution(selected, "heading"),
            "selection": [
                {
                    "task_id": row["row"]["task_id"],
                    "source_line": row["line"],
                    "heading": row["code"][:4],
                    "score": row["score"],
                    "stratum": row["stratum"],
                    "signals": row["signals"],
                    "schema_quirks": row["schema_quirks"],
                    "pinned": row["task_key"] in set(pins),
                }
                for row in selected
            ],
        }

    manifest = {
        "version": "hscodecomp-split-v1",
        "config": {
            "input": display_path(input_path),
            "seed": seed,
            "python_version": sys.version.split()[0],
            "sampler_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "difficulty_targets": TARGETS,
            "score_weights": WEIGHTS,
            "stratum_thresholds": {"easy_max": 1, "medium_max": 3},
            "pinned_task_ids": [next(row["row"]["task_id"] for row in rows if row["task_key"] == key)
                                for key in pins],
            "holdout_sampling": "largest-remainder heading-proportional sample after difficulty removal",
        },
        "input": {
            **input_stats,
            "strata": distribution(rows, "stratum"),
            "headings": distribution(rows, "heading"),
        },
        "holdout_population": {
            "rows": len(remaining),
            "headings": population_headings,
            "heading_allocation": heading_allocation,
            "caveat": (
                "Conditional on the difficulty split; not an unbiased sample of the original traffic, "
                "including within headings."
            ),
        },
        "diff": split_metadata(out_diff, diff, diff_content),
        "holdout": split_metadata(out_holdout, holdout, holdout_content),
        "task_id_overlap": len(diff_keys & holdout_keys),
    }
    manifest_content = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    write_outputs([(out_diff, diff_content), (out_holdout, holdout_content), (manifest_path, manifest_content)])
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--input", type=Path, default=ROOT / "data/raw/hscodecomp.jsonl")
    parser.add_argument("--out-diff", type=Path, default=ROOT / "data/split_diff_100.jsonl")
    parser.add_argument("--out-holdout", type=Path, default=ROOT / "data/split_holdout_100.jsonl")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/split_manifest_200.json")
    parser.add_argument(
        "--pin-ids", nargs="+", action="append", metavar="ID",
        help="task IDs to include in the difficulty split (spaces or commas; may be repeated)",
    )
    args = parser.parse_args()
    manifest = create_splits(
        input_path=args.input, out_diff=args.out_diff, out_holdout=args.out_holdout,
        manifest_path=args.manifest, seed=args.seed, pins=args.pin_ids,
    )
    print(f"Difficulty: {manifest['diff']['strata']}")
    print(f"Holdout: {manifest['holdout']['rows']} rows; task_id overlap: {manifest['task_id_overlap']}")
    print(f"Quarantined: {manifest['input']['quarantined_count']} lines; manifest: {args.manifest}")


if __name__ == "__main__":
    main()
