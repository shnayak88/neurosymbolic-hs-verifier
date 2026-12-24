"""Record or replay the frozen local extraction settings on the 100-row difficulty split."""

import argparse
import hashlib
import json
import platform
import tempfile
from pathlib import Path

import pydantic
import yaml
from pydantic import ValidationError

from hs_verifier.extractor import Extractor, request_cache_key
from hs_verifier.schemas import ExtractedAttributes
from hs_verifier.verifier import Verifier
from scripts.ch71_extract import (
    PROMPT,
    ROOT,
    RULES,
    GroundingError,
    ollama_provider,
    validate_grounding,
)
from scripts.ch71_frozen import (
    CONFIG,
    FrozenConfig,
    check_local_model,
    file_hash,
    frozen_request,
    implementation_hashes,
)

INPUT = ROOT / "data/split_diff_100.jsonl"
CACHE = ROOT / "artifacts/difficulty_100_frozen_cache"
OUTPUT = ROOT / "artifacts/difficulty_100_frozen.json"
VERSION = "difficulty-100-frozen-v1"


def atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, mode="wb", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(content)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def load_input(path):
    with path.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source]
    if len(rows) != 100 or any(not isinstance(row, dict) for row in rows):
        raise ValueError("The difficulty input must contain exactly 100 JSON objects")
    identifiers = [row["task_id"] for row in rows]
    if any(isinstance(value, bool) or not isinstance(value, int) for value in identifiers):
        raise ValueError("Difficulty task IDs must be integers")
    if len(set(identifiers)) != 100:
        raise ValueError("Difficulty task IDs must be unique")
    return rows


def run(
    *, mode, cache_dir=CACHE, output=OUTPUT, input_path=INPUT, config_path=CONFIG,
    rules_path=RULES, resume=False, provider=ollama_provider, check_model=check_local_model,
):
    if mode not in ("record", "replay") or (resume and mode != "record"):
        raise ValueError("Resume is only supported in record mode")
    cache_dir, output, input_path, config_path, rules_path = map(
        Path, (cache_dir, output, input_path, config_path, rules_path)
    )
    if output.resolve() in {input_path.resolve(), config_path.resolve(), rules_path.resolve()}:
        raise ValueError("Output must not overwrite an input, config, or rules file")
    if output.resolve().is_relative_to(cache_dir.resolve()):
        raise ValueError("Output must not be inside the cache directory")
    rows = load_input(input_path)
    config = FrozenConfig.model_validate_json(config_path.read_bytes())
    identity = {
        "version": VERSION,
        "input_sha256": file_hash(input_path),
        "config_sha256": file_hash(config_path),
        "rules_sha256": file_hash(rules_path),
        "prompt_sha256": hashlib.sha256(PROMPT.encode("utf-8")).hexdigest(),
        "implementation_sha256": {
            **implementation_hashes(),
            "scripts/run_difficulty_extraction.py": file_hash(Path(__file__)),
        },
        "runtime": {
            "python": platform.python_version(),
            "pydantic": pydantic.__version__,
            "pyyaml": yaml.__version__,
            "platform": platform.platform(),
        },
    }
    manifest_path = cache_dir / "manifest.json"
    if mode == "record" and not resume:
        if cache_dir.exists() and any(cache_dir.iterdir()):
            raise ValueError(f"Record mode requires an empty cache directory: {cache_dir}")
        check_model(config)
        cache_dir.mkdir(parents=True, exist_ok=True)
        manifest = {"identity": identity, "prompt": PROMPT, "entries": []}
        atomic_write(manifest_path, json_bytes(manifest))
    else:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["identity"] != identity or manifest["prompt"] != PROMPT:
            raise ValueError("Frozen run identity differs from the recorded manifest")
        if mode == "record":
            check_model(config)
    entries = manifest["entries"]
    if len(entries) > len(rows) or (mode == "replay" and len(entries) != len(rows)):
        raise ValueError("Frozen manifest has an invalid number of entries")
    verifier = Verifier(rules_path)

    def checked_provider(request):
        check_model(config)
        attributes = ExtractedAttributes.model_validate(provider(request), strict=True)
        validate_grounding(attributes, json.loads(request["product"]))
        check_model(config, require_loaded=True)
        return attributes

    def forbidden_provider(request):
        raise AssertionError("Replay called a provider")

    recorder = Extractor(cache_dir, mode="record", provider=checked_provider)
    replay = Extractor(cache_dir, mode="replay", provider=forbidden_provider)
    results = []
    for index, row in enumerate(rows):
        request = frozen_request(row, config, identity["config_sha256"])
        key = request_cache_key(request)
        cache_path = cache_dir / f"{key}.json"
        if index < len(entries):
            entry = entries[index]
            if entry["task_id"] != row["task_id"] or entry["request_key"] != key:
                raise ValueError(f"Frozen request mismatch for task {row['task_id']}")
            if entry["status"] == "error":
                results.append({
                    "task_id": row["task_id"], "hs_code": row["hs_code"],
                    "extraction_status": "error", "error": entry["error"],
                })
                continue
            if entry["status"] != "success" or file_hash(cache_path) != entry["cache_sha256"]:
                raise ValueError(f"Frozen cache checksum mismatch for task {row['task_id']}")
        else:
            if mode != "record":
                raise ValueError("Frozen replay is missing an entry")
            if cache_path.exists():
                attributes = replay.extract(request)
                validate_grounding(attributes, json.loads(request["product"]))
            else:
                try:
                    recorder.extract(request)
                except (GroundingError, ValidationError) as error:
                    entry = {
                        "task_id": row["task_id"], "request_key": key, "status": "error",
                        "error": {"type": type(error).__name__, "message": str(error)},
                    }
                    entries.append(entry)
                    atomic_write(manifest_path, json_bytes(manifest))
                    results.append({
                        "task_id": row["task_id"], "hs_code": row["hs_code"],
                        "extraction_status": "error", "error": entry["error"],
                    })
                    print(f"Task {row['task_id']} ({index + 1}/100): extraction error: {error}", flush=True)
                    continue
            entry = {
                "task_id": row["task_id"], "request_key": key, "status": "success",
                "cache_sha256": file_hash(cache_path),
            }
            entries.append(entry)
            atomic_write(manifest_path, json_bytes(manifest))

        attributes = replay.extract(request)
        validate_grounding(attributes, json.loads(request["product"]))
        code = row["hs_code"]
        configured = len(code) == 10 and verifier.tree.contains(code)
        results.append({
            "task_id": row["task_id"], "hs_code": code, "extraction_status": "success",
            "extracted_attributes": attributes.model_dump(),
            "verification": (
                {"status": "evaluated", "decision": verifier.verify(code, attributes).model_dump()}
                if configured else {"status": "not_configured"}
            ),
        })
        print(f"Validated task {row['task_id']} ({index + 1}/100)", flush=True)

    if (
        file_hash(input_path) != identity["input_sha256"]
        or file_hash(config_path) != identity["config_sha256"]
        or file_hash(rules_path) != identity["rules_sha256"]
        or {**implementation_hashes(), "scripts/run_difficulty_extraction.py": file_hash(Path(__file__))}
        != identity["implementation_sha256"]
    ):
        raise ValueError("Frozen input or implementation changed during the run")
    success = sum(result["extraction_status"] == "success" for result in results)
    audit = {
        "identity": identity,
        "config": config.model_dump(),
        "total": len(results),
        "extraction_successes": success,
        "extraction_errors": len(results) - success,
        "verification_scope": "Configured Chapter 71 paths only; other codes are not evaluated.",
        "rows": results,
    }
    audit_content = json_bytes(audit)
    if mode == "replay":
        if manifest.get("audit_sha256") != hashlib.sha256(audit_content).hexdigest():
            raise ValueError("Frozen replay audit differs from the recorded audit")
    else:
        manifest["audit_sha256"] = hashlib.sha256(audit_content).hexdigest()
        atomic_write(manifest_path, json_bytes(manifest))
    atomic_write(output, audit_content)
    print(f"Wrote {output}: {success}/100 extractions succeeded", flush=True)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("record", "replay"), default="replay")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--cache-dir", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    audit = run(
        mode=args.mode, resume=args.resume, input_path=args.input,
        cache_dir=args.cache_dir, output=args.output,
    )
    if audit["extraction_errors"]:
        raise SystemExit(f"{audit['extraction_errors']} extractions failed; see {args.output}")


if __name__ == "__main__":
    main()
