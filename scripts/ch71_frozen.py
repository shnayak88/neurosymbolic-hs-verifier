"""Record or replay a single frozen Chapter 71 extraction configuration."""

import argparse
import hashlib
import json
import platform
from pathlib import Path
from typing import Literal
from urllib.request import ProxyHandler, build_opener

import pydantic
import yaml
from pydantic import BaseModel, ConfigDict, Field

from hs_verifier.extractor import Extractor, request_cache_key
from hs_verifier.schemas import AuditDecision, ExtractedAttributes
from hs_verifier.verifier import Verifier
from scripts.ch71_extract import (
    INPUT,
    ROOT,
    RULES,
    NoRedirect,
    build_request,
    local_base_url,
    ollama_provider,
    validate_grounding,
)

CONFIG = ROOT / "configs/ch71_frozen_extraction.json"
CACHE = ROOT / "artifacts/ch71_frozen_cache"
OUTPUT = ROOT / "artifacts/ch71_calibration_18_frozen.json"
IMPLEMENTATION = (
    "scripts/ch71_frozen.py",
    "scripts/ch71_extract.py",
    "src/hs_verifier/extractor.py",
    "src/hs_verifier/schemas.py",
    "src/hs_verifier/verifier.py",
    "src/hs_verifier/tree.py",
)


class FrozenConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    version: Literal["ch71-frozen-v1"]
    model: str
    model_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    ollama_version: str
    base_url: str
    context_length: int = Field(gt=0)
    temperature: float = Field(ge=0, le=2)
    seed: int = Field(ge=0)
    top_p: float = Field(gt=0, le=1)
    max_tokens: int = Field(gt=0)
    reasoning_effort: Literal["none"]


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def implementation_hashes():
    return {path: file_hash(ROOT / path) for path in IMPLEMENTATION}


def check_local_model(config, *, require_loaded=False):
    base_url = local_base_url(config.base_url)
    if not base_url.endswith("/v1"):
        raise ValueError("Frozen Ollama base URL must end in /v1")
    opener = build_opener(ProxyHandler({}), NoRedirect())

    def get_json(path):
        with opener.open(base_url[:-3] + path, timeout=10) as response:
            return json.load(response)

    version = get_json("/api/version")["version"]
    models = get_json("/api/tags")["models"]
    matching = [item for item in models if item["name"] == config.model]
    if version != config.ollama_version:
        raise ValueError(f"Ollama version mismatch: expected {config.ollama_version}, got {version}")
    if len(matching) != 1 or matching[0]["digest"] != config.model_digest:
        raise ValueError(f"Model digest mismatch or missing model: {config.model}")
    if require_loaded:
        loaded = [item for item in get_json("/api/ps")["models"] if item["name"] == config.model]
        if len(loaded) != 1 or loaded[0]["context_length"] != config.context_length:
            raise ValueError(f"Model context length mismatch or unloaded model: {config.model}")


def frozen_request(row, config, config_hash):
    request = build_request(
        row, config.model, config.base_url, constrained=True, stream=True, bounded=True,
        explicit_unknown=True, component_guard=True,
    )
    request.update({
        "version": config.version,
        "model_digest": config.model_digest,
        "ollama_version": config.ollama_version,
        "context_length": str(config.context_length),
        "config_sha256": config_hash,
        "temperature": str(config.temperature),
        "seed": str(config.seed),
        "top_p": str(config.top_p),
        "max_tokens": str(config.max_tokens),
        "reasoning_effort": config.reasoning_effort,
    })
    return request


def run_frozen(*, mode, cache_dir, output, config_path=CONFIG, input_path=INPUT,
               rules_path=RULES, provider=ollama_provider, check_model=check_local_model):
    config_path, input_path, rules_path = map(Path, (config_path, input_path, rules_path))
    cache_dir, output = map(Path, (cache_dir, output))
    if mode not in ("record", "replay"):
        raise ValueError(f"Unknown mode: {mode}")
    config = FrozenConfig.model_validate_json(config_path.read_bytes())
    local_base_url(config.base_url)
    calibration = json.loads(input_path.read_text(encoding="utf-8"))
    rows = calibration["rows"]
    if calibration["total"] != 18 or len(rows) != 18:
        raise ValueError("Calibration input must contain exactly 18 rows")
    if len({item["row"]["task_id"] for item in rows}) != 18:
        raise ValueError("Calibration task IDs must be unique")
    hashes = {
        "config_sha256": file_hash(config_path),
        "calibration_sha256": file_hash(input_path),
        "rules_sha256": file_hash(rules_path),
        "implementation_sha256": implementation_hashes(),
    }
    if calibration["rules_sha256"] != hashes["rules_sha256"]:
        raise ValueError("Current rules differ from the calibration baseline")
    verifier = Verifier(rules_path)
    manifest_path = cache_dir / "manifest.json"
    if mode == "record":
        if cache_dir.exists() and any(cache_dir.iterdir()):
            raise ValueError(f"Record mode requires an empty cache directory: {cache_dir}")
        check_model(config)
        cache_dir.mkdir(parents=True, exist_ok=True)
        manifest = None
    else:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key, value in hashes.items():
            if manifest[key] != value:
                raise ValueError(f"Frozen replay {key} mismatch")
        if manifest["version"] != config.version or len(manifest["entries"]) != 18:
            raise ValueError("Invalid frozen cache manifest")

    def checked_provider(request):
        check_model(config)
        attributes = ExtractedAttributes.model_validate(provider(request), strict=True)
        validate_grounding(attributes, json.loads(request["product"]))
        check_model(config, require_loaded=True)
        return attributes

    def forbidden_provider(request):
        raise AssertionError("Replay called a provider")

    extractor = Extractor(
        cache_dir, mode=mode, provider=checked_provider if mode == "record" else forbidden_provider
    )
    replay = Extractor(cache_dir, mode="replay", provider=forbidden_provider)
    entries, results = [], []
    for index, item in enumerate(rows):
        row = item["row"]
        baseline = AuditDecision.model_validate({
            key: item["baseline"][key] for key in ("code", "status", "trace")
        })
        if item["baseline"]["task_id"] != row["task_id"] or baseline.code != row["hs_code"]:
            raise ValueError(f"Baseline identity mismatch for task {row['task_id']}")
        request = frozen_request(row, config, hashes["config_sha256"])
        key = request_cache_key(request)
        cache_path = cache_dir / f"{key}.json"
        if manifest is not None:
            entry = manifest["entries"][index]
            if entry["task_id"] != row["task_id"] or entry["request_key"] != key:
                raise ValueError(f"Frozen request mismatch for task {row['task_id']}")
            if entry["cache_sha256"] != file_hash(cache_path):
                raise ValueError(f"Frozen cache checksum mismatch for task {row['task_id']}")
        attributes = extractor.extract(request)
        validate_grounding(attributes, json.loads(request["product"]))
        replayed = replay.extract(request)
        if attributes != replayed:
            raise ValueError(f"Record/replay mismatch for task {row['task_id']}")
        decision = verifier.verify(row["hs_code"], attributes)
        entries.append({
            "task_id": row["task_id"], "request_key": key, "cache_sha256": file_hash(cache_path),
        })
        results.append({
            "task_id": row["task_id"],
            "hs_code": row["hs_code"],
            "baseline_decision": baseline.model_dump(),
            "llm_decision": decision.model_dump(),
            "extracted_attributes": attributes.model_dump(),
            "decision_changed": decision != baseline,
            "status_changed": decision.status != baseline.status,
        })
        print(f"Validated task {row['task_id']} ({index + 1}/18)", flush=True)

    audit = {
        "version": config.version,
        "config": config.model_dump(),
        **hashes,
        "total": len(results),
        "rows": results,
    }
    audit_bytes = (json.dumps(audit, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    audit_hash = hashlib.sha256(audit_bytes).hexdigest()
    if manifest is not None:
        if manifest["audit_sha256"] != audit_hash:
            raise ValueError("Frozen replay audit differs from the recorded audit")
    else:
        manifest = {
            "version": config.version,
            **hashes,
            "runtime": {
                "python": platform.python_version(),
                "pydantic": pydantic.__version__,
                "pyyaml": yaml.__version__,
                "platform": platform.platform(),
            },
            "entries": entries,
            "audit_sha256": audit_hash,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(audit_bytes)
    print(f"Wrote {output} (18 rows; audit SHA-256 {audit_hash})")
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("record", "replay"), default="replay")
    parser.add_argument("--cache-dir", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run_frozen(mode=args.mode, cache_dir=args.cache_dir, output=args.output)


if __name__ == "__main__":
    main()
