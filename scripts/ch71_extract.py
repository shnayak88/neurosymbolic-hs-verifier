"""Record or replay grounded LLM extraction for the Chapter 71 calibration slice."""

import argparse
import hashlib
import ipaddress
import json
import os
import re
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from hs_verifier.extractor import UNKNOWN_VALUES, Extractor
from hs_verifier.schemas import AuditDecision, ExtractedAttributes
from hs_verifier.verifier import Verifier

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "artifacts/ch71_calibration_18.json"
OUTPUT = ROOT / "artifacts/ch71_calibration_18_extracted.json"
RULES = ROOT / "configs/rules/chapter_71.yaml"
CACHE = ROOT / "data/cache"
PROMPT = """Extract only explicitly stated product facts from the supplied JSON.
Return an ExtractedAttributes JSON object. Use null for facts not stated or
ambiguous; never infer pearl origin or material percentage from general claims,
and do not resolve contradictions by changing or inventing a field.
For each non-null value, provide a non-empty citation copied verbatim from the
relevant input field. Each textual value must appear in its citation, ignoring
case. fine_or_fashion must come only from the Fine or Fashion attribute.
For example, "Item Type": "PENDANTS" can support
{"value": "PENDANTS", "citation": "PENDANTS"}. Never use a null citation for
a non-null value; if no exact supporting quote exists, return null for the field.
For pearl_type cite the exact adjacent phrase "natural pearl", "cultured pearl",
"imitation pearl", or "simulated pearl" (or the plural form).
For material_percentage cite an explicit percentage directly
adjacent to the stated material and include the material field.
Do not use the literal strings None, null, unknown, or N/A as facts."""

FIELD_SOURCES = {
    "product_type": ("Item Type", "Jewelry Type", "Charms Type", "Pendants Type"),
    "material": ("Material", "Belts Material", "Setting Material", "Metal Material", "Main Stone"),
    "material_percentage": ("Material", "Material Composition", "Composition"),
    "metals_type": ("Metals Type", "Metal Type", "Metal Material"),
    "fine_or_fashion": ("Fine or Fashion",),
    "pearl_type": ("Pearl Type", "Material", "Main Stone"),
}
TITLE_SOURCES = {"product_type", "material", "material_percentage", "metals_type", "pearl_type"}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def local_base_url(base_url):
    parts = urlsplit(base_url)
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.username or parts.password:
        raise ValueError("LLM base URL must be a local HTTP(S) URL without credentials")
    try:
        loopback = ipaddress.ip_address(parts.hostname).is_loopback
    except ValueError:
        loopback = parts.hostname.lower() == "localhost"
    if not loopback or parts.query or parts.fragment:
        raise ValueError("LLM base URL must use a loopback host and have no query or fragment")
    return base_url.rstrip("/")


def product_input(row):
    raw = row["product_attributes"]
    if not isinstance(raw, dict):
        raise TypeError("product_attributes must be an object")
    return {
        "product_name": row["product_name"],
        "product_attributes": raw,
        **{f"cate_lv{level}_desc": row.get(f"cate_lv{level}_desc") for level in range(1, 6)},
    }


def response_schema(product, *, constrained=False):
    schema = ExtractedAttributes.model_json_schema()
    schema["required"] = list(schema["properties"])
    for definition in schema["$defs"].values():
        properties = definition["properties"]
        properties["value"] = next(
            option for option in properties["value"]["anyOf"] if option.get("type") != "null"
        )
        properties["citation"] = {"type": "string", "minLength": 1}
        definition["required"] = ["value", "citation"]
    category = product["product_attributes"].get("Fine or Fashion")
    if not isinstance(category, str) or category.strip().casefold() in UNKNOWN_VALUES:
        schema["properties"]["fine_or_fashion"] = {"type": "null"}
    pearl_sources = [product["product_name"]]
    pearl_sources.extend(product["product_attributes"].get(key) for key in FIELD_SOURCES["pearl_type"])
    pearl_options = []
    for kind in ("natural", "cultured", "imitation", "simulated"):
        citations = sorted({
            match.group()
            for source in pearl_sources if isinstance(source, str)
            for match in re.finditer(rf"\b{kind}\s+pearls?\b", source, re.IGNORECASE)
        })
        if citations:
            pearl_options.append({
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "value": {"const": kind},
                    "citation": {"enum": citations},
                },
                "required": ["value", "citation"],
            })
    if pearl_options:
        schema["properties"]["pearl_type"] = {"anyOf": [{"type": "null"}, *pearl_options]}
    elif constrained:
        schema["properties"]["pearl_type"] = {"type": "null"}
    if constrained:
        percentage_sources = [product["product_name"]]
        percentage_sources.extend(
            product["product_attributes"].get(key) for key in FIELD_SOURCES["material_percentage"]
        )
        if not any(
            isinstance(source, str) and re.search(r"\d\s*%", source)
            for source in percentage_sources
        ):
            schema["properties"]["material_percentage"] = {"type": "null"}
    return schema


def validate_grounding(attributes, product):
    raw = product["product_attributes"]
    for name in ExtractedAttributes.model_fields:
        field = getattr(attributes, name)
        if field is None or field.value is None:
            continue
        citation = field.citation
        if not isinstance(citation, str) or not citation.strip():
            raise ValueError(f"{name}: non-null value requires a non-empty citation")
        sources = [raw.get(key) for key in FIELD_SOURCES[name]]
        if name in TITLE_SOURCES:
            sources.append(product["product_name"])
        if name == "product_type":
            sources.extend(product[f"cate_lv{level}_desc"] for level in range(1, 6))
        if not any(isinstance(source, str) and citation in source for source in sources):
            raise ValueError(f"{name}: citation is not verbatim in a relevant input field")
        if name == "material_percentage":
            material = attributes.material
            if material is None or not material.value or not material.value.strip():
                raise ValueError("material_percentage: explicitly stated material is required")
            escaped_material = re.escape(material.value.strip())
            pattern = (
                rf"(?<![\d.])(\d+(?:\.\d+)?)\s*%\s*{escaped_material}\b"
                rf"|\b{escaped_material}\s+(\d+(?:\.\d+)?)\s*%"
            )
            matches = [left or right for left, right in re.findall(pattern, citation, re.IGNORECASE)]
            if not any(float(value) == field.value for value in matches):
                raise ValueError("material_percentage: citation must state the material percentage")
        else:
            value = field.value
            if not isinstance(value, str) or value.strip().casefold() in UNKNOWN_VALUES:
                raise ValueError(f"{name}: value must be an explicitly stated fact")
            if value.casefold() not in citation.casefold():
                raise ValueError(f"{name}: value is not present in the citation")
            if name == "fine_or_fashion" and value.casefold() != raw["Fine or Fashion"].strip().casefold():
                raise ValueError("fine_or_fashion: value must match the explicit attribute")
            if name == "pearl_type":
                if value.casefold() not in {"natural", "cultured", "imitation", "simulated"}:
                    raise ValueError("pearl_type: unsupported origin")
                if not re.search(rf"\b{re.escape(value)}\s+pearls?\b", citation, re.IGNORECASE):
                    raise ValueError("pearl_type: citation must explicitly identify the pearl type")


def build_request(row, model, base_url, *, constrained=False):
    product = product_input(row)
    return {
        "version": "ch71-grounded-extraction-v2" if constrained else "ch71-grounded-extraction-v1",
        "task_id": str(row["task_id"]),
        "model": model,
        "base_url": local_base_url(base_url),
        "temperature": "0",
        "system": PROMPT,
        "schema": json.dumps(response_schema(product, constrained=constrained), sort_keys=True),
        "product": json.dumps(product, sort_keys=True, ensure_ascii=False),
    }


def ollama_provider(request):
    body = {
        "model": request["model"],
        "temperature": float(request["temperature"]),
        "stream": False,
        "messages": [
            {"role": "system", "content": request["system"]},
            {"role": "user", "content": request["product"]},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "extracted_attributes",
                "strict": True,
                "schema": json.loads(request["schema"]),
            },
        },
    }
    http_request = Request(
        f'{local_base_url(request["base_url"])}/chat/completions',
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    opener = build_opener(ProxyHandler({}), NoRedirect())
    with opener.open(http_request, timeout=900) as response:
        result = json.load(response)
    choice = result["choices"][0]
    if choice.get("finish_reason") != "stop":
        raise ValueError(f'Model response did not finish normally: {choice.get("finish_reason")!r}')
    return ExtractedAttributes.model_validate_json(choice["message"]["content"], strict=True)


def extract_calibration(
    calibration, *, cache_dir, mode, model, base_url, provider, resume=False, first=None
):
    rows = calibration["rows"]
    if calibration["total"] != 18 or len(rows) != 18:
        raise ValueError("Calibration input must contain exactly 18 rows")
    if len({item["row"]["task_id"] for item in rows}) != 18:
        raise ValueError("Calibration task IDs must be unique")
    if first is not None:
        if mode != "replay" or not 1 <= first <= len(rows):
            raise ValueError("--first requires replay mode and a count between 1 and 18")
        rows = rows[:first]
    rules_hash = hashlib.sha256(RULES.read_bytes()).hexdigest()
    if calibration["rules_sha256"] != rules_hash:
        raise ValueError("Current rules differ from the calibration baseline")
    verifier = Verifier(RULES)

    def checked_provider(request):
        attributes = ExtractedAttributes.model_validate(provider(request), strict=True)
        validate_grounding(attributes, json.loads(request["product"]))
        return attributes

    def forbidden_provider(request):
        raise AssertionError("Replay called a provider")

    extractor = Extractor(cache_dir, mode=mode, provider=checked_provider)
    replay = Extractor(cache_dir, mode="replay", provider=forbidden_provider)
    results = []
    for item in rows:
        row = item["row"]
        baseline = AuditDecision.model_validate({
            key: item["baseline"][key] for key in ("code", "status", "trace")
        })
        if item["baseline"]["task_id"] != row["task_id"] or baseline.code != row["hs_code"]:
            raise ValueError(f"Baseline identity mismatch for task {row['task_id']}")
        requests = [
            build_request(row, model, base_url, constrained=True),
            build_request(row, model, base_url),
        ]
        try:
            if mode == "replay" or resume:
                attributes = None
                for request in requests:
                    try:
                        attributes = replay.extract(request)
                    except FileNotFoundError:
                        continue
                    break
                if attributes is None:
                    request = requests[0]
                    attributes = extractor.extract(request)
            else:
                request = requests[0]
                attributes = extractor.extract(request)
        except ValueError as error:
            raise ValueError(f"Task {row['task_id']}: {error}") from error
        validate_grounding(attributes, json.loads(request["product"]))
        replayed = replay.extract(request)
        validate_grounding(replayed, json.loads(request["product"]))
        if attributes != replayed:
            raise ValueError(f"Record/replay mismatch for task {row['task_id']}")
        decision = verifier.verify(row["hs_code"], attributes)
        results.append({
            "task_id": row["task_id"],
            "hs_code": row["hs_code"],
            "baseline_decision": baseline.model_dump(),
            "llm_decision": decision.model_dump(),
            "extracted_attributes": attributes.model_dump(),
            "decision_changed": decision != baseline,
            "status_changed": decision.status != baseline.status,
        })
        print(f"Validated task {row['task_id']} ({len(results)}/{len(rows)})", flush=True)
    return {
        "source_sha256": calibration["source_sha256"],
        "rules_sha256": rules_hash,
        "model": model,
        "base_url": local_base_url(base_url),
        "total": len(results),
        "expected_total": calibration["total"],
        "complete": len(results) == calibration["total"],
        "rows": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("record", "replay"), default="replay")
    parser.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1"))
    parser.add_argument("--model", default=os.environ.get("LLM_MODEL", "qwen3:14b"))
    parser.add_argument("--cache-dir", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true", help="reuse valid cache entries when recording")
    parser.add_argument("--first", type=int, help="replay only the first N calibration rows")
    args = parser.parse_args()
    calibration = json.loads(INPUT.read_text(encoding="utf-8"))
    output = extract_calibration(
        calibration, cache_dir=args.cache_dir, mode=args.mode,
        model=args.model, base_url=args.base_url, provider=ollama_provider,
        resume=args.resume, first=args.first,
    )
    output_path = args.output or (
        OUTPUT if output["complete"] else ROOT / f"artifacts/ch71_calibration_{output['total']}_extracted.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output_path} ({len(output['rows'])} rows; replay matched)")


if __name__ == "__main__":
    main()
