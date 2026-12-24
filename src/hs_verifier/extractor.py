"""Replay-first interface for an externally supplied extraction provider."""

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Literal, Protocol

from hs_verifier.schemas import CitedField, ExtractedAttributes

DEFAULT_CACHE_DIR = Path("data/cache")
ATTRIBUTE_KEYS = {
    "Material": "material",
    "Metals Type": "metals_type",
    "Fine or Fashion": "fine_or_fashion",
    "Item Type": "product_type",
}
UNKNOWN_VALUES = {"", "none", "null", "unknown", "n/a", "not specified"}


def normalize_hscodecomp_attributes(raw: Mapping[str, object]) -> ExtractedAttributes:
    fields = {}
    for source, target in ATTRIBUTE_KEYS.items():
        value = raw.get(source)
        if not isinstance(value, str):
            continue
        normalized = value.strip().casefold()
        if normalized in UNKNOWN_VALUES:
            continue
        fields[target] = CitedField[str](value=normalized, citation=f"{source}: {value}")
        if source == "Material":
            pearl_types = {
                "natural pearl": "natural",
                "cultured pearl": "cultured",
                "imitation pearl": "imitation",
                "simulated pearl": "simulated",
            }
            if normalized in pearl_types:
                fields["pearl_type"] = CitedField[str](
                    value=pearl_types[normalized], citation=f"{source}: {value}"
                )
    return ExtractedAttributes(**fields)


class ExtractionProvider(Protocol):
    def __call__(self, request: dict[str, str]) -> ExtractedAttributes: ...


def request_cache_key(request: dict[str, str]) -> str:
    content = json.dumps(request, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


class Extractor:
    def __init__(
        self,
        cache_dir: str | Path = DEFAULT_CACHE_DIR,
        *,
        mode: Literal["replay", "live", "record"] = "replay",
        provider: ExtractionProvider | None = None,
    ) -> None:
        if mode not in ("replay", "live", "record"):
            raise ValueError(f"Unknown extraction mode: {mode}")
        if mode in ("live", "record") and provider is None:
            raise ValueError("Live mode requires an extraction provider")
        self.cache_dir = Path(cache_dir)
        self.mode = mode
        self.provider = provider

    def extract(self, request: dict[str, str]) -> ExtractedAttributes:
        key = request_cache_key(request)
        path = self.cache_dir / f"{key}.json"
        if self.mode == "replay":
            if not path.is_file():
                raise FileNotFoundError(f"No extraction replay for request {key}")
            return ExtractedAttributes.model_validate_json(path.read_text(encoding="utf-8"))
        assert self.provider is not None
        attributes = ExtractedAttributes.model_validate(self.provider(request))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(attributes.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return attributes