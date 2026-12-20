# Neurosymbolic HS Verifier

A scaffold for benchmarking HS-code classification and hierarchical tariff-rule
verification on `ATH-MaaS/HSCodeComp`. An LLM extracts cited product attributes;
a deterministic symbolic tree verifier checks the proposed code and applicable
rules, abstaining when required facts are unknown.

The included rules and products are synthetic illustrations, not tariff advice.

## Setup and tests

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python -m pytest
```

## Verify a product

```python
from hs_verifier.schemas import ExtractedAttributes
from hs_verifier.verifier import Verifier

attributes = ExtractedAttributes.model_validate({
	"product_type": {"value": "shirt", "citation": "T-shirt"},
	"material": {"value": "cotton", "citation": "cotton"},
	"material_percentage": {"value": 100, "citation": "100% cotton"},
})
decision = Verifier("configs/rules/hts_subset.yaml").verify("6109100010", attributes)
print(decision.model_dump())
```

Only configured 10-digit paths can be verified. An unknown or incomplete code
is a `rule_conflict`. A missing or null fact needed by an applicable rule returns
`abstain_missing_facts`, even if another rule conflicts; the trace records both.

## Extraction and benchmark scope

`Extractor(cache_dir)` defaults to replay mode and reads JSON results keyed by
the hash of the complete extraction request. A missing replay raises
`FileNotFoundError`; it never calls a provider. To populate the cache, use
`Extractor(cache_dir, mode="live", provider=provider)`, where the callable
provider accepts a `dict[str, str]` request and returns `ExtractedAttributes`.
Include the model, prompt version, and other relevant settings in the request so
they are part of the cache key. No live LLM integration is included.
The default cache is `data/cache/`; `record` remains an alias for `live`.

For Chapter 71, pass an HSCodeComp row's `product_attributes` dictionary to
`normalize_hscodecomp_attributes` and use `Verifier("configs/rules/chapter_71.yaml")`.
The tree contains the observed dataset paths, with 8-digit prefixes included as
intermediate nodes. The rules are illustrative checks, not a complete tariff
classification: `verified` means only that the configured checks passed. In
particular, `Material: Pearl` alone does not establish whether the pearl is
natural, cultured, or imitation, so the 711610 pearl example abstains until its
origin is supplied. Attribute normalization does not infer that origin from the
product title or other unstructured text.

Download `ATH-MaaS/HSCodeComp` and inspect a chapter summary with:

```sh
.venv/bin/python scripts/download_hscodecomp.py
```

The script writes all splits to `data/raw/hscodecomp.jsonl`, normalizes HS codes,
and parses product attributes. Malformed attribute JSON is retained as a string
and reported. Downloaded data is ignored by Git; no benchmark results are
included in this scaffold.