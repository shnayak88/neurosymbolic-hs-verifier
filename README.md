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
Cache filenames are the SHA-256 hex digest of the UTF-8 request serialized with
`json.dumps(request, sort_keys=True, ensure_ascii=False, separators=(",", ":"))`,
followed by `.json`.

For Chapter 71, pass an HSCodeComp row's `product_attributes` dictionary to
`normalize_hscodecomp_attributes` and use `Verifier("configs/rules/chapter_71.yaml")`.
The tree contains the observed dataset paths, with 8-digit prefixes included as
intermediate nodes. The rules are illustrative checks, not a complete tariff
classification: `verified` means only that the configured checks passed. In
particular, `Material: Pearl` alone does not establish whether the pearl is
natural, cultured, or imitation, so the 711610 pearl example abstains until its
origin is supplied. Attribute normalization does not infer that origin from the
product title or other unstructured text.

Run the deterministic baseline and export the fixed 18-row review slice with:

```sh
.venv/bin/python -m scripts.ch71_baseline
```

This reads the local `data/raw/hscodecomp.jsonl` and writes
`artifacts/ch71_baseline.json` and `artifacts/ch71_calibration_18.json`.
The source and rule hashes identify the inputs, and status rates use all Chapter
71 rows, including schema/normalizer errors, as their denominator. Each result
includes its trace and potential review flags; flags are not human-adjudicated
mismatches, and the slice is not a representative sample. Selection uses fixed
dataset task IDs and fails if a selected row or its expected code prefix changes.
The calibration export includes the original product rows for later extraction.
The baseline does not invoke an extractor provider or change rules. For 711311
the current rules cannot produce a rule conflict, and 711610 does not check
material percentage; those policy gaps require separate calibration. Traces
record rule outcomes and values, while citations are in normalized attributes.

### Chapter 71 local extraction

Start a local Ollama server with `qwen3:14b` available, then run:

```sh
.venv/bin/python -m scripts.ch71_extract --mode record
.venv/bin/python -m scripts.ch71_extract --mode replay
```

The default endpoint is `http://localhost:11434/v1`; `LLM_BASE_URL` and
`LLM_MODEL` override the endpoint and model. Only loopback endpoints are
accepted. Replay is the default and does not call the provider. The script
processes exactly the 18 calibration rows, checks each recorded response against
its replay, and writes `artifacts/ch71_calibration_18_extracted.json` only after
all rows succeed. A failed run can leave previously validated cache entries in
`data/cache/`; recording again calls the provider for each row.
To resume a failed recording without repeating valid cached requests, use
`--mode record --resume`; each reused result is validated again.
To audit an incomplete prefix without contacting the provider, use
`--mode replay --first N`. Partial outputs use a separate filename and are
labeled incomplete.

The request includes the model, endpoint, schema, prompt and product facts in the
documented cache key. It excludes the HS code, baseline and original question.
Responses must pass the Pydantic schema and verbatim citation checks before
caching and again during replay. The checks conservatively require explicit
pearl-origin phrases and material percentages next to the named material, and
read Fine/Fashion only from its attribute. Invalid responses fail explicitly.
Verbatim grounding does not establish semantic correctness or resolve
contradictory claims; inspect citations and the output before treating them as
human-reviewed facts. The decision-change flag compares complete decisions,
including traces; the separate status-change flag compares statuses only.

Download `ATH-MaaS/HSCodeComp` and inspect a chapter summary with:

```sh
.venv/bin/python scripts/download_hscodecomp.py
```

The script writes all splits to `data/raw/hscodecomp.jsonl`, normalizes HS codes,
and parses product attributes. Malformed attribute JSON is retained as a string
and reported. Downloaded raw data is ignored by Git.