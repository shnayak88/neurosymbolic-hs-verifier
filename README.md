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
New requests stream the response for progress; replay also accepts earlier
non-streaming cache entries, and the audit records each request version.
For slow Qwen3 thinking responses, `--mode record --resume --bounded` disables
thinking and caps new responses at 1024 tokens. Truncated responses fail rather
than being cached. The output records per-row settings because bounded results
may differ from earlier model-default results.
Comma-separated unknown placeholders such as `None,None` are not facts. In
bounded mode, an explicitly unknown metal-type attribute is conservatively
left null, and invalid older cache entries are reported and re-recorded.
Component or plating claims alone do not establish the whole product material;
bounded mode abstains on overall material when that distinction is ambiguous.
Responses must pass the Pydantic schema and verbatim citation checks before
caching and again during replay. The checks conservatively require explicit
pearl-origin phrases and material percentages next to the named material, and
read Fine/Fashion only from its attribute. Invalid responses fail explicitly.
Verbatim grounding does not establish semantic correctness or resolve
contradictory claims; inspect citations and the output before treating them as
human-reviewed facts. The decision-change flag compares complete decisions,
including traces; the separate status-change flag compares statuses only.

### Frozen 18-row run

The frozen run uses one configuration for all rows, defined in
`configs/ch71_frozen_extraction.json`: the model digest, Ollama version,
context length, sampling seed and parameters are pinned. The corresponding
`artifacts/ch71_frozen_cache/` contains the 18 replay responses and a manifest
with request, response, input, rule, implementation and audit hashes.
Share the frozen config, cache directory, audit, calibration input, rules and
implementation together; `data/cache/` remains Git-ignored.

Reproduce the recorded audit without an LLM or network:

```sh
.venv/bin/python -m scripts.ch71_frozen --mode replay
```

For a fresh model run, use a **new empty** cache directory:

```sh
.venv/bin/python -m scripts.ch71_frozen --mode record \
  --cache-dir data/cache/ch71_frozen_comparison \
  --output data/cache/ch71_frozen_comparison.json
cmp artifacts/ch71_calibration_18_frozen.json data/cache/ch71_frozen_comparison.json
```

Recording checks the local model digest, Ollama version and loaded context
length. It never falls back to older cache versions. Replay validates the
manifest and requires identical audit bytes, with no provider call. A fresh
model run uses the same settings, but identical output across hardware or
backends is not guaranteed; `cmp` explicitly checks for drift.

Download `ATH-MaaS/HSCodeComp` and inspect a chapter summary with:

```sh
.venv/bin/python scripts/download_hscodecomp.py
```

The script writes all splits to `data/raw/hscodecomp.jsonl`, normalizes HS codes,
and parses product attributes. Malformed attribute JSON is retained as a string
and reported. Downloaded raw data is ignored by Git.

### Difficulty and holdout splits

The sampler uses **all chapters**, not only Chapter 71, and needs at least 200
distinct eligible task IDs. Run it locally without an LLM:

```sh
.venv/bin/python -m scripts.sample_hscodecomp_200 --seed 42
```

By default this reads `data/raw/hscodecomp.jsonl` and writes
`data/split_diff_100.jsonl`, `data/split_holdout_100.jsonl`, and
`data/split_manifest_200.json`. Use `--input`, `--out-diff`, `--out-holdout`
and `--manifest` to change those paths. Optionally add
`--pin-ids 1,233,261` (or space-separated IDs) to include review cases in the
difficulty sample; pins count toward its quotas and are recorded in the
manifest. Missing, duplicate, or more than 100 pinned IDs fail explicitly.

Scores use only source data: missing Material (+2), missing Metals Type (+1),
composite delimiters in each (+1 each), title/Material pearl mismatch (+2),
title/attribute metal mismatch (+2), key or schema quirks (+1), and 7116/7117
headings (+1). Key aliases and sentinel values are normalized for scoring,
but output rows retain their original data. These are review heuristics, not
verified contradictions. Scores of 0-1 are easy, 2-3 medium, and 4+ hard.
The targets are 30/40/30; pins take precedence, and unavailable quotas are
filled from other strata. The manifest includes per-row signals and actual
distributions.

The holdout is sampled **after** the difficulty split, proportional to
four-digit headings in the remaining pool using largest-remainder rounding.
It is therefore conditional on that selection, not an unbiased sample of the
original traffic (including within headings). Invalid JSON/UTF-8 lines,
missing or duplicate task IDs, and invalid HS codes are logged to stderr and
listed with line numbers and reasons in the manifest. The first valid
occurrence of a duplicate ID is retained. The command fails if 200 usable
unique rows do not remain or if split sizes or disjointness fail.

The manifest records the source and output SHA-256 hashes, seed, Python
version, sampler hash, quotas, pins, and heading/stratum distributions.
Reproducibility requires the same source, sampler, Python version, seed, and
pins; changing output paths changes the manifest paths but not split bytes.

### Frozen difficulty-split extraction

The difficulty split covers all chapters. The following records local model
extractions using the settings in `configs/ch71_frozen_extraction.json` and the
current prompt, into a new cache separate from the 18-row run:

```sh
.venv/bin/python -m scripts.run_difficulty_extraction --mode record
```

Recording requires an empty `artifacts/difficulty_100_frozen_cache/`, checks the
local Ollama version, model digest, and loaded context length, and checkpoints
each row. If interrupted, use `--mode record --resume`; the run refuses to
resume if the input, configuration, prompt, code, rules, or runtime fingerprint
has changed. Schema and citation-validation failures are recorded explicitly;
they are not cached as successful extractions and are not retried on resume.
Other errors interrupt the run. The command exits unsuccessfully if any row
failed.

The final audit is `artifacts/difficulty_100_frozen.json`. Only configured
Chapter 71 codes receive symbolic decisions; other codes are marked
`not_configured`, not rule conflicts. Replay uses no model and verifies the
manifest, request and cache hashes, and audit hash:

```sh
.venv/bin/python -m scripts.run_difficulty_extraction --mode replay
```

The new manifest fingerprints the latest prompt and implementation separately
from the original 18-row cache. Fresh model generations are not guaranteed to
match across different hardware or backends, even with the pinned settings.