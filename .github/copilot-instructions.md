# Repository conventions

- Keep probabilistic LLM perception strictly separate from deterministic symbolic verification.
- Never guess when a required product attribute is missing or null; return `abstain_missing_facts`.
- Default to replay mode in tests; do not require live API keys.
- Always run `pytest` after editing verifier or schema logic.