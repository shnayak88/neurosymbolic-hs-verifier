import io
import json

import pytest

from hs_verifier.schemas import ExtractedAttributes
from scripts import ch71_frozen


def test_clean_record_and_offline_replay_match(tmp_path):
    requests = []
    model_checks = []

    def provider(request):
        requests.append(request)
        return ExtractedAttributes()

    def check_model(config, *, require_loaded=False):
        model_checks.append(require_loaded)

    cache = tmp_path / "cache"
    recorded = tmp_path / "recorded.json"
    replayed = tmp_path / "replayed.json"
    first = ch71_frozen.run_frozen(
        mode="record", cache_dir=cache, output=recorded,
        provider=provider, check_model=check_model,
    )
    assert len(requests) == 18
    assert len(list(cache.glob("*.json"))) == 19
    assert all(request["version"] == "ch71-frozen-v1" for request in requests)
    assert all(request["seed"] == "42" and request["top_p"] == "1.0" for request in requests)
    assert all(request["reasoning_effort"] == "none" and request["max_tokens"] == "1024"
               for request in requests)
    assert model_checks.count(True) == 18

    def forbidden(*args, **kwargs):
        pytest.fail("Replay must not call the provider or model server")

    second = ch71_frozen.run_frozen(
        mode="replay", cache_dir=cache, output=replayed,
        provider=forbidden, check_model=forbidden,
    )
    assert first == second
    assert recorded.read_bytes() == replayed.read_bytes()


def test_nonempty_record_cache_is_rejected_without_overwriting(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    existing = cache / "existing.json"
    existing.write_text("original", encoding="utf-8")
    with pytest.raises(ValueError, match="requires an empty cache"):
        ch71_frozen.run_frozen(mode="record", cache_dir=cache, output=tmp_path / "out.json")
    assert existing.read_text(encoding="utf-8") == "original"


def test_replay_rejects_modified_cache(tmp_path):
    cache = tmp_path / "cache"
    ch71_frozen.run_frozen(
        mode="record", cache_dir=cache, output=tmp_path / "record.json",
        provider=lambda request: ExtractedAttributes(), check_model=lambda *args, **kwargs: None,
    )
    manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    cached = cache / f'{manifest["entries"][0]["request_key"]}.json'
    cached.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="cache checksum mismatch"):
        ch71_frozen.run_frozen(mode="replay", cache_dir=cache, output=tmp_path / "replay.json")


def test_replay_rejects_changed_implementation(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    ch71_frozen.run_frozen(
        mode="record", cache_dir=cache, output=tmp_path / "record.json",
        provider=lambda request: ExtractedAttributes(), check_model=lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(ch71_frozen, "implementation_hashes", lambda: {"changed": "hash"})
    with pytest.raises(ValueError, match="implementation_sha256 mismatch"):
        ch71_frozen.run_frozen(mode="replay", cache_dir=cache, output=tmp_path / "replay.json")


@pytest.mark.parametrize("mismatch", ["version", "digest"])
def test_model_version_and_digest_mismatch_are_rejected(monkeypatch, mismatch):
    config = ch71_frozen.FrozenConfig.model_validate_json(ch71_frozen.CONFIG.read_bytes())

    class FakeOpener:
        def open(self, url, timeout):
            if url.endswith("/api/version"):
                result = {"version": "different" if mismatch == "version" else config.ollama_version}
            else:
                digest = "different" if mismatch == "digest" else config.model_digest
                result = {"models": [{"name": config.model, "digest": digest}]}
            return io.BytesIO(json.dumps(result).encode())

    monkeypatch.setattr(ch71_frozen, "build_opener", lambda *handlers: FakeOpener())
    with pytest.raises(ValueError, match=f"{mismatch} mismatch"):
        ch71_frozen.check_local_model(config)


def test_model_identity_and_context_mismatch_are_rejected(monkeypatch):
    config = ch71_frozen.FrozenConfig.model_validate_json(ch71_frozen.CONFIG.read_bytes())

    class FakeOpener:
        def open(self, url, timeout):
            if url.endswith("/api/version"):
                result = {"version": config.ollama_version}
            elif url.endswith("/api/tags"):
                result = {"models": [{"name": config.model, "digest": config.model_digest}]}
            else:
                result = {"models": [{"name": config.model, "context_length": 2048}]}
            return io.BytesIO(json.dumps(result).encode())

    monkeypatch.setattr(ch71_frozen, "build_opener", lambda *handlers: FakeOpener())
    with pytest.raises(ValueError, match="context length mismatch"):
        ch71_frozen.check_local_model(config, require_loaded=True)
