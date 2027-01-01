import hashlib
import hmac
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.core import auth as auth_mod
from app.core import config as config_mod
from app.core.errors import AuthenticationError, ValidationAppError
from app.core.rate_limit import InMemoryRateLimiter
from app.main import _build_cors_options, app
from app.services import readiness as readiness_mod
from app.services.embedding_service import EmbeddingService
from app.services.ingestion_service import _sanitize_filename
from app.services.observability import LangfuseTracer
from app.services.storage import LocalStorageBackend

# --- CORS gating ---


@pytest.mark.parametrize("env", ["production", "test", "local"])
def test_cors_options_omit_wildcard_vercel_regex_outside_demo(env):
    options = _build_cors_options(env, "https://app.example.com")
    assert options["allow_origins"] == ["https://app.example.com"]
    assert "allow_origin_regex" not in options


def test_cors_options_include_vercel_regex_only_in_demo():
    options = _build_cors_options("demo", "https://demo.example.com")
    assert options["allow_origins"] == ["https://demo.example.com"]
    assert options["allow_origin_regex"] == r"^https://[a-zA-Z0-9-]+\.vercel\.app$"


# --- Rate limiting: IP + SHA-256 key hashing + TTL / bounded eviction ---


def test_middleware_rate_limits_by_ip_and_hashed_api_key(monkeypatch):
    seen_keys: list[str] = []

    class RecordingLimiter:
        def check(self, key: str) -> None:
            seen_keys.append(key)

    monkeypatch.setattr("app.main.rate_limiter", RecordingLimiter())
    raw_key = "super-secret-api-key"
    expected_hash = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()

    client = TestClient(app)
    client.get("/api/v1/ingestion-jobs/missing", headers={"X-API-Key": raw_key})

    assert any(k.startswith("ip:") for k in seen_keys)
    assert f"key:{expected_hash}" in seen_keys
    assert raw_key not in seen_keys
    assert not any(raw_key in k for k in seen_keys)


def test_middleware_rate_limits_unauthenticated_requests_by_ip(monkeypatch):
    seen_keys: list[str] = []

    class RecordingLimiter:
        def check(self, key: str) -> None:
            seen_keys.append(key)

    monkeypatch.setattr("app.main.rate_limiter", RecordingLimiter())

    client = TestClient(app)
    client.get("/api/v1/ingestion-jobs/missing")

    assert len(seen_keys) == 1
    assert seen_keys[0].startswith("ip:")


def test_in_memory_rate_limiter_evicts_oldest_when_max_keys_reached(monkeypatch):
    monkeypatch.setattr(config_mod.settings, "rate_limit_enabled", True)
    monkeypatch.setattr(config_mod.settings, "rate_limit_requests", 10)
    monkeypatch.setattr(config_mod.settings, "rate_limit_window_seconds", 60)

    limiter = InMemoryRateLimiter(max_keys=3)
    limiter.check("k1")
    limiter.check("k2")
    limiter.check("k3")
    limiter.check("k4")

    assert len(limiter._requests) == 3
    assert "k1" not in limiter._requests
    assert set(limiter._requests.keys()) == {"k2", "k3", "k4"}


def test_in_memory_rate_limiter_prunes_expired_keys(monkeypatch):
    monkeypatch.setattr(config_mod.settings, "rate_limit_enabled", True)
    monkeypatch.setattr(config_mod.settings, "rate_limit_requests", 10)
    monkeypatch.setattr(config_mod.settings, "rate_limit_window_seconds", 10)

    now = [100.0]
    monkeypatch.setattr("app.core.rate_limit.time.monotonic", lambda: now[0])

    limiter = InMemoryRateLimiter(max_keys=10)
    limiter.check("stale-key")
    now[0] = 115.0  # past 10s window
    limiter.check("fresh-key")

    assert "stale-key" not in limiter._requests
    assert "fresh-key" in limiter._requests


# --- Constant-time auth comparison ---


def test_require_auth_uses_hmac_compare_digest(monkeypatch):
    monkeypatch.setattr(config_mod.settings, "admin_api_keys", SecretStr("admin-secret"))
    monkeypatch.setattr(config_mod.settings, "user_api_keys", SecretStr("user-secret:u1:team"))

    with patch.object(auth_mod.hmac, "compare_digest", wraps=hmac.compare_digest) as spy:
        ctx = auth_mod.require_auth("user-secret")
        assert ctx.user_id == "u1"
        assert ctx.groups == ["team"]
        assert spy.call_count >= 2

    with pytest.raises(AuthenticationError):
        auth_mod.require_auth("wrong-key")


def test_require_auth_rejects_non_ascii_api_key_with_auth_error(monkeypatch):
    monkeypatch.setattr(config_mod.settings, "admin_api_keys", SecretStr("admin-secret"))
    monkeypatch.setattr(config_mod.settings, "user_api_keys", SecretStr("user-secret:u1:team"))

    with pytest.raises(AuthenticationError):
        auth_mod.require_auth("café")


# --- Embedding fallback restricted to local/demo ---


def test_embedding_service_reraises_in_production(monkeypatch):
    class FailingEmbeddings:
        def create(self, **kwargs):
            raise RuntimeError("openai outage")

    class FailingClient:
        embeddings = FailingEmbeddings()

    monkeypatch.setattr(config_mod.settings, "app_env", "production")
    service = EmbeddingService(client=FailingClient())

    with pytest.raises(RuntimeError, match="openai outage"):
        service.embed_texts.__wrapped__(service, ["hello"])


def test_embedding_service_falls_back_in_demo(monkeypatch):
    class FailingEmbeddings:
        def create(self, **kwargs):
            raise RuntimeError("openai outage")

    class FailingClient:
        embeddings = FailingEmbeddings()

    monkeypatch.setattr(config_mod.settings, "app_env", "demo")
    service = EmbeddingService(client=FailingClient())

    vectors = service.embed_texts.__wrapped__(service, ["hello"])
    assert len(vectors) == 1
    assert len(vectors[0]) == config_mod.settings.embedding_dimension


# --- Langfuse SecretStr unwrapping ---


def test_langfuse_tracer_unwraps_secret_str(monkeypatch):
    captured = {}

    class FakeLangfuse:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setitem(sys.modules, "langfuse", SimpleNamespace(Langfuse=FakeLangfuse))
    monkeypatch.setattr(config_mod.settings, "langfuse_enabled", True)
    monkeypatch.setattr(config_mod.settings, "langfuse_public_key", SecretStr("pk-live-123"))
    monkeypatch.setattr(config_mod.settings, "langfuse_secret_key", SecretStr("sk-live-456"))

    tracer = LangfuseTracer()
    assert tracer.enabled is True
    assert captured["public_key"] == "pk-live-123"
    assert captured["secret_key"] == "sk-live-456"
    assert isinstance(captured["public_key"], str)
    assert isinstance(captured["secret_key"], str)


# --- Filename sanitization & LocalStorageBackend confinement ---


def test_sanitize_filename_strips_paths_and_rejects_traversal():
    assert _sanitize_filename("../../etc/passwd.pdf") == "passwd.pdf"
    assert _sanitize_filename(r"C:\Users\bob\report.pdf") == "report.pdf"
    assert _sanitize_filename("simple.pdf") == "simple.pdf"

    for bad in ("", "   ", ".", ".."):
        with pytest.raises(ValidationAppError):
            _sanitize_filename(bad)


def test_local_storage_rejects_path_traversal(tmp_path):
    root = tmp_path / "storage"
    outside = tmp_path / "secret.txt"
    outside.write_text("top-secret", encoding="utf-8")

    storage = LocalStorageBackend(root=root)

    with pytest.raises(ValueError):
        storage.put_bytes("../escape.txt", b"bad")

    with pytest.raises(ValueError):
        storage.get_bytes(f"local://{outside.resolve().as_posix()}")

    with pytest.raises(ValueError):
        storage.delete(f"local://{outside.resolve().as_posix()}")

    assert outside.exists()


# --- Readiness error sanitization ---


def test_readiness_checks_sanitize_raw_exceptions(monkeypatch):
    class SecretErrorDB:
        def execute(self, statement):
            raise RuntimeError("postgresql://user:supersecret@db.internal:5432/prod")

    monkeypatch.setattr(readiness_mod, "is_sqlite_url", lambda: False)
    monkeypatch.setattr(
        readiness_mod,
        "build_storage_backend",
        lambda: (_ for _ in ()).throw(RuntimeError("s3 secret key leaked")),
    )

    result = readiness_mod.readiness_check(SecretErrorDB())

    assert result["ready"] is False
    for name in ("db", "pgvector", "alembic", "storage"):
        assert result["checks"][name]["ok"] is False
        error = result["checks"][name]["error"]
        assert "supersecret" not in error
        assert "db.internal" not in error
        assert "s3 secret" not in error
