"""Tests for generic OpenAI-compatible remote backends and Keychain auth."""
import json
import subprocess
from pathlib import Path
from unittest import mock

import httpx
import pytest
from fastapi.testclient import TestClient

import harmony_proxy
from remote_backends import (
    KeychainSecretResolver,
    RemoteBackend,
    RemoteBackendRegistry,
    load_remote_backends,
    normalize_base_url,
)


def test_normalize_base_url_strips_trailing_slash_and_v1():
    assert normalize_base_url("http://gpu.local:8080/v1") == "http://gpu.local:8080"
    assert normalize_base_url("http://gpu.local:8080/v1/") == "http://gpu.local:8080"
    assert normalize_base_url("http://gpu.local:8080/") == "http://gpu.local:8080"
    assert normalize_base_url("https://api.example.com/proxy/v1/") == "https://api.example.com/proxy"


def test_load_remote_backends_from_yaml(tmp_path: Path):
    cfg = tmp_path / "remote_backends.yaml"
    cfg.write_text(
        "backends:\n"
        "  gpu:\n"
        "    base_url: http://gpu.local:8080/v1\n"
        "    keychain_service: apikey:GPU_API_KEY\n"
        "    timeout_models: 4.5\n"
    )
    registry = load_remote_backends(cfg, model_prefix="ms/")
    backend = registry.backends["gpu"]
    assert backend.base_url == "http://gpu.local:8080"
    assert backend.keychain_service == "apikey:GPU_API_KEY"
    assert backend.timeout_models == 4.5


def test_load_remote_backends_missing_file_returns_empty(tmp_path: Path):
    registry = load_remote_backends(tmp_path / "does_not_exist.yaml", model_prefix="ms/")
    assert registry.backends == {}


def test_resolve_model_matches_prefixed_and_preserves_nested_slashes():
    registry = RemoteBackendRegistry(
        backends={"gpu": RemoteBackend(name="gpu", base_url="http://gpu.local:8080")},
        model_prefix="ms/",
    )
    resolved = registry.resolve_model("ms/gpu/Qwen/Qwen3-32B")
    assert resolved is not None
    backend, upstream_model = resolved
    assert backend.name == "gpu"
    assert upstream_model == "Qwen/Qwen3-32B"

    # Also resolves unprefixed gpu/<model>, ignores unrelated or empty model names
    assert registry.resolve_model("gpu/llama-3")[1] == "llama-3"
    assert registry.resolve_model("ms/gpu/") is None
    assert registry.resolve_model("ms/gemma4-26b-a4b-it-q4_k_m") is None


def test_keychain_resolver_reads_and_caches_and_refreshes():
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        val = "secret-v1\n" if len(calls) == 1 else "secret-v2\n"
        return subprocess.CompletedProcess(cmd, 0, stdout=val, stderr="")

    resolver = KeychainSecretResolver(runner=fake_run, account="alice")
    backend = RemoteBackend(
        name="gpu",
        base_url="http://gpu.local:8080",
        keychain_service="apikey:GPU_API_KEY",
    )

    assert resolver.auth_headers(backend) == {"Authorization": "Bearer secret-v1"}
    assert resolver.auth_headers(backend) == {"Authorization": "Bearer secret-v1"}
    assert len(calls) == 1
    assert calls[0] == [
        "/usr/bin/security",
        "find-generic-password",
        "-a",
        "alice",
        "-s",
        "apikey:GPU_API_KEY",
        "-w",
    ]

    # Force refresh picks up rotated key
    assert resolver.auth_headers(backend, force_refresh=True) == {"Authorization": "Bearer secret-v2"}
    assert len(calls) == 2


def test_keychain_resolver_env_override_takes_precedence(monkeypatch):
    monkeypatch.setenv("TEST_REMOTE_KEY", "from-env")
    called = False

    def should_not_run(cmd, **kwargs):
        nonlocal called
        called = True
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="err")

    resolver = KeychainSecretResolver(runner=should_not_run, account="alice")
    backend = RemoteBackend(
        name="gpu",
        base_url="http://gpu.local:8080",
        keychain_service="apikey:TEST_REMOTE_KEY",
        env_var="TEST_REMOTE_KEY",
    )
    assert resolver.auth_headers(backend) == {"Authorization": "Bearer from-env"}
    assert not called


def _make_registry_with_key(key: str = "test-key", runner=None):
    if runner is None:
        runner = lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout=f"{key}\n", stderr="")
    return RemoteBackendRegistry(
        backends={
            "gpu": RemoteBackend(
                name="gpu",
                base_url="http://gpu.local:8080",
                keychain_service="apikey:GPU_API_KEY",
                timeout_models=2.0,
            )
        },
        model_prefix="ms/",
        secrets=KeychainSecretResolver(runner=runner, account="alice"),
    )


def test_v1_models_merges_remote_models_with_prefix_and_auth(monkeypatch):
    seen_auth = []

    def handler(request: httpx.Request):
        if request.url.host == "127.0.0.1" and request.url.path == "/v1/models":
            return httpx.Response(200, json={"object": "list", "data": [{"id": "ms/local-model", "object": "model"}]})
        if request.url.host == "localhost" and request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": []})
        if request.url.host == "gpu.local" and request.url.path == "/v1/models":
            seen_auth.append(request.headers.get("authorization"))
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": [
                        {"id": "qwen3-72b", "object": "model", "owned_by": "vllm"},
                        {"id": "org/coder-32b", "object": "model"},
                    ],
                },
            )
        return httpx.Response(404)

    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        harmony_proxy.httpx,
        "AsyncClient",
        lambda **kwargs: real_async_client(transport=httpx.MockTransport(handler)),
    )
    monkeypatch.setattr(
        "remote_backends.httpx.AsyncClient",
        lambda **kwargs: real_async_client(transport=httpx.MockTransport(handler)),
    )
    monkeypatch.setattr(harmony_proxy, "REMOTE_BACKENDS", _make_registry_with_key("gpu-secret"))

    resp = TestClient(harmony_proxy.app).get("/v1/models")
    assert resp.status_code == 200
    assert seen_auth == ["Bearer gpu-secret"]
    by_id = {m["id"]: m for m in resp.json()["data"]}
    assert "ms/local-model" in by_id
    assert "ms/gpu/qwen3-72b" in by_id
    assert "ms/gpu/org/coder-32b" in by_id
    assert by_id["ms/gpu/qwen3-72b"]["meta"]["model_serve"] == {
        "backend": "gpu",
        "remote_model": "qwen3-72b",
    }


def test_v1_models_survives_unreachable_remote_backend(monkeypatch):
    def handler(request: httpx.Request):
        if request.url.host == "127.0.0.1" and request.url.path == "/v1/models":
            return httpx.Response(200, json={"object": "list", "data": [{"id": "ms/local-model", "object": "model"}]})
        if request.url.host == "localhost" and request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": []})
        if request.url.host == "gpu.local":
            raise httpx.ConnectError("host unreachable")
        return httpx.Response(404)

    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        harmony_proxy.httpx,
        "AsyncClient",
        lambda **kwargs: real_async_client(transport=httpx.MockTransport(handler)),
    )
    monkeypatch.setattr(
        "remote_backends.httpx.AsyncClient",
        lambda **kwargs: real_async_client(transport=httpx.MockTransport(handler)),
    )
    monkeypatch.setattr(harmony_proxy, "REMOTE_BACKENDS", _make_registry_with_key("gpu-secret"))

    resp = TestClient(harmony_proxy.app).get("/v1/models")
    assert resp.status_code == 200
    assert [m["id"] for m in resp.json()["data"]] == ["ms/local-model"]


def test_chat_completions_routes_to_remote_with_stripped_model_and_retries_401(monkeypatch):
    seen_requests = []
    key_calls = 0

    def rotating_key(cmd, **kw):
        nonlocal key_calls
        key_calls += 1
        key = "stale-key" if key_calls == 1 else "fresh-key"
        return subprocess.CompletedProcess(cmd, 0, stdout=f"{key}\n", stderr="")

    def handler(request: httpx.Request):
        seen_requests.append((str(request.url), request.headers.get("authorization"), request.content.decode()))
        if request.headers.get("authorization") == "Bearer stale-key":
            return httpx.Response(401, json={"error": {"message": "invalid api key"}})
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "model": "qwen3-72b",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
            },
        )

    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        "remote_backends.httpx.AsyncClient",
        lambda **kwargs: real_async_client(transport=httpx.MockTransport(handler)),
    )
    monkeypatch.setattr(harmony_proxy, "REMOTE_BACKENDS", _make_registry_with_key(runner=rotating_key))

    resp = TestClient(harmony_proxy.app).post(
        "/v1/chat/completions",
        json={"model": "ms/gpu/qwen3-72b", "messages": [{"role": "user", "content": "hello"}], "stream": False},
    )
    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"] == "hi"
    assert len(seen_requests) == 2
    assert seen_requests[0][0] == "http://gpu.local:8080/v1/chat/completions"
    assert seen_requests[0][1] == "Bearer stale-key"
    assert seen_requests[1][1] == "Bearer fresh-key"
    assert json.loads(seen_requests[1][2])["model"] == "qwen3-72b"


def test_streaming_chat_completions_streams_sse_and_preserves_upstream_error_status(monkeypatch):
    def handler(request: httpx.Request):
        if b"fail-auth" in request.content:
            return httpx.Response(403, json={"error": {"message": "forbidden"}})
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n',
        )

    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        "remote_backends.httpx.AsyncClient",
        lambda **kwargs: real_async_client(transport=httpx.MockTransport(handler)),
    )
    monkeypatch.setattr(harmony_proxy, "REMOTE_BACKENDS", _make_registry_with_key("gpu-secret"))

    client = TestClient(harmony_proxy.app)
    ok_resp = client.post(
        "/v1/chat/completions",
        json={"model": "ms/gpu/qwen3-72b", "messages": [{"role": "user", "content": "hi"}], "stream": True},
    )
    assert ok_resp.status_code == 200
    assert 'data: {"choices":[{"delta":{"content":"ok"}}]}' in ok_resp.text
    assert "data: [DONE]" in ok_resp.text

    err_resp = client.post(
        "/v1/chat/completions",
        json={"model": "ms/gpu/qwen3-72b", "messages": [{"role": "user", "content": "fail-auth"}], "stream": True},
    )
    assert err_resp.status_code == 403
    assert err_resp.json()["error"]["message"] == "forbidden"


def test_embeddings_and_completions_and_messages_route_to_remote(monkeypatch):
    seen_paths = []

    def handler(request: httpx.Request):
        seen_paths.append((request.url.path, request.headers.get("authorization"), request.content.decode()))
        return httpx.Response(200, json={"ok": True, "path": request.url.path})

    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        "remote_backends.httpx.AsyncClient",
        lambda **kwargs: real_async_client(transport=httpx.MockTransport(handler)),
    )
    monkeypatch.setattr(harmony_proxy, "REMOTE_BACKENDS", _make_registry_with_key("gpu-secret"))

    client = TestClient(harmony_proxy.app)
    r1 = client.post("/v1/completions", json={"model": "ms/gpu/base-7b", "prompt": "hi"})
    r2 = client.post("/v1/embeddings", json={"model": "ms/gpu/embed-large", "input": "hi"})
    r3 = client.post("/v1/messages", json={"model": "ms/gpu/claude-compat", "messages": [{"role": "user", "content": "hi"}]})

    assert r1.status_code == 200 and r2.status_code == 200 and r3.status_code == 200
    assert [p[0] for p in seen_paths] == ["/v1/completions", "/v1/embeddings", "/v1/messages"]
    assert all(p[1] == "Bearer gpu-secret" for p in seen_paths)
    assert json.loads(seen_paths[1][2])["model"] == "embed-large"


def test_unreachable_remote_returns_502_without_leaking_key(monkeypatch):
    def handler(request: httpx.Request):
        raise httpx.ConnectError("connection refused")

    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        "remote_backends.httpx.AsyncClient",
        lambda **kwargs: real_async_client(transport=httpx.MockTransport(handler)),
    )
    monkeypatch.setattr(harmony_proxy, "REMOTE_BACKENDS", _make_registry_with_key("super-secret-token"))

    resp = TestClient(harmony_proxy.app, raise_server_exceptions=False).post(
        "/v1/chat/completions",
        json={"model": "ms/gpu/qwen3-72b", "messages": [{"role": "user", "content": "hi"}], "stream": True},
    )
    assert resp.status_code == 502
    assert "super-secret-token" not in resp.text
