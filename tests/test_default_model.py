"""Tests for proxy-level ms/default alias (DEFAULT_MODEL)."""
import json
import os
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

import harmony_proxy
from default_model import DefaultModelResolver, update_env_default_model
from remote_backends import KeychainSecretResolver, RemoteBackend, RemoteBackendRegistry


def test_resolver_unset_returns_no_entry_and_errors_on_resolve():
    resolver = DefaultModelResolver(model_prefix="ms/", env_file=None)
    assert resolver.target is None
    assert resolver.model_entry(123) is None
    assert resolver.is_alias("ms/default")
    assert resolver.is_alias("default")
    assert not resolver.is_alias("ms/other")

    resolved, err = resolver.resolve("ms/default")
    assert err is not None
    assert "DEFAULT_MODEL" in err

    # Non-default models pass through untouched
    assert resolver.resolve("ms/gemma4-26b-a4b-it-q4_k_m") == ("ms/gemma4-26b-a4b-it-q4_k_m", None)


def test_resolver_normalizes_prefix_and_rejects_self_alias(monkeypatch):
    monkeypatch.setenv("DEFAULT_MODEL", "gemma4-26b-a4b-it-q4_k_m")
    resolver = DefaultModelResolver(model_prefix="ms/", env_file=None)
    assert resolver.target == "ms/gemma4-26b-a4b-it-q4_k_m"
    assert resolver.resolve("ms/default") == ("ms/gemma4-26b-a4b-it-q4_k_m", None)
    assert resolver.resolve("default") == ("ms/gemma4-26b-a4b-it-q4_k_m", None)

    entry = resolver.model_entry(999)
    assert entry["id"] == "ms/default"
    assert entry["meta"]["model_serve"] == {
        "type": "alias",
        "alias_of": "ms/gemma4-26b-a4b-it-q4_k_m",
    }

    # Self-reference guard
    monkeypatch.setenv("DEFAULT_MODEL", "ms/default")
    assert resolver.target is None


def test_resolver_live_reloads_from_env_file_without_restart(tmp_path: Path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("MODEL_PREFIX=ms/\nDEFAULT_MODEL=ms/model-a\n")
    monkeypatch.setenv("DEFAULT_MODEL", "ms/stale-from-startup")

    resolver = DefaultModelResolver(model_prefix="ms/", env_file=env_file)
    assert resolver.target == "ms/model-a"

    # Update .env (bump mtime to guarantee stat change even on coarse clocks)
    update_env_default_model(env_file, "ms/model-b")
    st = env_file.stat()
    os.utime(env_file, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    assert resolver.target == "ms/model-b"

    # Clearing sets DEFAULT_MODEL= empty, overriding stale startup env var
    update_env_default_model(env_file, None)
    st = env_file.stat()
    os.utime(env_file, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000))
    assert resolver.target is None


def test_v1_models_lists_ms_default_when_configured(monkeypatch):
    def handler(request: httpx.Request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"object": "list", "data": [{"id": "ms/gemma", "object": "model"}]})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": []})
        return httpx.Response(404)

    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        harmony_proxy.httpx,
        "AsyncClient",
        lambda **kwargs: real_async_client(transport=httpx.MockTransport(handler)),
    )
    monkeypatch.setenv("DEFAULT_MODEL", "ms/gemma")
    monkeypatch.setattr(harmony_proxy, "DEFAULT_MODEL", DefaultModelResolver(model_prefix="ms/", env_file=None))

    resp = TestClient(harmony_proxy.app).get("/v1/models")
    assert resp.status_code == 200
    by_id = {m["id"]: m for m in resp.json()["data"]}
    assert "ms/default" in by_id
    assert by_id["ms/default"]["meta"]["model_serve"] == {
        "type": "alias",
        "alias_of": "ms/gemma",
    }


def test_chat_completions_resolves_ms_default_to_llama_swap_and_remote(monkeypatch):
    seen = []

    def handler(request: httpx.Request):
        req_model = json.loads(request.content.decode())["model"]
        seen.append((str(request.url), req_model))
        return httpx.Response(
            200,
            json={
                "id": "c1",
                "object": "chat.completion",
                "model": req_model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            },
        )

    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: real_async_client(transport=httpx.MockTransport(handler)),
    )
    monkeypatch.setattr(
        harmony_proxy,
        "REMOTE_BACKENDS",
        RemoteBackendRegistry(
            backends={"gpu": RemoteBackend(name="gpu", base_url="http://gpu.local:8080")},
            model_prefix="ms/",
            secrets=KeychainSecretResolver(account="alice"),
        ),
    )

    client = TestClient(harmony_proxy.app)

    # 1. Point ms/default at a llama-swap model
    monkeypatch.setenv("DEFAULT_MODEL", "ms/gemma4-26b-a4b-it-q4_k_m")
    monkeypatch.setattr(harmony_proxy, "DEFAULT_MODEL", DefaultModelResolver(model_prefix="ms/", env_file=None))
    r1 = client.post(
        "/v1/chat/completions",
        json={"model": "ms/default", "messages": [{"role": "user", "content": "hi"}], "stream": False},
    )
    assert r1.status_code == 200
    assert seen[-1] == ("http://127.0.0.1:5847/v1/chat/completions", "ms/gemma4-26b-a4b-it-q4_k_m")

    # 2. Point ms/default at a remote backend model
    monkeypatch.setenv("DEFAULT_MODEL", "ms/gpu/qwen4-35b-a3b")
    r2 = client.post(
        "/v1/chat/completions",
        json={"model": "ms/default", "messages": [{"role": "user", "content": "hi"}], "stream": False},
    )
    assert r2.status_code == 200
    assert seen[-1] == ("http://gpu.local:8080/v1/chat/completions", "qwen4-35b-a3b")

    # 3. Unset DEFAULT_MODEL returns clean 400 error
    monkeypatch.delenv("DEFAULT_MODEL", raising=False)
    r3 = client.post(
        "/v1/chat/completions",
        json={"model": "ms/default", "messages": [{"role": "user", "content": "hi"}], "stream": False},
    )
    assert r3.status_code == 400
    assert "DEFAULT_MODEL" in r3.json()["error"]["message"]
