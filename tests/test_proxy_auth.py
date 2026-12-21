"""Tests for optional Bearer / x-api-key authentication in harmony_proxy."""
import subprocess

import httpx
from fastapi.testclient import TestClient

import harmony_proxy
from proxy_auth import ProxyAuthConfig, ProxyAuthenticator, extract_api_key


def test_extract_api_key_supports_bearer_and_x_api_key():
    assert extract_api_key({"authorization": "Bearer sk-123"}) == "sk-123"
    assert extract_api_key({"authorization": "bearer   sk-456  "}) == "sk-456"
    assert extract_api_key({"x-api-key": "sk-anthro"}) == "sk-anthro"
    assert extract_api_key({"authorization": "Basic abc"}) is None
    assert extract_api_key({}) is None


def test_disabled_authenticator_allows_requests_without_key():
    auth = ProxyAuthenticator(ProxyAuthConfig())
    assert not auth.enabled
    assert auth.verify({}) == (True, None)


def test_enabled_authenticator_validates_env_key_and_rejects_bad_keys(monkeypatch):
    monkeypatch.setenv("TEST_PROXY_TOKEN", "secret-token-xyz")
    auth = ProxyAuthenticator(ProxyAuthConfig(env_var="TEST_PROXY_TOKEN"))
    assert auth.enabled

    assert auth.verify({"authorization": "Bearer secret-token-xyz"}) == (True, None)
    assert auth.verify({"x-api-key": "secret-token-xyz"}) == (True, None)

    ok, status = auth.verify({})
    assert not ok and status == 401

    ok, status = auth.verify({"authorization": "Bearer wrong-token"})
    assert not ok and status == 401


def test_enabled_authenticator_fails_closed_when_secret_missing():
    def missing_runner(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 44, stdout="", stderr="not found")

    auth = ProxyAuthenticator(
        ProxyAuthConfig(keychain_service="apikey:MISSING_KEY"),
        runner=missing_runner,
        account="alice",
    )
    assert auth.enabled
    ok, status = auth.verify({"authorization": "Bearer anything"})
    assert not ok and status == 503


def test_keychain_refresh_on_mismatch_is_rate_limited():
    calls = []
    clock = [100.0]

    def fake_run(cmd, **kw):
        calls.append(cmd)
        token = "token-v1" if len(calls) == 1 else "token-v2"
        return subprocess.CompletedProcess(cmd, 0, stdout=f"{token}\n", stderr="")

    auth = ProxyAuthenticator(
        ProxyAuthConfig(keychain_service="apikey:MODEL_SERVE_API_KEY", refresh_cooldown_seconds=10.0),
        runner=fake_run,
        account="alice",
        clock=lambda: clock[0],
    )

    # Initial load gets token-v1
    assert auth.verify({"authorization": "Bearer token-v1"}) == (True, None)
    assert len(calls) == 1

    # Immediate bad token does NOT hammer /usr/bin/security within cooldown
    clock[0] = 102.0
    assert auth.verify({"authorization": "Bearer token-v2"}) == (False, 401)
    assert len(calls) == 1

    # After cooldown expires, mismatch refreshes Keychain once and accepts rotated token-v2
    clock[0] = 115.0
    assert auth.verify({"authorization": "Bearer token-v2"}) == (True, None)
    assert len(calls) == 2


def _mock_models_backend(monkeypatch):
    def handler(request: httpx.Request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"object": "list", "data": [{"id": "ms/demo", "object": "model"}]})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": []})
        return httpx.Response(404)

    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        harmony_proxy.httpx,
        "AsyncClient",
        lambda **kwargs: real_async_client(transport=httpx.MockTransport(handler)),
    )


def test_middleware_disabled_by_default_allows_v1_models(monkeypatch):
    _mock_models_backend(monkeypatch)
    assert not harmony_proxy.PROXY_AUTH.enabled
    resp = TestClient(harmony_proxy.app).get("/v1/models")
    assert resp.status_code == 200


def test_middleware_enforces_bearer_on_v1_but_exempts_health(monkeypatch):
    _mock_models_backend(monkeypatch)
    monkeypatch.setenv("TEST_MS_AUTH_KEY", "top-secret-key")
    monkeypatch.setattr(
        harmony_proxy,
        "PROXY_AUTH",
        ProxyAuthenticator(ProxyAuthConfig(env_var="TEST_MS_AUTH_KEY")),
    )

    client = TestClient(harmony_proxy.app)

    # /health stays accessible without auth
    assert client.get("/health").status_code == 200

    # /v1/models rejected without key or with wrong key
    unauth = client.get("/v1/models")
    assert unauth.status_code == 401
    assert unauth.headers.get("www-authenticate") == "Bearer"
    assert "top-secret-key" not in unauth.text

    wrong = client.get("/v1/models", headers={"Authorization": "Bearer nope"})
    assert wrong.status_code == 401

    # Accepted with valid Bearer token or x-api-key
    ok_bearer = client.get("/v1/models", headers={"Authorization": "Bearer top-secret-key"})
    assert ok_bearer.status_code == 200
    assert [m["id"] for m in ok_bearer.json()["data"]] == ["ms/demo"]

    ok_xkey = client.get("/v1/models", headers={"x-api-key": "top-secret-key"})
    assert ok_xkey.status_code == 200
