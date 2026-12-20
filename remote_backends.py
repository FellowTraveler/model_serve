"""Generic OpenAI-compatible remote backend support with macOS Keychain auth.

Configured via a gitignored YAML file (REMOTE_BACKENDS_CONFIG, default
remote_backends.yaml) so private hostnames stay out of git and API keys stay in
macOS Keychain (service "apikey:<NAME>") rather than plaintext config files.
"""
import asyncio
import getpass
import logging
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import httpx
import yaml
from fastapi.responses import JSONResponse, StreamingResponse

logger = logging.getLogger("harmony_proxy.remote_backends")

SECURITY_BIN = "/usr/bin/security"
DEFAULT_MODELS_TIMEOUT = 3.0


def normalize_base_url(url: str) -> str:
    """Strip trailing slashes and optional trailing /v1 so /v1/... joins cleanly."""
    cleaned = url.strip().rstrip("/")
    if cleaned.endswith("/v1"):
        cleaned = cleaned[:-3].rstrip("/")
    return cleaned


@dataclass(frozen=True)
class RemoteBackend:
    """Configuration for one remote OpenAI-compatible inference server."""
    name: str
    base_url: str
    keychain_service: Optional[str] = None
    keychain_account: Optional[str] = None
    env_var: Optional[str] = None
    timeout_models: float = DEFAULT_MODELS_TIMEOUT


class KeychainSecretResolver:
    """Resolves backend API keys from an env override or macOS Keychain.

    Reads directly via /usr/bin/security so launchd services (which do not source
    interactive shell rc files) can fetch and refresh keys cleanly.
    """

    def __init__(
        self,
        runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
        account: Optional[str] = None,
    ):
        self._runner = runner
        self._account = account or os.environ.get("USER") or getpass.getuser()
        self._cache: dict[str, str] = {}

    def get_api_key(self, backend: RemoteBackend, force_refresh: bool = False) -> Optional[str]:
        """Return the API key for backend, or None if none is configured/found."""
        if backend.env_var:
            env_val = os.environ.get(backend.env_var, "").strip()
            if env_val:
                return env_val

        service = backend.keychain_service
        if not service:
            return None

        if not force_refresh and service in self._cache:
            return self._cache[service]

        account = backend.keychain_account or self._account
        try:
            proc = self._runner(
                [SECURITY_BIN, "find-generic-password", "-a", account, "-s", service, "-w"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as e:
            logger.warning(f"Keychain lookup failed for service {service}: {e}")
            return None

        key = (proc.stdout or "").strip() if proc.returncode == 0 else ""
        if not key:
            logger.warning(f"Keychain secret not found for service {service}")
            self._cache.pop(service, None)
            return None

        self._cache[service] = key
        return key

    def auth_headers(self, backend: RemoteBackend, force_refresh: bool = False) -> dict[str, str]:
        """Build Authorization header dict if a key is available."""
        key = self.get_api_key(backend, force_refresh=force_refresh)
        return {"Authorization": f"Bearer {key}"} if key else {}


class RemoteBackendRegistry:
    """Routes prefixed model IDs to remote backends and discovers their /v1/models."""

    def __init__(
        self,
        backends: dict[str, RemoteBackend],
        model_prefix: str = "ms/",
        secrets: Optional[KeychainSecretResolver] = None,
    ):
        self.backends = backends
        self.model_prefix = model_prefix
        self.secrets = secrets or KeychainSecretResolver()

    def resolve_model(self, model: str) -> Optional[tuple[RemoteBackend, str]]:
        """Match '{prefix}{name}/{upstream_id}' (or '{name}/{upstream_id}')."""
        if not model or not self.backends:
            return None
        base_name = model[len(self.model_prefix):] if model.startswith(self.model_prefix) else model
        if "/" not in base_name:
            return None
        backend_name, upstream_model = base_name.split("/", 1)
        if not upstream_model or backend_name not in self.backends:
            return None
        return self.backends[backend_name], upstream_model

    def format_model_entries(
        self, backend: RemoteBackend, payload: dict, created: int
    ) -> list[dict]:
        """Prefix upstream /v1/models entries with '{model_prefix}{backend.name}/'."""
        entries = []
        for item in payload.get("data", []) if isinstance(payload, dict) else []:
            if not isinstance(item, dict):
                continue
            upstream_id = item.get("id")
            if not upstream_id:
                continue
            existing_meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
            entries.append({
                **item,
                "id": f"{self.model_prefix}{backend.name}/{upstream_id}",
                "object": item.get("object", "model"),
                "created": item.get("created", created),
                "owned_by": item.get("owned_by", backend.name),
                "meta": {
                    **existing_meta,
                    "model_serve": {
                        "backend": backend.name,
                        "remote_model": upstream_id,
                    },
                },
            })
        return entries

    async def _discover_one(self, backend: RemoteBackend, created: int) -> list[dict]:
        url = f"{backend.base_url}/v1/models"
        headers = self.secrets.auth_headers(backend)
        try:
            async with httpx.AsyncClient(timeout=backend.timeout_models) as client:
                resp = await client.get(url, headers=headers)
                if resp.status_code == 401 and backend.keychain_service:
                    refreshed = self.secrets.auth_headers(backend, force_refresh=True)
                    if refreshed and refreshed != headers:
                        resp = await client.get(url, headers=refreshed)
                if resp.status_code != 200:
                    logger.warning(f"Remote backend '{backend.name}' /v1/models returned HTTP {resp.status_code}")
                    return []
                return self.format_model_entries(backend, resp.json(), created)
        except (httpx.HTTPError, ValueError) as e:
            logger.warning(f"Remote backend '{backend.name}' unavailable for /v1/models: {e}")
            return []

    async def discover_models(self, created: int) -> list[dict]:
        """Concurrently fetch /v1/models from all configured remote backends."""
        if not self.backends:
            return []
        batches = await asyncio.gather(
            *(self._discover_one(b, created) for b in self.backends.values())
        )
        return [entry for batch in batches for entry in batch]

    async def proxy_request(
        self,
        backend: RemoteBackend,
        upstream_model: str,
        path: str,
        body: dict,
        stream: bool,
        to_response: Callable[[httpx.Response], JSONResponse],
        response_log_path: Optional[Path] = None,
    ):
        """Forward a request to a remote backend, retrying once on 401 after Keychain refresh."""
        url = f"{backend.base_url}{path}"
        forwarded = {**body, "model": upstream_model}
        headers = self.secrets.auth_headers(backend)

        if not stream:
            return await self._proxy_non_streaming(backend, url, forwarded, headers, to_response)
        return await self._proxy_streaming(backend, url, forwarded, headers, to_response, response_log_path)

    async def _proxy_non_streaming(self, backend, url, forwarded, headers, to_response):
        try:
            async with httpx.AsyncClient(timeout=None) as client:
                resp = await client.post(url, json=forwarded, headers=headers)
                if resp.status_code == 401 and backend.keychain_service:
                    refreshed = self.secrets.auth_headers(backend, force_refresh=True)
                    if refreshed and refreshed != headers:
                        resp = await client.post(url, json=forwarded, headers=refreshed)
                return to_response(resp)
        except httpx.HTTPError as e:
            logger.error(f"Remote backend '{backend.name}' request failed: {e}")
            return _remote_unavailable_response(backend.name)

    async def _proxy_streaming(self, backend, url, forwarded, headers, to_response, response_log_path):
        client = httpx.AsyncClient(timeout=None)
        try:
            resp = await client.send(
                client.build_request("POST", url, json=forwarded, headers=headers),
                stream=True,
            )
            if resp.status_code == 401 and backend.keychain_service:
                refreshed = self.secrets.auth_headers(backend, force_refresh=True)
                if refreshed and refreshed != headers:
                    await resp.aclose()
                    resp = await client.send(
                        client.build_request("POST", url, json=forwarded, headers=refreshed),
                        stream=True,
                    )
        except httpx.HTTPError as e:
            await client.aclose()
            logger.error(f"Remote backend '{backend.name}' stream request failed: {e}")
            return _remote_unavailable_response(backend.name)

        if resp.status_code != 200:
            await resp.aread()
            await resp.aclose()
            await client.aclose()
            return to_response(resp)

        async def iter_stream():
            try:
                if response_log_path is None:
                    async for chunk in resp.aiter_bytes():
                        yield chunk
                else:
                    with open(response_log_path, "a") as f:
                        async for chunk in resp.aiter_bytes():
                            f.write(chunk.decode("utf-8", errors="replace"))
                            yield chunk
            finally:
                await resp.aclose()
                await client.aclose()

        return StreamingResponse(iter_stream(), media_type="text/event-stream")


def _remote_unavailable_response(backend_name: str) -> JSONResponse:
    return JSONResponse(
        content={
            "error": {
                "message": f"Remote backend '{backend_name}' is unavailable",
                "type": "server_error",
            }
        },
        status_code=502,
    )


def load_remote_backends(
    config_path: Path,
    model_prefix: str = "ms/",
    default_timeout_models: float = DEFAULT_MODELS_TIMEOUT,
) -> RemoteBackendRegistry:
    """Load remote backend definitions from YAML; returns empty registry if absent."""
    if not config_path.exists():
        return RemoteBackendRegistry({}, model_prefix=model_prefix)
    try:
        raw = yaml.safe_load(config_path.read_text()) or {}
    except (OSError, yaml.YAMLError) as e:
        logger.warning(f"Failed to load remote backends from {config_path}: {e}")
        return RemoteBackendRegistry({}, model_prefix=model_prefix)

    backends: dict[str, RemoteBackend] = {}
    for name, cfg in (raw.get("backends") or {}).items():
        if not name or "/" in str(name) or not isinstance(cfg, dict):
            continue
        base_url = cfg.get("base_url")
        if not base_url:
            continue
        backends[str(name)] = RemoteBackend(
            name=str(name),
            base_url=normalize_base_url(str(base_url)),
            keychain_service=cfg.get("keychain_service"),
            keychain_account=cfg.get("keychain_account"),
            env_var=cfg.get("env_var"),
            timeout_models=float(cfg.get("timeout_models", default_timeout_models)),
        )
    if backends:
        logger.info(f"Loaded {len(backends)} remote backend(s): {', '.join(sorted(backends))}")
    return RemoteBackendRegistry(backends, model_prefix=model_prefix)
