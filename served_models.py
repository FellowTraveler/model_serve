"""Fetch and format all models currently served by model_serve (/v1/models)."""

from dataclasses import dataclass
import json
import os
from typing import Callable, Optional
import urllib.error
import urllib.request

DEFAULT_PROXY_PORT = '5846'
DEFAULT_TIMEOUT_SECONDS = 5.0


class ServedModelsError(RuntimeError):
    """Raised when the live model_serve proxy cannot be queried."""


@dataclass(frozen=True)
class ServedModelEntry:
    """Normalized view of one model returned by GET /v1/models."""

    model_id: str
    backend: str
    target: Optional[str] = None
    ctx_size: Optional[int] = None

    @property
    def is_alias(self) -> bool:
        return self.backend == 'alias'

    def matches(self, filter_term: str) -> bool:
        needle = filter_term.lower()
        haystack = f"{self.model_id} {self.backend} {self.target or ''}".lower()
        return needle in haystack


def _extract_ctx_size(raw: dict) -> Optional[int]:
    """Read context length from top-level fields or meta.n_ctx if numeric."""
    meta = raw.get('meta') if isinstance(raw.get('meta'), dict) else {}
    for candidate in (raw.get('context_length'), raw.get('context_window'), meta.get('n_ctx')):
        if isinstance(candidate, int) and candidate > 0:
            return candidate
    return None


def parse_served_model(raw: dict) -> ServedModelEntry:
    """Parse one OpenAI /v1/models entry into a ServedModelEntry."""
    model_id = str(raw.get('id', ''))
    meta = raw.get('meta') if isinstance(raw.get('meta'), dict) else {}
    ms_meta = meta.get('model_serve') if isinstance(meta.get('model_serve'), dict) else {}
    ls_meta = meta.get('llamaswap') if isinstance(meta.get('llamaswap'), dict) else {}
    ctx_size = _extract_ctx_size(raw)

    if ms_meta.get('type') == 'alias' and ms_meta.get('alias_of'):
        return ServedModelEntry(model_id, 'alias', f"alias of {ms_meta['alias_of']}", ctx_size)
    if ls_meta.get('type') == 'alias' and ls_meta.get('modelID'):
        return ServedModelEntry(model_id, 'alias', f"alias of {ls_meta['modelID']}", ctx_size)

    if ms_meta.get('backend'):
        backend = str(ms_meta['backend'])
        target = (
            ms_meta.get('remote_model')
            or ms_meta.get('ollama_model')
            or ms_meta.get('mlx_model')
        )
        return ServedModelEntry(model_id, backend, str(target) if target else None, ctx_size)

    backend = str(raw.get('owned_by') or 'llama-swap')
    return ServedModelEntry(model_id, backend, None, ctx_size)


def _default_fetch_json(url: str, headers: dict[str, str], timeout: float) -> dict:
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode('utf-8'))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise ServedModelsError(f"Could not query {url}: {exc}") from exc


class ServedModelsClient:
    """HTTP client for querying GET /v1/models on the local harmony_proxy."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        fetcher: Callable[[str, dict[str, str], float], dict] = _default_fetch_json,
    ):
        port = os.environ.get('HARMONY_PROXY_PORT', DEFAULT_PROXY_PORT)
        self.base_url = (base_url or f"http://127.0.0.1:{port}").rstrip('/')
        self.timeout = timeout
        self._fetcher = fetcher

    def _auth_headers(self) -> dict[str, str]:
        from proxy_auth import ProxyAuthConfig, ProxyAuthenticator

        token = ProxyAuthenticator(ProxyAuthConfig.from_env()).resolve_token()
        return {'Authorization': f'Bearer {token}'} if token else {}

    def list_models(self) -> list[ServedModelEntry]:
        payload = self._fetcher(f"{self.base_url}/v1/models", self._auth_headers(), self.timeout)
        items = payload.get('data') if isinstance(payload, dict) else None
        if not isinstance(items, list):
            raise ServedModelsError(f"Unexpected /v1/models payload from {self.base_url}")
        return [parse_served_model(item) for item in items if isinstance(item, dict) and item.get('id')]


def format_served_models(entries: list[ServedModelEntry], filter_term: Optional[str] = None) -> str:
    """Format served models into a readable table with backend and alias/target info."""
    matched = [e for e in entries if not filter_term or e.matches(filter_term)]
    matched.sort(key=lambda e: e.model_id)

    lines = [f"{'MODEL NAME':<56} {'BACKEND':<11} {'CTX':>9}", '=' * 80]
    model_count = 0
    alias_count = 0
    for entry in matched:
        ctx_str = f"{entry.ctx_size:,}" if entry.ctx_size else '-'
        suffix = f"  -> {entry.target}" if entry.target else ''
        lines.append(f"{entry.model_id:<56} {entry.backend:<11} {ctx_str:>9}{suffix}")
        if entry.is_alias:
            alias_count += 1
        else:
            model_count += 1

    parts = [f"{model_count} model{'s' if model_count != 1 else ''}"]
    if alias_count:
        parts.append(f"{alias_count} alias{'es' if alias_count != 1 else ''}")
    filter_note = f" matching '{filter_term}'" if filter_term else ''
    lines.append(f"\n({', '.join(parts)}{filter_note})")
    return '\n'.join(lines)
