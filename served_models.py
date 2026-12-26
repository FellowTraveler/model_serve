"""Fetch, enrich, and format all models currently served by model_serve (/v1/models)."""

from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import re
import subprocess
from typing import Callable, Mapping, Optional
import urllib.error
import urllib.request

DEFAULT_PROXY_PORT = '5846'
DEFAULT_TIMEOUT_SECONDS = 5.0
SIZE_UNITS = {'B': 1, 'KB': 1_000, 'MB': 1_000_000, 'GB': 1_000_000_000, 'TB': 1_000_000_000_000}
FERMION_NEUTRINO2_FILES = ('neutrino-2-mac.weights', 'neutrino-2-draft-mac-v4.weights')
CTX_SHORTHAND = {'32k': 32768, '65k': 65536, '131k': 131072, '262k': 262144}
REPO_DIR = Path(__file__).resolve().parent


class ServedModelsError(RuntimeError):
    """Raised when the live model_serve proxy cannot be queried."""


@dataclass(frozen=True)
class ServedModelEntry:
    """Normalized view of one model returned by GET /v1/models."""

    model_id: str
    backend: str
    target: Optional[str] = None
    ctx_size: Optional[int] = None
    blob_path: Optional[str] = None
    size_bytes: Optional[int] = None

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


def _extract_blob_path(raw: dict) -> Optional[str]:
    """Extract local blob path from a llama-swap description field."""
    desc = str(raw.get('description') or '')
    match = re.search(r'blob:\s*(.+)$', desc)
    return match.group(1).strip() if match else None


def _parse_ctx_token(raw_value: str) -> Optional[int]:
    """Parse a context size token like '131072', '131k', or '64K'."""
    token = raw_value.strip().lower()
    if token in CTX_SHORTHAND:
        return CTX_SHORTHAND[token]
    if token.endswith('k') and token[:-1].isdigit():
        return int(token[:-1]) * 1024
    return int(token) if token.isdigit() else None


def _extract_ctx_from_cmd(cmd: str) -> Optional[int]:
    """Extract --ctx-size N or --ctx N/131k from a model command line."""
    match = re.search(r'--ctx(?:-size)?\s+(\S+)', cmd)
    return _parse_ctx_token(match.group(1)) if match else None


def _load_yaml_models(path: Path) -> dict:
    """Load the `models:` mapping from a YAML file (best effort)."""
    if not path.is_file():
        return {}
    try:
        import yaml

        with open(path) as f:
            data = yaml.safe_load(f) or {}
        models = data.get('models')
        return models if isinstance(models, dict) else {}
    except Exception:
        return {}


def parse_served_model(raw: dict) -> ServedModelEntry:
    """Parse one OpenAI /v1/models entry into a ServedModelEntry."""
    model_id = str(raw.get('id', ''))
    meta = raw.get('meta') if isinstance(raw.get('meta'), dict) else {}
    ms_meta = meta.get('model_serve') if isinstance(meta.get('model_serve'), dict) else {}
    ls_meta = meta.get('llamaswap') if isinstance(meta.get('llamaswap'), dict) else {}
    ctx_size = _extract_ctx_size(raw)
    blob_path = _extract_blob_path(raw)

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
        return ServedModelEntry(model_id, backend, str(target) if target else None, ctx_size, blob_path)

    backend = str(raw.get('owned_by') or 'llama-swap')
    return ServedModelEntry(model_id, backend, None, ctx_size, blob_path)


def _load_ollama_sizes() -> dict[str, int]:
    """Read Ollama model disk sizes via `ollama list` (best effort)."""
    try:
        proc = subprocess.run(['ollama', 'list'], capture_output=True, text=True, timeout=5, check=False)
    except (OSError, subprocess.SubprocessError):
        return {}
    if proc.returncode != 0:
        return {}
    sizes: dict[str, int] = {}
    for line in proc.stdout.splitlines()[1:]:
        parts = line.split()
        if not parts:
            continue
        match = re.search(r'\s(\d+(?:\.\d+)?)\s(B|KB|MB|GB|TB)\s', f' {line} ')
        if match:
            sizes[parts[0]] = int(float(match.group(1)) * SIZE_UNITS[match.group(2)])
    return sizes


def _dir_size_bytes(directory: Path) -> Optional[int]:
    """Sum regular file sizes under a directory (ignoring missing paths)."""
    if not directory.is_dir():
        return None
    total = 0
    for path in directory.rglob('*'):
        if path.is_file():
            try:
                total += path.stat().st_size
            except OSError:
                pass
    return total if total > 0 else None


class ServedModelSizeResolver:
    """Resolve on-disk sizes and configured ctx fallback for local served models."""

    def __init__(
        self,
        ollama_sizes: Optional[Mapping[str, int]] = None,
        fermion_models_dir: Optional[Path] = None,
        hf_hub_dir: Optional[Path] = None,
        config_path: Optional[Path] = None,
        custom_models_path: Optional[Path] = None,
        model_prefix: Optional[str] = None,
    ):
        self._ollama_sizes = dict(ollama_sizes) if ollama_sizes is not None else None
        default_fermion = Path(os.path.expanduser(os.environ.get('FERMION_MODEL_DIR', '~/.fermion/models')))
        self._fermion_dir = fermion_models_dir if fermion_models_dir is not None else default_fermion
        default_hf = Path(os.path.expanduser(os.environ.get('HF_HOME', '~/.cache/huggingface'))) / 'hub'
        self._hf_hub_dir = hf_hub_dir if hf_hub_dir is not None else default_hf
        self._config_path = config_path if config_path is not None else REPO_DIR / 'config.yaml'
        self._custom_path = custom_models_path if custom_models_path is not None else REPO_DIR / 'custom_models.yaml'
        self._prefix = model_prefix if model_prefix is not None else os.environ.get('MODEL_PREFIX', 'ms/')
        self._ctx_map: Optional[dict[str, int]] = None

    def _get_ollama_sizes(self) -> dict[str, int]:
        if self._ollama_sizes is None:
            self._ollama_sizes = _load_ollama_sizes()
        return self._ollama_sizes

    def _get_ctx_map(self) -> dict[str, int]:
        if self._ctx_map is not None:
            return self._ctx_map
        ctx_map: dict[str, int] = {}
        for model_id, cfg in _load_yaml_models(self._config_path).items():
            if not isinstance(cfg, dict):
                continue
            ctx = _extract_ctx_from_cmd(str(cfg.get('cmd') or ''))
            if ctx:
                ctx_map[model_id] = ctx
                for alias in cfg.get('aliases') or []:
                    ctx_map[str(alias)] = ctx
        for bare_id, cfg in _load_yaml_models(self._custom_path).items():
            if isinstance(cfg, dict) and isinstance(cfg.get('ctx_size'), int):
                full_id = f"{self._prefix}{bare_id}" if self._prefix else bare_id
                ctx_map.setdefault(full_id, cfg['ctx_size'])
        self._ctx_map = ctx_map
        return ctx_map

    def _fermion_neutrino2_size(self) -> Optional[int]:
        total = 0
        for filename in FERMION_NEUTRINO2_FILES:
            candidate = self._fermion_dir / filename
            if candidate.is_file():
                try:
                    total += candidate.stat().st_size
                except OSError:
                    pass
        return total if total > 0 else None

    def _mlx_size(self, repo_id: str) -> Optional[int]:
        cache_dir = self._hf_hub_dir / f"models--{repo_id.replace('/', '--')}" / 'blobs'
        return _dir_size_bytes(cache_dir)

    def resolve(self, entry: ServedModelEntry) -> Optional[int]:
        if entry.is_alias:
            return None
        if entry.blob_path:
            try:
                return os.path.getsize(entry.blob_path)
            except OSError:
                return None
        if entry.backend == 'ollama' and entry.target:
            return self._get_ollama_sizes().get(entry.target)
        if entry.backend == 'mlx' and entry.target:
            return self._mlx_size(entry.target)
        if entry.backend == 'llama-swap' and 'neutrino-2' in entry.model_id.lower():
            return self._fermion_neutrino2_size()
        return None

    def resolve_ctx(self, entry: ServedModelEntry) -> Optional[int]:
        if entry.ctx_size is not None:
            return entry.ctx_size
        ctx_map = self._get_ctx_map()
        if entry.model_id in ctx_map:
            return ctx_map[entry.model_id]
        if entry.is_alias and entry.target and entry.target.startswith('alias of '):
            target_id = entry.target[len('alias of '):]
            return ctx_map.get(target_id)
        return None

    def attach(self, entry: ServedModelEntry) -> ServedModelEntry:
        size_bytes = entry.size_bytes if entry.size_bytes is not None else self.resolve(entry)
        ctx_size = self.resolve_ctx(entry)
        return replace(entry, size_bytes=size_bytes, ctx_size=ctx_size)


def format_size_bytes(size_bytes: Optional[int]) -> str:
    """Format a byte count using decimal SI units matching `ollama list`."""
    if size_bytes is None or size_bytes < 0:
        return '-'
    if size_bytes >= 1_000_000_000_000:
        return f"{size_bytes / 1_000_000_000_000:.1f} TB"
    if size_bytes >= 1_000_000_000:
        return f"{size_bytes / 1_000_000_000:.1f} GB"
    if size_bytes >= 1_000_000:
        return f"{size_bytes / 1_000_000:.0f} MB"
    if size_bytes >= 1_000:
        return f"{size_bytes / 1_000:.0f} KB"
    return f"{size_bytes} B"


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
        size_resolver: Optional[ServedModelSizeResolver] = None,
    ):
        port = os.environ.get('HARMONY_PROXY_PORT', DEFAULT_PROXY_PORT)
        self.base_url = (base_url or f"http://127.0.0.1:{port}").rstrip('/')
        self.timeout = timeout
        self._fetcher = fetcher
        self._size_resolver = size_resolver or ServedModelSizeResolver()

    def _auth_headers(self) -> dict[str, str]:
        from proxy_auth import ProxyAuthConfig, ProxyAuthenticator

        token = ProxyAuthenticator(ProxyAuthConfig.from_env()).resolve_token()
        return {'Authorization': f'Bearer {token}'} if token else {}

    def list_models(self) -> list[ServedModelEntry]:
        payload = self._fetcher(f"{self.base_url}/v1/models", self._auth_headers(), self.timeout)
        items = payload.get('data') if isinstance(payload, dict) else None
        if not isinstance(items, list):
            raise ServedModelsError(f"Unexpected /v1/models payload from {self.base_url}")
        entries = [parse_served_model(item) for item in items if isinstance(item, dict) and item.get('id')]
        return [self._size_resolver.attach(entry) for entry in entries]


def format_served_models(
    entries: list[ServedModelEntry],
    filter_term: Optional[str] = None,
    sort_by_size: bool = False,
) -> str:
    """Format served models into a dynamically aligned table."""
    matched = [e for e in entries if not filter_term or e.matches(filter_term)]
    if sort_by_size:
        matched.sort(key=lambda e: (e.size_bytes is None, -(e.size_bytes or 0), e.model_id))
    else:
        matched.sort(key=lambda e: e.model_id)

    rows = [
        (e.model_id, e.backend, format_size_bytes(e.size_bytes), f"{e.ctx_size:,}" if e.ctx_size else '-', e.target or '')
        for e in matched
    ]
    show_target = any(row[4] for row in rows)
    name_w = max(len('MODEL NAME'), *(len(r[0]) for r in rows)) if rows else len('MODEL NAME')
    backend_w = max(len('BACKEND'), *(len(r[1]) for r in rows)) if rows else len('BACKEND')
    size_w = max(len('SIZE'), *(len(r[2]) for r in rows)) if rows else len('SIZE')
    ctx_w = max(len('CTX'), *(len(r[3]) for r in rows)) if rows else len('CTX')

    header = f"{'MODEL NAME':<{name_w}}  {'BACKEND':<{backend_w}}  {'SIZE':>{size_w}}  {'CTX':>{ctx_w}}"
    if show_target:
        header = f"{header}  TARGET"
    lines = [header, '=' * len(header)]

    model_count = sum(1 for e in matched if not e.is_alias)
    alias_count = len(matched) - model_count
    for name, backend, size_str, ctx_str, target in rows:
        line = f"{name:<{name_w}}  {backend:<{backend_w}}  {size_str:>{size_w}}  {ctx_str:>{ctx_w}}"
        if target:
            line = f"{line}  {target}"
        lines.append(line)

    parts = [f"{model_count} model{'s' if model_count != 1 else ''}"]
    if alias_count:
        parts.append(f"{alias_count} alias{'es' if alias_count != 1 else ''}")
    filter_note = f" matching '{filter_term}'" if filter_term else ''
    lines.append(f"\n({', '.join(parts)}{filter_note})")
    return '\n'.join(lines)
