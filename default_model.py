"""Proxy-level default model alias ({MODEL_PREFIX}default -> DEFAULT_MODEL).

Configured per-machine via DEFAULT_MODEL in .env (gitignored). Supports pointing
at any backend (llama-swap, Ollama, MLX, LM Studio, or remote backends) and
hot-reloads when .env changes on disk so switching defaults needs no restart.
"""
import logging
import os
import re
from pathlib import Path
from typing import Optional

logger = logging.getLogger("harmony_proxy.default_model")

DEFAULT_MODEL_ENV_KEY = "DEFAULT_MODEL"
_ASSIGN_RE = re.compile(r"^\s*(?:export\s+)?DEFAULT_MODEL\s*=(.*)$")


def normalize_target_model(raw: Optional[str], model_prefix: str = "ms/") -> Optional[str]:
    """Normalize DEFAULT_MODEL value with model_prefix and reject self-aliases."""
    if not raw:
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    normalized = (
        cleaned
        if not model_prefix or cleaned.startswith(model_prefix)
        else f"{model_prefix}{cleaned}"
    )
    if normalized == f"{model_prefix}default" or cleaned == "default":
        logger.warning(f"Ignoring self-referential DEFAULT_MODEL={raw!r}")
        return None
    return normalized


def read_env_default_model(env_file: Path) -> tuple[bool, Optional[str]]:
    """Read DEFAULT_MODEL from a .env file. Returns (found_key, value_or_none)."""
    if not env_file.exists():
        return False, None
    found = False
    value: Optional[str] = None
    try:
        lines = env_file.read_text().splitlines()
    except OSError:
        return False, None
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ASSIGN_RE.match(line)
        if not match:
            continue
        found = True
        raw_val = match.group(1).strip()
        if len(raw_val) >= 2 and raw_val[0] == raw_val[-1] and raw_val[0] in ("'", '"'):
            raw_val = raw_val[1:-1]
        value = raw_val.strip() or None
    return found, value


def update_env_default_model(env_file: Path, target: Optional[str]) -> None:
    """Set or clear DEFAULT_MODEL in a .env file while preserving other lines."""
    new_line = f"{DEFAULT_MODEL_ENV_KEY}={target or ''}"
    lines = env_file.read_text().splitlines() if env_file.exists() else []

    replaced = False
    out = []
    for line in lines:
        if not line.lstrip().startswith("#") and _ASSIGN_RE.match(line):
            if not replaced:
                out.append(new_line)
                replaced = True
            continue
        out.append(line)

    if not replaced:
        if out and out[-1].strip():
            out.append("")
        out.append("# Default model exposed as {MODEL_PREFIX}default (e.g. ms/default)")
        out.append(new_line)

    env_file.write_text("\n".join(out) + "\n")


class DefaultModelResolver:
    """Resolves {MODEL_PREFIX}default (and 'default') to the configured target model."""

    def __init__(self, model_prefix: str = "ms/", env_file: Optional[Path] = None):
        self.model_prefix = model_prefix
        self.env_file = env_file
        self._cached_mtime_ns: Optional[int] = None
        self._cached_env_entry: tuple[bool, Optional[str]] = (False, None)

    @property
    def alias_id(self) -> str:
        return f"{self.model_prefix}default"

    def is_alias(self, model: str) -> bool:
        return bool(model) and (model == self.alias_id or model == "default")

    def _raw_target(self) -> Optional[str]:
        if self.env_file is not None and self.env_file.exists():
            try:
                mtime_ns = self.env_file.stat().st_mtime_ns
            except OSError:
                mtime_ns = None
            if mtime_ns is not None and mtime_ns != self._cached_mtime_ns:
                self._cached_env_entry = read_env_default_model(self.env_file)
                self._cached_mtime_ns = mtime_ns
            found, value = self._cached_env_entry
            if found:
                return value
        return os.environ.get(DEFAULT_MODEL_ENV_KEY)

    @property
    def target(self) -> Optional[str]:
        return normalize_target_model(self._raw_target(), self.model_prefix)

    def resolve(self, model: str) -> tuple[str, Optional[str]]:
        """Resolve model if it is the default alias; returns (model, error_message)."""
        if not self.is_alias(model):
            return model, None
        target = self.target
        if not target:
            return model, (
                f"{self.alias_id} requested, but {DEFAULT_MODEL_ENV_KEY} is not configured. "
                "Set it with './model default <model-name>' or in .env."
            )
        return target, None

    def model_entry(self, created: int) -> Optional[dict]:
        """Return an OpenAI /v1/models entry for ms/default when configured."""
        target = self.target
        if not target:
            return None
        return {
            "id": self.alias_id,
            "object": "model",
            "created": created,
            "owned_by": "model_serve",
            "meta": {
                "model_serve": {
                    "type": "alias",
                    "alias_of": target,
                }
            },
        }
