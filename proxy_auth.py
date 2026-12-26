"""Opt-in Bearer / x-api-key authentication for harmony_proxy.

Disabled by default (when neither PROXY_AUTH_KEYCHAIN_SERVICE nor PROXY_AUTH_ENV_VAR
is set). When enabled, fails closed if the configured secret cannot be loaded, checks
tokens in constant time, and supports rate-limited macOS Keychain refresh on mismatch
so rotated keys work under launchd without a restart.
"""
import getpass
import hmac
import logging
import os
import subprocess
import time
from dataclasses import dataclass
from typing import Callable, Mapping, Optional

from fastapi.responses import JSONResponse

logger = logging.getLogger("harmony_proxy.auth")

SECURITY_BIN = "/usr/bin/security"
DEFAULT_REFRESH_COOLDOWN_SECONDS = 10.0
EXEMPT_PATHS = frozenset({"/health"})


def extract_api_key(headers: Mapping[str, str]) -> Optional[str]:
    """Extract token from 'Authorization: Bearer <token>' or 'x-api-key: <token>'."""
    lowered = {k.lower(): v for k, v in headers.items()}
    auth = lowered.get("authorization", "").strip()
    if auth:
        parts = auth.split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
            return parts[1].strip()
    x_api_key = lowered.get("x-api-key", "").strip()
    return x_api_key or None


@dataclass(frozen=True)
class ProxyAuthConfig:
    """Configuration for opt-in proxy authentication."""
    keychain_service: Optional[str] = None
    keychain_account: Optional[str] = None
    env_var: Optional[str] = None
    refresh_cooldown_seconds: float = DEFAULT_REFRESH_COOLDOWN_SECONDS

    @property
    def enabled(self) -> bool:
        return bool(self.keychain_service or self.env_var)

    @classmethod
    def from_env(cls) -> "ProxyAuthConfig":
        service = os.environ.get("PROXY_AUTH_KEYCHAIN_SERVICE", "").strip() or None
        account = os.environ.get("PROXY_AUTH_KEYCHAIN_ACCOUNT", "").strip() or None
        env_var = os.environ.get("PROXY_AUTH_ENV_VAR", "").strip() or None
        cooldown = float(
            os.environ.get(
                "PROXY_AUTH_REFRESH_COOLDOWN_SECONDS",
                str(DEFAULT_REFRESH_COOLDOWN_SECONDS),
            )
        )
        return cls(
            keychain_service=service,
            keychain_account=account,
            env_var=env_var,
            refresh_cooldown_seconds=cooldown,
        )


class ProxyAuthenticator:
    """Verifies incoming client tokens against an env var or macOS Keychain secret."""

    def __init__(
        self,
        config: ProxyAuthConfig,
        runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
        account: Optional[str] = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.config = config
        self._runner = runner
        self._account = account or config.keychain_account or os.environ.get("USER") or getpass.getuser()
        self._clock = clock
        self._cached_key: Optional[str] = None
        self._last_lookup: Optional[float] = None

    @property
    def enabled(self) -> bool:
        return self.config.enabled

    def _lookup_keychain(self) -> Optional[str]:
        service = self.config.keychain_service
        if not service:
            return None
        self._last_lookup = self._clock()
        try:
            proc = self._runner(
                [SECURITY_BIN, "find-generic-password", "-a", self._account, "-s", service, "-w"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as e:
            logger.warning(f"Proxy auth Keychain lookup failed for {service}: {e}")
            self._cached_key = None
            return None

        key = (proc.stdout or "").strip() if proc.returncode == 0 else ""
        if not key:
            logger.warning(f"Proxy auth Keychain secret not found for {service}")
            self._cached_key = None
            return None

        self._cached_key = key
        return key

    def _expected_key(self, allow_refresh: bool = False) -> Optional[str]:
        if self.config.env_var:
            env_val = os.environ.get(self.config.env_var, "").strip()
            if env_val:
                return env_val
        if not self.config.keychain_service:
            return None
        if self._cached_key is not None and not allow_refresh:
            return self._cached_key
        if (
            allow_refresh
            and self._last_lookup is not None
            and (self._clock() - self._last_lookup) < self.config.refresh_cooldown_seconds
        ):
            return self._cached_key
        return self._lookup_keychain()

    def resolve_token(self) -> Optional[str]:
        """Return the configured secret token if auth is enabled, else None."""
        if not self.enabled:
            return None
        return self._expected_key(allow_refresh=False)

    def verify(self, headers: Mapping[str, str]) -> tuple[bool, Optional[int]]:
        """Return (True, None) if allowed, or (False, status_code) if rejected."""
        if not self.enabled:
            return True, None

        expected = self._expected_key(allow_refresh=False)
        if not expected:
            return False, 503

        provided = extract_api_key(headers)
        if not provided:
            return False, 401

        if hmac.compare_digest(provided, expected):
            return True, None

        refreshed = self._expected_key(allow_refresh=True)
        if refreshed and hmac.compare_digest(provided, refreshed):
            return True, None
        return False, 401


def auth_error_response(status_code: int) -> JSONResponse:
    """Build an OpenAI-compatible auth error response without leaking any secret."""
    if status_code == 503:
        return JSONResponse(
            content={
                "error": {
                    "message": "Proxy authentication is enabled but the API key could not be loaded",
                    "type": "server_error",
                }
            },
            status_code=503,
        )
    return JSONResponse(
        content={
            "error": {
                "message": "Invalid or missing API key",
                "type": "authentication_error",
            }
        },
        status_code=401,
        headers={"WWW-Authenticate": "Bearer"},
    )
