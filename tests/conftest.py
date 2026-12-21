"""Shared test setup: isolate request logs and remote backends from real local files.

Set before any test module imports harmony_proxy, which loads both at import time.
"""
import os
import tempfile

os.environ["REQUEST_LOG_DIR"] = tempfile.mkdtemp(prefix="model_serve_test_request_logs_")
os.environ["REMOTE_BACKENDS_CONFIG"] = os.path.join(
    tempfile.mkdtemp(prefix="model_serve_test_remote_"),
    "remote_backends.yaml",
)
os.environ.pop("PROXY_AUTH_KEYCHAIN_SERVICE", None)
os.environ.pop("PROXY_AUTH_ENV_VAR", None)
os.environ.pop("DEFAULT_MODEL", None)
os.environ["DEFAULT_MODEL_ENV_FILE"] = os.path.join(
    tempfile.mkdtemp(prefix="model_serve_test_default_"),
    ".env",
)
