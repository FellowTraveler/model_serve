"""Tests for served_models.py and `./model list --served` / `--all`."""

import importlib.machinery
import importlib.util
from pathlib import Path
from unittest.mock import patch

import pytest

MODEL_SCRIPT = Path(__file__).resolve().parent.parent / 'model'


def load_model_cli():
    loader = importlib.machinery.SourceFileLoader('model_cli_served', str(MODEL_SCRIPT))
    spec = importlib.util.spec_from_loader('model_cli_served', loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


SAMPLE_MODELS_PAYLOAD = [
    {
        'id': 'ms/default',
        'owned_by': 'model_serve',
        'meta': {'model_serve': {'type': 'alias', 'alias_of': 'ms/gemma4-26b-a4b-it-q4_k_m'}},
    },
    {
        'id': 'ms/gemma4-26b-a4b-it-q4_k_m',
        'owned_by': 'llama-swap',
        'context_length': 131072,
        'meta': {'llamaswap': {'type': 'alias', 'modelID': 'ms/hf.co-google-gemma-4-26b'}},
    },
    {
        'id': 'ms/neutrino-2',
        'owned_by': 'llama-swap',
        'meta': {'llamaswap': {'type': 'model', 'aliases': ['ms/neutrino2']}},
    },
    {
        'id': 'ms/medgemma2-26b',
        'owned_by': 'ollama',
        'meta': {'model_serve': {'backend': 'ollama', 'ollama_model': 'medgemma2:26b'}},
    },
    {
        'id': 'ms/qwen3.8-27b-mlx-8bit',
        'owned_by': 'mlx',
        'meta': {'model_serve': {'backend': 'mlx', 'mlx_model': 'mlx-community/Qwen3.8-27B-8bit'}},
    },
    {
        'id': 'ms/remote-a/deepseek-v4-flash',
        'owned_by': 'llamacpp',
        'context_length': 1048576,
        'meta': {'model_serve': {'backend': 'remote-a', 'remote_model': 'deepseek-v4-flash'}},
    },
]


class TestServedModelParsingAndFormatting:
    def test_parses_all_backend_and_alias_types(self):
        from served_models import parse_served_model

        parsed = {m['id']: parse_served_model(m) for m in SAMPLE_MODELS_PAYLOAD}

        assert parsed['ms/default'].backend == 'alias'
        assert parsed['ms/default'].target == 'alias of ms/gemma4-26b-a4b-it-q4_k_m'

        assert parsed['ms/gemma4-26b-a4b-it-q4_k_m'].backend == 'alias'
        assert parsed['ms/gemma4-26b-a4b-it-q4_k_m'].target == 'alias of ms/hf.co-google-gemma-4-26b'
        assert parsed['ms/gemma4-26b-a4b-it-q4_k_m'].ctx_size == 131072

        assert parsed['ms/neutrino-2'].backend == 'llama-swap'
        assert parsed['ms/neutrino-2'].target is None

        assert parsed['ms/medgemma2-26b'].backend == 'ollama'
        assert parsed['ms/medgemma2-26b'].target == 'medgemma2:26b'

        assert parsed['ms/qwen3.8-27b-mlx-8bit'].backend == 'mlx'
        assert parsed['ms/qwen3.8-27b-mlx-8bit'].target == 'mlx-community/Qwen3.8-27B-8bit'

        assert parsed['ms/remote-a/deepseek-v4-flash'].backend == 'remote-a'
        assert parsed['ms/remote-a/deepseek-v4-flash'].target == 'deepseek-v4-flash'
        assert parsed['ms/remote-a/deepseek-v4-flash'].ctx_size == 1048576

    def test_format_includes_header_backends_targets_and_counts(self):
        from served_models import format_served_models, parse_served_model

        entries = [parse_served_model(m) for m in SAMPLE_MODELS_PAYLOAD]
        out = format_served_models(entries)

        assert 'MODEL NAME' in out and 'BACKEND' in out
        assert 'ms/neutrino-2' in out
        assert 'ms/remote-a/deepseek-v4-flash' in out
        assert '-> medgemma2:26b' in out
        assert '-> alias of ms/gemma4-26b-a4b-it-q4_k_m' in out
        assert '(4 models, 2 aliases)' in out

    def test_filter_matches_model_id_backend_or_target(self):
        from served_models import format_served_models, parse_served_model

        entries = [parse_served_model(m) for m in SAMPLE_MODELS_PAYLOAD]

        by_backend = format_served_models(entries, filter_term='remote-a')
        assert 'ms/remote-a/deepseek-v4-flash' in by_backend
        assert 'ms/neutrino-2' not in by_backend
        assert "(1 model matching 'remote-a')" in by_backend

        by_target = format_served_models(entries, filter_term='Qwen3.8-27B-8bit')
        assert 'ms/qwen3.8-27b-mlx-8bit' in by_target
        assert 'ms/neutrino-2' not in by_target


class TestServedModelsClient:
    def test_sends_bearer_token_when_proxy_auth_enabled(self, monkeypatch):
        from served_models import ServedModelsClient

        monkeypatch.setenv('PROXY_AUTH_ENV_VAR', 'TEST_SERVED_TOKEN')
        monkeypatch.setenv('TEST_SERVED_TOKEN', 'secret-token-123')
        captured_headers = {}

        def fake_fetch(url, headers, timeout):
            captured_headers.update(headers)
            return {'object': 'list', 'data': SAMPLE_MODELS_PAYLOAD}

        client = ServedModelsClient(base_url='http://127.0.0.1:5846', fetcher=fake_fetch)
        entries = client.list_models()
        assert len(entries) == len(SAMPLE_MODELS_PAYLOAD)
        assert captured_headers.get('Authorization') == 'Bearer secret-token-123'


class TestCliListServed:
    def test_cli_list_served_and_all_flags(self, capsys):
        from served_models import parse_served_model

        model_cli = load_model_cli()
        entries = [parse_served_model(m) for m in SAMPLE_MODELS_PAYLOAD]

        with patch.object(model_cli.ServedModelsClient, 'list_models', return_value=entries):
            model_cli.cmd_list(['--served', 'neutrino'])
        out = capsys.readouterr().out
        assert 'ms/neutrino-2' in out
        assert 'ms/medgemma2-26b' not in out

        with patch.object(model_cli.ServedModelsClient, 'list_models', return_value=entries):
            model_cli.cmd_list(['remote-a', '--all'])
        out2 = capsys.readouterr().out
        assert 'ms/remote-a/deepseek-v4-flash' in out2
        assert 'ms/neutrino-2' not in out2

    def test_model_cli_runs_without_fastapi_before_reexec(self):
        import subprocess
        import sys

        result = subprocess.run(
            [sys.executable, '-S', '-c', 'import sys; sys.path.insert(0, "."); import served_models'],
            cwd=str(MODEL_SCRIPT.parent),
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
