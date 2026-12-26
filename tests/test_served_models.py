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

        assert 'MODEL NAME' in out and 'BACKEND' in out and 'TARGET' in out
        assert 'ms/neutrino-2' in out
        assert 'ms/remote-a/deepseek-v4-flash' in out
        assert 'medgemma2:26b' in out
        assert 'alias of ms/gemma4-26b-a4b-it-q4_k_m' in out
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


class TestServedModelSize:
    def test_resolves_blob_ollama_and_fermion_sizes(self, tmp_path):
        from served_models import ServedModelSizeResolver, parse_served_model

        blob = tmp_path / 'model.gguf'
        blob.write_bytes(b'x' * 5000)
        fermion_dir = tmp_path / 'fermion'
        fermion_dir.mkdir()
        (fermion_dir / 'neutrino-2-mac.weights').write_bytes(b'y' * 4000)
        (fermion_dir / 'neutrino-2-draft-mac-v4.weights').write_bytes(b'z' * 1000)

        raw = [
            {'id': 'ms/gguf-model', 'owned_by': 'llama-swap', 'description': f'blob: {blob}'},
            {
                'id': 'ms/ollama-model',
                'owned_by': 'ollama',
                'meta': {'model_serve': {'backend': 'ollama', 'ollama_model': 'medgemma2:26b'}},
            },
            {'id': 'ms/neutrino-2', 'owned_by': 'llama-swap', 'meta': {'llamaswap': {'type': 'model'}}},
            {
                'id': 'ms/default',
                'owned_by': 'model_serve',
                'meta': {'model_serve': {'type': 'alias', 'alias_of': 'ms/gguf-model'}},
            },
            {
                'id': 'ms/remote-a/big',
                'owned_by': 'llamacpp',
                'meta': {'model_serve': {'backend': 'remote-a', 'remote_model': 'big'}},
            },
        ]
        resolver = ServedModelSizeResolver(
            ollama_sizes={'medgemma2:26b': 18_000_000_000},
            fermion_models_dir=fermion_dir,
        )
        entries = [resolver.attach(parse_served_model(item)) for item in raw]
        by_id = {e.model_id: e for e in entries}

        assert by_id['ms/gguf-model'].size_bytes == 5000
        assert by_id['ms/ollama-model'].size_bytes == 18_000_000_000
        assert by_id['ms/neutrino-2'].size_bytes == 5000
        assert by_id['ms/default'].size_bytes is None
        assert by_id['ms/remote-a/big'].size_bytes is None

    def test_sort_by_size_orders_largest_first_and_unsized_last(self):
        from served_models import ServedModelEntry, format_served_models

        entries = [
            ServedModelEntry('ms/small', 'llama-swap', size_bytes=2_000_000_000),
            ServedModelEntry('ms/default', 'alias', target='alias of ms/large'),
            ServedModelEntry('ms/large', 'ollama', target='m:large', size_bytes=35_000_000_000),
            ServedModelEntry('ms/remote-a/x', 'remote-a', target='x'),
            ServedModelEntry('ms/medium', 'llama-swap', size_bytes=8_240_000_000),
        ]
        out = format_served_models(entries, sort_by_size=True)
        rows = [line.split()[0] for line in out.splitlines()[2:] if line and not line.startswith('(')]
        assert rows == ['ms/large', 'ms/medium', 'ms/small', 'ms/default', 'ms/remote-a/x']
        assert '35.0 GB' in out
        assert '8.2 GB' in out

    def test_cli_list_served_with_size_flag_in_any_order(self, capsys):
        from served_models import ServedModelEntry

        model_cli = load_model_cli()
        entries = [
            ServedModelEntry('ms/a-small', 'llama-swap', size_bytes=1_000_000_000),
            ServedModelEntry('ms/b-big', 'ollama', target='b:big', size_bytes=20_000_000_000),
        ]
        with patch.object(model_cli.ServedModelsClient, 'list_models', return_value=entries):
            model_cli.cmd_list(['--served', '--size'])
        lines = capsys.readouterr().out.splitlines()
        rows = [line.split()[0] for line in lines[2:] if line and not line.startswith('(')]
        assert rows == ['ms/b-big', 'ms/a-small']

        with patch.object(model_cli.ServedModelsClient, 'list_models', return_value=entries):
            model_cli.cmd_list(['--size', '--served', 'small'])
        out = capsys.readouterr().out
        assert 'ms/a-small' in out
        assert 'ms/b-big' not in out


class TestServedTableAlignmentAndCtxFallback:
    def test_columns_align_with_long_model_names_and_target_header(self):
        from served_models import ServedModelEntry, format_served_models

        long_name = 'ms/hf.co-mradermacher-glm-4.7-flash-derestricted-gguf-29.9b-q8_0'
        entries = [
            ServedModelEntry(long_name, 'llama-swap', size_bytes=31_800_000_000, ctx_size=65536),
            ServedModelEntry('ms/medgemma2-26b', 'ollama', target='medgemma2:26b', size_bytes=18_000_000_000, ctx_size=131072),
        ]
        lines = format_served_models(entries, sort_by_size=True).splitlines()
        header = lines[0]
        row1, row2 = lines[2], lines[3]

        assert 'TARGET' in header
        backend_col = header.index('BACKEND')
        target_col = header.index('TARGET')
        assert row1[backend_col:].startswith('llama-swap')
        assert row2[backend_col:].startswith('ollama')
        assert row2[target_col:].startswith('medgemma2:26b')

    def test_ctx_size_falls_back_to_config_and_custom_models(self, tmp_path):
        from served_models import ServedModelSizeResolver, parse_served_model

        config_yaml = tmp_path / 'config.yaml'
        config_yaml.write_text(
            "models:\n"
            "  ms/neutrino-2:\n"
            "    cmd: /bin/fermion serve neutrino-2 --ctx 131k\n"
            "  ms/dory2-k4:\n"
            "    cmd: /bin/llama-server-dory --ctx-size 131072\n"
        )
        custom_yaml = tmp_path / 'custom_models.yaml'
        custom_yaml.write_text(
            "models:\n"
            "  medgemma2-26b:\n"
            "    backend: ollama\n"
            "    ollama_model: medgemma2:26b\n"
            "    ctx_size: 131072\n"
        )
        resolver = ServedModelSizeResolver(
            ollama_sizes={},
            config_path=config_yaml,
            custom_models_path=custom_yaml,
        )
        e_n2 = resolver.attach(parse_served_model({'id': 'ms/neutrino-2', 'owned_by': 'llama-swap'}))
        e_dory = resolver.attach(parse_served_model({'id': 'ms/dory2-k4', 'owned_by': 'llama-swap'}))
        e_med = resolver.attach(parse_served_model({
            'id': 'ms/medgemma2-26b',
            'owned_by': 'ollama',
            'meta': {'model_serve': {'backend': 'ollama', 'ollama_model': 'medgemma2:26b'}},
        }))
        assert e_n2.ctx_size == 131072
        assert e_dory.ctx_size == 131072
        assert e_med.ctx_size == 131072
