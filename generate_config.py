#!/usr/bin/env python3
"""
Generate llama-swap config.yaml from available GGUF models.

Scans the LM Studio models directory (which contains Ollama symlinks)
and generates a config with all available models.

Custom sampler settings can be defined in custom_models.yaml which
will be merged in (overriding the auto-generated defaults).
"""

import os
import re
import yaml
from pathlib import Path


def get_config():
    """Load configuration from environment or defaults."""
    models_dir = os.environ.get('MODELS_DIR', '~/.cache/lm-studio/models')
    return {
        'models_dir': os.path.expanduser(models_dir),
        'llama_swap_port': os.environ.get('LLAMA_SWAP_PORT', '5847'),
        'bind_host': os.environ.get('BIND_HOST', '127.0.0.1'),  # Interface llama-swap listens on
        'capture_buffer_mb': int(os.environ.get('LLAMA_SWAP_CAPTURE_BUFFER_MB', '0')),  # 0 = no captures
        'model_ttl': int(os.environ.get('MODEL_TTL', '1800')),
        'default_ctx_size': int(os.environ.get('DEFAULT_CTX_SIZE', '8192')),
        'default_parallel': int(os.environ.get('DEFAULT_PARALLEL', '1')),  # Slots per model
        'model_prefix': os.environ.get('MODEL_PREFIX', 'ms/'),  # Prefix to distinguish from Ollama
    }


def find_gguf_files(models_dir: str) -> list[tuple[str, str, str]]:
    """
    Find all GGUF files in the models directory.
    Returns list of (model_name, symlink_path, resolved_path) tuples.
    """
    models = []
    models_path = Path(models_dir)

    # Focus on ollama directory which has the symlinked models
    ollama_dir = models_path / 'ollama'

    if ollama_dir.exists():
        for model_dir in sorted(ollama_dir.iterdir()):
            if not model_dir.is_dir():
                continue

            for gguf_file in sorted(model_dir.glob('*.gguf')):
                # Create clean model name
                model_id = create_model_name(model_dir.name, gguf_file.stem)
                # Store symlink path (for cmd) and resolved path (for comment)
                symlink_path = str(gguf_file.absolute())
                resolved_path = str(gguf_file.resolve())
                models.append((model_id, symlink_path, resolved_path))

    # Also scan other directories (non-ollama) for any GGUF files
    for publisher_dir in sorted(models_path.iterdir()):
        if not publisher_dir.is_dir():
            continue
        if publisher_dir.name == 'ollama':
            continue  # Already handled

        for model_dir in publisher_dir.iterdir():
            if not model_dir.is_dir():
                continue

            for gguf_file in model_dir.glob('*.gguf'):
                # Use publisher/model format
                model_id = f"{publisher_dir.name}/{model_dir.name}"
                model_id = sanitize_model_id(model_id)

                # Avoid duplicates
                if not any(m[0] == model_id for m in models):
                    symlink_path = str(gguf_file.absolute())
                    resolved_path = str(gguf_file.resolve())
                    models.append((model_id, symlink_path, resolved_path))

    return models


def create_model_name(dir_name: str, file_stem: str) -> str:
    """
    Create a clean model name from directory and file.
    Matches Ollama-style naming: model:variant
    """
    dir_lower = dir_name.lower()
    stem_lower = file_stem.lower()

    # If the file stem starts with the dir name, extract the variant
    # e.g., "gemma3/gemma3-12.2B-Q8_0" -> "gemma3-12.2b-q8_0"
    # Note: Using dash instead of colon for compatibility with HTTP clients
    if stem_lower.startswith(dir_lower):
        variant = stem_lower[len(dir_lower):].lstrip('-_')
        if variant:
            return sanitize_model_id(f"{dir_lower}-{variant}")
        return sanitize_model_id(dir_lower)

    # Otherwise use dir-file format
    return sanitize_model_id(f"{dir_lower}-{stem_lower}")


def sanitize_model_id(name: str) -> str:
    """
    Convert a model name to a valid ID for llama-swap.
    Uses only alphanumeric, hyphens, dots, and underscores for HTTP compatibility.
    """
    model_id = name.lower()

    # Replace invalid chars with hyphens (no colons - causes issues with HTTP clients)
    model_id = re.sub(r'[^a-z0-9\-_.]', '-', model_id)

    # Collapse multiple hyphens
    model_id = re.sub(r'-+', '-', model_id)

    # Remove leading/trailing hyphens
    model_id = model_id.strip('-')

    return model_id


def estimate_ctx_size(model_path: str, default: int = 8192) -> int:
    """
    Estimate appropriate context size based on model size.
    Larger models may need smaller context to fit in memory.
    """
    try:
        size_gb = os.path.getsize(model_path) / (1024 ** 3)
    except:
        return default

    if size_gb > 50:
        return 2048
    elif size_gb > 30:
        return 4096
    else:
        return default


def load_custom_models(script_dir: Path) -> dict:
    """
    Load custom model settings from custom_models.yaml.
    Returns a dict of model_id -> settings to merge/override.
    """
    custom_file = script_dir / 'custom_models.yaml'

    if not custom_file.exists():
        return {}

    try:
        with open(custom_file) as f:
            data = yaml.safe_load(f) or {}
        return data.get('models') or {}
    except Exception as e:
        print(f"Warning: Failed to load custom_models.yaml: {e}")
        return {}


def resolve_repo_path(raw_path: str, script_dir: Path | None = None) -> str:
    """Resolve a relative repo path without dereferencing symlinks."""
    expanded = os.path.expanduser(str(raw_path))
    if os.path.isabs(expanded):
        return expanded
    base_dir = script_dir if script_dir is not None else Path(__file__).parent
    return os.path.abspath(os.path.join(str(base_dir), expanded))


def resolve_server_bin(custom: dict | None, script_dir: Path | None = None) -> str:
    """Resolve optional per-model llama-server binary (relative paths resolve to script_dir)."""
    if not custom or not custom.get('server_bin'):
        return 'llama-server'
    server_bin = str(custom['server_bin'])
    if os.path.isabs(server_bin) or '/' not in server_bin:
        return server_bin
    base_dir = script_dir if script_dir is not None else Path(__file__).parent
    return str((base_dir / server_bin).resolve())


def generate_config(models: list[tuple[str, str, str]], config: dict, custom_models: dict) -> dict:
    """Generate llama-swap configuration dictionary."""

    llama_swap_config = {
        'listen': f"{config['bind_host']}:{config['llama_swap_port']}",
        'captureBuffer': config['capture_buffer_mb'],
        'includeAliasesInList': True,
        'models': {}
    }

    prefix = config.get('model_prefix', '')
    parallel = config['default_parallel']

    # Build lookup of model paths for base_model references
    model_paths = {model_id: (symlink_path, resolved_path) for model_id, symlink_path, resolved_path in models}

    # Process auto-discovered models
    for model_id, symlink_path, resolved_path in models:
        # Check for custom ctx_size first, otherwise estimate
        custom = custom_models.get(model_id)
        if custom and 'ctx_size' in custom:
            ctx_size = custom['ctx_size']
        else:
            ctx_size = estimate_ctx_size(symlink_path, config['default_ctx_size'])

        # Add prefix to distinguish from Ollama models
        prefixed_id = f"{prefix}{model_id}" if prefix else model_id

        # Default command (uses symlink path so it auto-updates when Ollama updates model)
        # --parallel: Number of slots (1 = single-user, saves memory)
        # --metrics: Enables /metrics endpoint for monitoring
        server_bin = resolve_server_bin(custom)
        cmd = f"{server_bin} --host 127.0.0.1 --port ${{PORT}} --model {symlink_path} --ctx-size {ctx_size} --parallel {parallel} --metrics"

        # Description shows actual blob path for debugging
        model_config = {
            'cmd': cmd,
            'proxy': "http://127.0.0.1:${PORT}",
            'ttl': config['model_ttl'],
            'description': f"blob: {resolved_path}",
        }

        # Check for custom overrides (use original model_id for lookup)
        if model_id in custom_models:
            custom = custom_models[model_id]

            # Skip if entry has no value (just model name with nothing after)
            if custom is None:
                pass
            # Skip llama-swap entry for models routed to another backend
            elif custom.get('backend') in ('ollama', 'lm_studio', 'mlx'):
                model_paths[model_id] = (symlink_path, resolved_path)
                continue
            else:
                # Handle jinja flag (server flag, not sampler)
                # llama-server defaults to --jinja enabled, so we need --no-jinja to disable
                if 'jinja' in custom:
                    if custom['jinja']:
                        cmd = f"{cmd} --jinja"
                    else:
                        cmd = f"{cmd} --no-jinja"

                # Allow custom sampler args to be appended
                if 'sampler_args' in custom:
                    model_config['cmd'] = f"{cmd} {custom['sampler_args']}"
                else:
                    model_config['cmd'] = cmd

                # Allow custom chat template (for models that need relaxed role alternation)
                if 'chat_template_file' in custom:
                    model_config['cmd'] = f"{model_config['cmd']} --chat-template-file {custom['chat_template_file']}"

                # Allow multimodal projector (enables vision for models with a separate mmproj GGUF)
                if 'mmproj' in custom:
                    mmproj_path = resolve_repo_path(custom['mmproj'])
                    model_config['cmd'] = f"{model_config['cmd']} --mmproj {mmproj_path}"

                # Allow chat template kwargs (for thinking model control)
                if 'chat_template_kwargs' in custom:
                    model_config['cmd'] = f"{model_config['cmd']} --chat-template-kwargs '{custom['chat_template_kwargs']}'"

                # Allow full cmd override
                if 'cmd' in custom:
                    model_config['cmd'] = custom['cmd'].replace('${MODEL_PATH}', symlink_path)

                # Allow other overrides (ttl, etc)
                for key in ['ttl', 'proxy']:
                    if key in custom:
                        model_config[key] = custom[key]

                # Other names for this model, served by the same llama-server process
                # (unlike base_model, which starts a second process with its own settings)
                if 'aliases' in custom:
                    model_config['aliases'] = [f"{prefix}{alias}" if prefix else alias for alias in custom['aliases']]

        llama_swap_config['models'][prefixed_id] = model_config

    # Process custom-only models (not auto-discovered)
    for model_id, custom in custom_models.items():
        if custom is None:
            continue

        prefixed_id = f"{prefix}{model_id}" if prefix else model_id

        # Skip if already added (was auto-discovered)
        if prefixed_id in llama_swap_config['models']:
            continue

        # Handle base_model aliases (same model file, different settings)
        if 'base_model' in custom:
            base_model = custom['base_model']
            if base_model not in model_paths:
                print(f"Warning: base_model '{base_model}' not found for alias '{model_id}'")
                continue

            symlink_path, resolved_path = model_paths[base_model]
            ctx_size = custom.get('ctx_size', estimate_ctx_size(symlink_path, config['default_ctx_size']))

            server_bin = resolve_server_bin(custom)
            cmd = f"{server_bin} --host 127.0.0.1 --port ${{PORT}} --model {symlink_path} --ctx-size {ctx_size} --parallel {parallel} --metrics"

            # Handle jinja flag (server flag, not sampler)
            # llama-server defaults to --jinja enabled, so we need --no-jinja to disable
            if 'jinja' in custom:
                if custom['jinja']:
                    cmd = f"{cmd} --jinja"
                else:
                    cmd = f"{cmd} --no-jinja"

            if 'sampler_args' in custom:
                cmd = f"{cmd} {custom['sampler_args']}"

            # Allow custom chat template (for models that need relaxed role alternation)
            if 'chat_template_file' in custom:
                cmd = f"{cmd} --chat-template-file {custom['chat_template_file']}"

            # Allow multimodal projector (enables vision for models with a separate mmproj GGUF)
            if 'mmproj' in custom:
                mmproj_path = resolve_repo_path(custom['mmproj'])
                cmd = f"{cmd} --mmproj {mmproj_path}"

            # Allow chat template kwargs (for thinking model control)
            if 'chat_template_kwargs' in custom:
                cmd = f"{cmd} --chat-template-kwargs '{custom['chat_template_kwargs']}'"

            llama_swap_config['models'][prefixed_id] = {
                'cmd': cmd,
                'proxy': custom.get('proxy', "http://127.0.0.1:${PORT}"),
                'ttl': custom.get('ttl', config['model_ttl']),
                'description': f"alias of {base_model} | blob: {resolved_path}",
            }

        # Handle full cmd override (completely custom entry)
        elif 'cmd' in custom:
            script_dir = str(Path(__file__).parent.resolve())
            entry = {
                'cmd': custom['cmd'].replace('${SCRIPT_DIR}', script_dir),
                'proxy': custom.get('proxy', "http://127.0.0.1:${PORT}"),
                'ttl': custom.get('ttl', config['model_ttl']),
            }
            if 'aliases' in custom:
                entry['aliases'] = [f"{prefix}{alias}" if prefix else alias for alias in custom['aliases']]
            llama_swap_config['models'][prefixed_id] = entry

    return llama_swap_config


def main():
    config = get_config()
    script_dir = Path(__file__).parent

    print(f"Scanning models in: {config['models_dir']}")

    models = find_gguf_files(config['models_dir'])
    print(f"Found {len(models)} models")

    custom_models = load_custom_models(script_dir)
    if custom_models:
        print(f"Loaded {len(custom_models)} custom model settings")

    if not models and not custom_models:
        print("No models found!")
        return

    llama_swap_config = generate_config(models, config, custom_models)

    # Write config
    output_path = script_dir / 'config.yaml'

    with open(output_path, 'w') as f:
        f.write("# Auto-generated llama-swap configuration\n")
        f.write("# Regenerate with: ./generate_config.py\n")
        f.write("# Custom settings go in: custom_models.yaml\n")
        f.write(f"# Models: {len(llama_swap_config['models'])}\n\n")
        yaml.dump(llama_swap_config, f, default_flow_style=False, sort_keys=False)

    print(f"Wrote config to: {output_path}")
    print(f"Total models: {len(llama_swap_config['models'])}")

    # Show sample models
    print("\nSample models:")
    for model_id, symlink_path, resolved_path in models[:15]:
        custom_marker = " [custom]" if model_id in custom_models else ""
        print(f"  {model_id}{custom_marker}")
    if len(models) > 15:
        print(f"  ... and {len(models) - 15} more")


if __name__ == '__main__':
    main()
