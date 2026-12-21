"""
Harmony Proxy - OpenAI/Anthropic compatible proxy with Harmony support for GPT-OSS models.

This proxy sits in front of llama-swap and:
- Applies Harmony encoding/decoding for GPT-OSS models
- Passes through all other models unchanged
- Supports both OpenAI and Anthropic APIs
"""

import os
import json
import uuid
import logging
import yaml
import httpx
import asyncio
from datetime import datetime
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse

from decision_route import create_decision_router
from default_model import DefaultModelResolver
from proxy_auth import EXEMPT_PATHS, ProxyAuthConfig, ProxyAuthenticator, auth_error_response
from request_log import RequestLogger
from ollama_routed_models import installed_ollama_models, merge_model_lists, ollama_routed_model_entries
from remote_backends import DEFAULT_MODELS_TIMEOUT, load_remote_backends

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("harmony_proxy")

from openai_harmony import (
    load_harmony_encoding,
    HarmonyEncodingName,
    Conversation,
    Message,
    Author,
    Role,
    TextContent,
    SystemContent,
    DeveloperContent,
    ToolDescription,
    ToolNamespaceConfig,
    StreamableParser,
)

# Configuration
# Construct LLAMA_SWAP_BASE from port, consistent with .env
LLAMA_SWAP_PORT = os.environ.get("LLAMA_SWAP_PORT", "5847")
LLAMA_SWAP_BASE = os.environ.get("LLAMA_SWAP_BASE", f"http://127.0.0.1:{LLAMA_SWAP_PORT}")

# Ollama backend for MXFP4 models (llama.cpp doesn't support MXFP4)
OLLAMA_BASE = os.environ.get("OLLAMA_BASE", "http://localhost:11434")
# Seconds an Ollama-routed model stays loaded after a request; the same TTL
# llama-swap models get (Ollama's own default is 5 minutes).
OLLAMA_KEEP_ALIVE_SECONDS = int(os.environ.get("MODEL_TTL", "1800"))

# LM Studio backend for models with backend: lm_studio
LM_STUDIO_BASE = os.environ.get("LM_STUDIO_BASE", "http://127.0.0.1:1234")

# MLX backend (mlx_lm.server) for models with backend: mlx
MLX_BASE = os.environ.get("MLX_BASE", "http://127.0.0.1:5848")

# Model name prefix (ms/ = model_serve)
MODEL_PREFIX = os.environ.get("MODEL_PREFIX", "ms/")


async def check_lm_studio_available() -> bool:
    """
    Check if LM Studio server is running and accessible.

    Returns True if LM Studio is available, False otherwise.

    Note: LM Studio headless mode has issues with auto-loading models.
    Users should run the LM Studio GUI and enable the local server manually.
    """
    try:
        async with httpx.AsyncClient(timeout=2) as client:
            resp = await client.get(f"{LM_STUDIO_BASE}/v1/models")
            return resp.status_code == 200
    except Exception:
        return False


async def check_mlx_available() -> bool:
    """
    Check if the MLX server (mlx_lm.server) is running and accessible.

    Returns True if the MLX server is available, False otherwise.
    """
    try:
        async with httpx.AsyncClient(timeout=2) as client:
            resp = await client.get(f"{MLX_BASE}/v1/models")
            return resp.status_code == 200
    except Exception:
        return False


def is_mxfp4_model(model: str) -> bool:
    """Check if model requires MXFP4 quantization (route to Ollama)."""
    return "mxfp4" in model.lower()


def is_embedding_model(model: str) -> bool:
    """Check if model is an embedding model (route to Ollama)."""
    return "embed" in model.lower()


# Harmony special token patterns - content containing these should not be streamed as raw
HARMONY_TOKEN_PATTERNS = ("<|channel|>", "<|message|>", "<|constrain|>", "<|call|>", "<|end|>", "<|start|>")


def contains_harmony_tokens(content: str) -> bool:
    """Check if content contains raw Harmony token patterns that should not be streamed."""
    return any(pattern in content for pattern in HARMONY_TOKEN_PATTERNS)


def sanitize_function_name(fn_name: str) -> str:
    """
    Remove any Harmony token patterns from function names.

    GPT-OSS models sometimes output malformed Harmony where token patterns
    leak into the recipient field, resulting in function names like:
    "developer__shell<|channel|>commentary" instead of "developer__shell"
    """
    if not fn_name:
        return fn_name

    # Find the first occurrence of any Harmony token pattern and truncate there
    for pattern in HARMONY_TOKEN_PATTERNS:
        idx = fn_name.find(pattern)
        if idx != -1:
            fn_name = fn_name[:idx]

    return fn_name.strip()


def sanitize_tool_arguments(args: str) -> str:
    """
    Clean tool call arguments to handle GPT-OSS hallucination behavior.

    GPT-OSS models sometimes hallucinate entire tool call/response sequences
    in a single arguments field, producing concatenated JSON like:
    {"command":"ls"}{"stdout":"file1\\nfile2"}{"command":"cat file1"}...

    This function extracts only the first valid JSON object.
    """
    if not args or not args.strip():
        return args

    args = args.strip()

    # Quick check: if it starts with { and is valid JSON as-is, return it
    if args.startswith('{'):
        try:
            json.loads(args)
            return args  # Valid JSON, return as-is
        except json.JSONDecodeError:
            pass

    # Try to extract just the first JSON object
    if args.startswith('{'):
        depth = 0
        in_string = False
        escape = False
        end_pos = 0

        for i, c in enumerate(args):
            if escape:
                escape = False
                continue
            if c == '\\' and in_string:
                escape = True
                continue
            if c == '"' and not escape:
                in_string = not in_string
                continue
            if in_string:
                continue
            if c == '{':
                depth += 1
            elif c == '}':
                depth -= 1
                if depth == 0:
                    end_pos = i + 1
                    break

        if end_pos > 0:
            first_obj = args[:end_pos]
            try:
                json.loads(first_obj)
                # Check if there was more content after (hallucinated responses)
                remaining = args[end_pos:].strip()
                if remaining:
                    logger.warning(f"Truncated hallucinated tool response: {len(remaining)} chars after first JSON object")
                return first_obj
            except json.JSONDecodeError:
                pass

    # Couldn't extract valid JSON, return original (will likely fail downstream)
    logger.warning(f"Could not sanitize tool arguments: {args[:100]}...")
    return args

# Load Harmony models list from config
# Model names must match llama-swap config.yaml exactly
def load_harmony_models():
    default_config = os.path.join(os.path.dirname(__file__), "harmony_models.yaml")
    config_path = os.environ.get("HARMONY_MODELS_CONFIG", default_config)
    try:
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        models = set(cfg.get("harmony_models", []))
        logger.info(f"Loaded {len(models)} Harmony models from config")
        return models
    except FileNotFoundError:
        logger.warning(f"{config_path} not found, no models will use Harmony")
        return set()
    except yaml.YAMLError as e:
        logger.warning(f"Invalid YAML in {config_path}: {e}")
        return set()


def load_custom_models():
    """Load custom model settings including Ollama name mappings."""
    config_path = os.path.join(os.path.dirname(__file__), "custom_models.yaml")
    try:
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        models = cfg.get("models", {})
        logger.info(f"Loaded {len(models)} custom model configs")
        return models
    except FileNotFoundError:
        logger.warning(f"{config_path} not found")
        return {}
    except yaml.YAMLError as e:
        logger.warning(f"Invalid YAML in {config_path}: {e}")
        return {}


HARMONY_MODELS = load_harmony_models()
CUSTOM_MODELS = load_custom_models()

REMOTE_BACKENDS_CONFIG = Path(
    os.environ.get(
        "REMOTE_BACKENDS_CONFIG",
        os.path.join(os.path.dirname(__file__), "remote_backends.yaml"),
    )
)
REMOTE_MODELS_TIMEOUT_SECONDS = float(
    os.environ.get("REMOTE_MODELS_TIMEOUT_SECONDS", str(DEFAULT_MODELS_TIMEOUT))
)
REMOTE_BACKENDS = load_remote_backends(
    REMOTE_BACKENDS_CONFIG,
    model_prefix=MODEL_PREFIX,
    default_timeout_models=REMOTE_MODELS_TIMEOUT_SECONDS,
)

DEFAULT_MODEL_ENV_FILE = Path(
    os.environ.get("DEFAULT_MODEL_ENV_FILE", os.path.join(os.path.dirname(__file__), ".env"))
)
DEFAULT_MODEL = DefaultModelResolver(
    model_prefix=MODEL_PREFIX,
    env_file=DEFAULT_MODEL_ENV_FILE,
)


def resolve_default_model_body(body: dict) -> tuple[dict, Optional[JSONResponse]]:
    """Resolve ms/default (or 'default') to DEFAULT_MODEL before backend routing."""
    model = body.get("model", "")
    resolved, err = DEFAULT_MODEL.resolve(model)
    if err is not None:
        return body, JSONResponse(
            content={"error": {"message": err, "type": "invalid_request_error"}},
            status_code=400,
        )
    if resolved != model:
        logger.info(f"Resolved default model alias: {model} -> {resolved}")
        return {**body, "model": resolved}, None
    return body, None


def get_model_backend(model: str) -> str:
    """
    Get configured backend for a model.

    Returns: "llama_swap" (default), "ollama", "lm_studio", or "mlx"

    Backend is determined by:
    1. Explicit "backend" field in custom_models.yaml
    2. MXFP4 models -> ollama (llama.cpp doesn't support MXFP4)
    3. Embedding models -> ollama
    4. Default -> llama_swap
    """
    base_name = model[len(MODEL_PREFIX):] if model.startswith(MODEL_PREFIX) else model

    # Check for explicit backend in config
    if base_name in CUSTOM_MODELS:
        backend = CUSTOM_MODELS[base_name].get("backend")
        if backend:
            return backend

    # MXFP4 models go to Ollama
    if is_mxfp4_model(model):
        return "ollama"

    # Embedding models go to Ollama
    if is_embedding_model(model):
        return "ollama"

    return "llama_swap"


def get_ollama_model_name(model: str) -> str:
    """
    Translate model name to Ollama model name if mapping exists.

    Handles both prefixed (ms/model-name) and unprefixed (model-name) formats.
    """
    # Strip model prefix if present
    base_name = model[len(MODEL_PREFIX):] if model.startswith(MODEL_PREFIX) else model

    # Check if there's a custom config with ollama_model mapping
    if base_name in CUSTOM_MODELS:
        ollama_name = CUSTOM_MODELS[base_name].get("ollama_model")
        if ollama_name:
            logger.info(f"Mapped {model} -> {ollama_name}")
            return ollama_name

    # No mapping found, return original
    return model


def get_lm_studio_model_name(model: str) -> str:
    """
    Translate model name to LM Studio model name if mapping exists.

    Handles both prefixed (ms/model-name) and unprefixed (model-name) formats.
    """
    base_name = model[len(MODEL_PREFIX):] if model.startswith(MODEL_PREFIX) else model

    if base_name in CUSTOM_MODELS:
        lm_studio_name = CUSTOM_MODELS[base_name].get("lm_studio_model")
        if lm_studio_name:
            logger.info(f"Mapped {model} -> {lm_studio_name} for LM Studio")
            return lm_studio_name

    # No mapping found, return base name (LM Studio uses different naming)
    return base_name


def get_mlx_model_name(model: str) -> str:
    """
    Translate model name to the MLX model name (HF repo or local path) if mapping exists.

    Handles both prefixed (ms/model-name) and unprefixed (model-name) formats.
    """
    base_name = model[len(MODEL_PREFIX):] if model.startswith(MODEL_PREFIX) else model

    if base_name in CUSTOM_MODELS:
        mlx_name = CUSTOM_MODELS[base_name].get("mlx_model")
        if mlx_name:
            logger.info(f"Mapped {model} -> {mlx_name} for MLX")
            return mlx_name

    # No mapping found, return base name
    return base_name


def get_model_ctx_size(model: str) -> int:
    """
    Get context size for a model from custom config.

    Returns the configured ctx_size or a reasonable default (32768).
    Ollama's default is only 2048 which is too small for most use cases.
    """
    base_name = model[len(MODEL_PREFIX):] if model.startswith(MODEL_PREFIX) else model

    if base_name in CUSTOM_MODELS:
        ctx_size = CUSTOM_MODELS[base_name].get("ctx_size")
        if ctx_size:
            return ctx_size

    # Default to 32k if not specified
    return 32768


def get_model_sampler_options(model: str) -> dict:
    """
    Parse sampler_args from custom config into Ollama options dict.

    Handles args like: --temp 0.7 --top-p 0.95 --top-k 40 --repeat-penalty 1.1
    Maps them to Ollama option names: temperature, top_p, top_k, repeat_penalty, min_p
    """
    base_name = model[len(MODEL_PREFIX):] if model.startswith(MODEL_PREFIX) else model

    if base_name not in CUSTOM_MODELS:
        return {}

    sampler_args = CUSTOM_MODELS[base_name].get("sampler_args", "")
    if not sampler_args:
        return {}

    options = {}
    # Map CLI arg names to Ollama option names
    arg_map = {
        "--temp": "temperature",
        "--temperature": "temperature",
        "--top-p": "top_p",
        "--top_p": "top_p",
        "--top-k": "top_k",
        "--top_k": "top_k",
        "--repeat-penalty": "repeat_penalty",
        "--repeat_penalty": "repeat_penalty",
        "--min-p": "min_p",
        "--min_p": "min_p",
        "--repeat-last-n": "repeat_last_n",
        "--repeat_last_n": "repeat_last_n",
    }

    # Parse args (simple space-separated key value pairs)
    parts = sampler_args.split()
    i = 0
    while i < len(parts):
        arg = parts[i]
        if arg in arg_map and i + 1 < len(parts):
            try:
                value = float(parts[i + 1])
                # top_k should be int
                if arg_map[arg] in ("top_k", "repeat_last_n"):
                    value = int(value)
                options[arg_map[arg]] = value
                i += 2
            except ValueError:
                i += 1
        else:
            i += 1

    if options:
        logger.info(f"Parsed sampler options for {model}: {options}")
    return options

# Load GPT-OSS Harmony encoding once at startup
ENC = load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)

# FastAPI app
app = FastAPI(title="Harmony Proxy", description="OpenAI/Anthropic proxy with Harmony support")

# Opt-in client authentication (disabled unless PROXY_AUTH_KEYCHAIN_SERVICE or PROXY_AUTH_ENV_VAR is set)
PROXY_AUTH = ProxyAuthenticator(ProxyAuthConfig.from_env())
if PROXY_AUTH.enabled:
    logger.info("Proxy Bearer token authentication is ENABLED")


@app.middleware("http")
async def enforce_proxy_auth(request: Request, call_next):
    if PROXY_AUTH.enabled and request.url.path not in EXEMPT_PATHS:
        allowed, status_code = PROXY_AUTH.verify(request.headers)
        if not allowed:
            return auth_error_response(status_code or 401)
    return await call_next(request)

# Request logs: metadata only unless REQUEST_LOG_BODIES=true; pruned after
# REQUEST_LOG_RETENTION_DAYS (see request_log.py)
REQUEST_LOGGER = RequestLogger.from_env(Path(os.path.dirname(__file__)) / "request_logs")
_pruned = REQUEST_LOGGER.prune()
if _pruned:
    logger.info(f"Pruned {_pruned} request logs older than the retention period")


def log_request(endpoint: str, body: dict, source: str = "unknown"):
    """Log an incoming request (metadata, or the full body when enabled)."""
    log_file = REQUEST_LOGGER.log_request(endpoint, body, source)
    logger.info(f"Logged request to {log_file}")
    return log_file


def is_harmony_model(model: str) -> bool:
    """Check if model requires Harmony encoding.

    This includes:
    - Models explicitly listed in HARMONY_MODELS
    - MXFP4 models (GPT-OSS quantized with MXFP4, routed to Ollama)
    """
    return model in HARMONY_MODELS or is_mxfp4_model(model)


# ============================================================================
# OpenAI to Harmony Conversion Functions
# ============================================================================

def openai_messages_to_harmony(messages: list) -> list:
    """
    Convert OpenAI message format to Harmony Message objects.

    Role mapping:
    - system -> Role.SYSTEM
    - user -> Role.USER
    - assistant -> Role.ASSISTANT (with tool_calls -> commentary channel)
    - developer -> Role.DEVELOPER
    - tool -> Role.TOOL (with tool name from tool_call_id mapping)
    """
    harmony_messages = []

    # Track tool_call_id -> tool_name mapping for tool results
    tool_call_id_to_name = {}

    for m in messages:
        role_str = m.get("role", "")
        content = m.get("content", "")
        tool_calls = m.get("tool_calls", [])
        tool_call_id = m.get("tool_call_id")

        # Handle assistant messages with tool calls
        if role_str == "assistant" and tool_calls:
            for tc in tool_calls:
                tc_id = tc.get("id", "")
                func = tc.get("function", {})
                fn_name = func.get("name", "")
                fn_args = func.get("arguments", "{}")

                # Track mapping for later tool results
                tool_call_id_to_name[tc_id] = fn_name

                # Create Harmony message for tool call
                harmony_messages.append(Message(
                    author=Author(role=Role.ASSISTANT),
                    channel="commentary",
                    recipient=f"functions.{fn_name}",
                    content=[TextContent(text=fn_args)],
                ))
            continue

        # Handle tool result messages
        if role_str == "tool":
            # Get tool name from the mapping
            tool_name = tool_call_id_to_name.get(tool_call_id, "unknown_tool")
            harmony_messages.append(Message(
                author=Author(role=Role.TOOL, name=tool_name),
                content=[TextContent(text=content)] if content else [],
            ))
            continue

        # Map standard OpenAI role string to Harmony Role enum
        role_map = {
            "system": Role.SYSTEM,
            "user": Role.USER,
            "assistant": Role.ASSISTANT,
            "developer": Role.DEVELOPER,
        }

        role = role_map.get(role_str)
        if role is None:
            logger.warning(f"Unknown role '{role_str}' in message, skipping")
            continue

        harmony_messages.append(Message(
            author=Author(role=role),
            content=[TextContent(text=content)] if content else [],
        ))

    return harmony_messages


def openai_tools_to_harmony(tools: list) -> list:
    """
    Convert OpenAI tool definitions to Harmony ToolDescription objects.

    OpenAI format:
    {"type": "function", "function": {"name": "...", "description": "...", "parameters": {...}}}
    """
    harmony_tools = []
    if not tools:
        return harmony_tools

    for t in tools:
        if t.get("type") != "function":
            continue
        fn = t.get("function", {})
        harmony_tools.append(ToolDescription(
            name=fn.get("name", ""),
            description=fn.get("description", ""),
            parameters=fn.get("parameters", {}),
        ))

    return harmony_tools


def build_conversation(body: dict) -> Conversation:
    """
    Build a Harmony Conversation from an OpenAI request body.

    Tools are included via SystemContent in a system message with the
    "functions" namespace, following Harmony convention.
    """
    openai_messages = body.get("messages", [])
    tools = openai_tools_to_harmony(body.get("tools", []))

    # First, convert all messages using openai_messages_to_harmony
    # This properly handles tool calls and tool results
    harmony_messages = openai_messages_to_harmony(openai_messages)

    # If we have tools, we need to replace the system message with one that includes tool definitions
    if tools:
        tool_namespace = ToolNamespaceConfig(
            name="functions",
            description="Available functions",
            tools=tools,
        )

        # Find existing system message and replace it, or add new one
        system_idx = None
        system_text = ""
        for i, msg in enumerate(harmony_messages):
            if msg.author.role == Role.SYSTEM:
                system_idx = i
                # Extract text from existing system content
                for c in msg.content:
                    if isinstance(c, TextContent):
                        system_text = c.text
                        break
                break

        # Create system message with tools
        system_content = SystemContent(
            model_identity=system_text,
            tools={"functions": tool_namespace},
        )
        system_message = Message(
            author=Author(role=Role.SYSTEM),
            content=[system_content],
        )

        if system_idx is not None:
            harmony_messages[system_idx] = system_message
        else:
            harmony_messages.insert(0, system_message)

    return Conversation(messages=harmony_messages)


def render_harmony_prompt(convo: Conversation) -> str:
    """
    Render a Harmony Conversation into a prompt string for GPT-OSS.
    Uses the GPT-OSS encoding to prepare for assistant completion.
    """
    tokens = ENC.render_conversation_for_completion(convo, Role.ASSISTANT)
    return ENC.decode(tokens)


# ============================================================================
# Harmony to OpenAI Conversion Functions
# ============================================================================

class HarmonySessionState:
    """
    Track streaming state to avoid duplicate emissions.
    Reset when channel/recipient changes (new message).
    """
    def __init__(self):
        self.emitted_tool_call_for_message = False
        self.emitted_role = False  # Only emit role in first content delta
        self.current_tool_call_id = None
        self.last_channel = None
        self.last_recipient = None
        self.has_tool_calls = False  # Track if ANY tool calls were made (for finish_reason)
        self.has_real_content = False  # Track if we emitted commentary tool calls or final content
        self.deferred_analysis_tool_calls = []  # Buffer analysis channel tool calls as fallback
        # JSON depth tracking for argument sanitization (GPT-OSS hallucination fix)
        self.args_json_depth = 0
        self.args_in_string = False
        self.args_escape_next = False
        self.args_first_object_complete = False
        # Persistent flag: once set, suppress ALL further content (including channel changes)
        # This handles GPT-OSS hallucinating tool responses after the real arguments
        self.suppress_remaining_output = False

    def check_and_update(self, channel: str, recipient: str) -> bool:
        """Check if state changed and update. Returns True if new message started."""
        if channel != self.last_channel or recipient != self.last_recipient:
            self.last_channel = channel
            self.last_recipient = recipient
            self.emitted_tool_call_for_message = False
            self.emitted_role = False
            self.current_tool_call_id = None
            # Reset JSON tracking for new message
            self.args_json_depth = 0
            self.args_in_string = False
            self.args_escape_next = False
            self.args_first_object_complete = False
            return True
        return False


def harmony_state_to_openai_deltas(parser: StreamableParser, model: str, state: HarmonySessionState, chunk_id: str, created: int) -> list:
    """
    Convert StreamableParser state to OpenAI streaming deltas.

    Channel handling:
    - commentary + functions.X recipient: TOOL CALL (preferred)
    - analysis + functions.X recipient: DEFERRED tool call (only used if no real content)
    - analysis (without functions recipient): IGNORE (internal reasoning)
    - commentary (without functions recipient): IGNORE
    - final: USER-VISIBLE content
    """
    deltas = []

    # If we've already truncated a tool call due to hallucination, suppress ALL further output
    # This prevents GPT-OSS hallucinated responses from leaking through as content
    if state.suppress_remaining_output:
        return deltas

    channel = parser.current_channel
    recipient = parser.current_recipient
    delta_text = parser.last_content_delta or ""

    # Track state changes
    state.check_and_update(channel, recipient)

    # Tool call with functions.X recipient
    if recipient and recipient.startswith("functions."):
        fn_name = sanitize_function_name(recipient.split(".", 1)[1])

        # Analysis channel tool calls are deferred (likely hallucinated chain-of-thought)
        # Only emit them at the end if there's no other content
        if channel == "analysis":
            # Buffer the tool call info for potential later use
            if not state.emitted_tool_call_for_message:
                state.emitted_tool_call_for_message = True
                tool_call_id = f"call_{uuid.uuid4().hex[:24]}"
                state.current_tool_call_id = tool_call_id
                state.deferred_analysis_tool_calls.append({
                    "fn_name": fn_name,
                    "tool_call_id": tool_call_id,
                    "arguments": delta_text,
                })
            elif delta_text and state.deferred_analysis_tool_calls:
                # Append to the last deferred tool call's arguments
                state.deferred_analysis_tool_calls[-1]["arguments"] += delta_text
            return deltas  # Don't emit yet

        # Commentary channel tool calls are emitted immediately (preferred)
        if not state.emitted_tool_call_for_message:
            # First chunk: emit tool call header with function name
            state.emitted_tool_call_for_message = True
            state.has_tool_calls = True  # Track for finish_reason
            state.has_real_content = True  # Mark that we have real content
            state.current_tool_call_id = f"call_{uuid.uuid4().hex[:24]}"

            delta = {
                "id": chunk_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "tool_calls": [{
                            "index": 0,
                            "id": state.current_tool_call_id,
                            "type": "function",
                            "function": {
                                "name": fn_name,
                                "arguments": "",
                            },
                        }],
                    },
                    "finish_reason": None,
                }],
            }
            deltas.append(delta)

        # Stream arguments incrementally, but stop after first JSON object
        # This handles GPT-OSS hallucination of tool responses
        if delta_text and not state.args_first_object_complete:
            # Filter delta_text to only include up to end of first JSON object
            filtered_text = []
            for c in delta_text:
                if state.args_first_object_complete:
                    break  # Stop processing once first object is done

                if state.args_escape_next:
                    state.args_escape_next = False
                    filtered_text.append(c)
                    continue

                if c == '\\' and state.args_in_string:
                    state.args_escape_next = True
                    filtered_text.append(c)
                    continue

                if c == '"' and not state.args_escape_next:
                    state.args_in_string = not state.args_in_string
                    filtered_text.append(c)
                    continue

                if not state.args_in_string:
                    if c == '{':
                        state.args_json_depth += 1
                        filtered_text.append(c)
                    elif c == '}':
                        state.args_json_depth -= 1
                        filtered_text.append(c)
                        if state.args_json_depth == 0:
                            state.args_first_object_complete = True
                            state.suppress_remaining_output = True  # Suppress all further output
                            logger.info("Streaming args: first JSON object complete, suppressing remaining hallucinated output")
                    else:
                        filtered_text.append(c)
                else:
                    filtered_text.append(c)

            emit_text = ''.join(filtered_text)
            if emit_text:
                delta = {
                    "id": chunk_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "tool_calls": [{
                                "index": 0,
                                "function": {
                                    "arguments": emit_text,
                                },
                            }],
                        },
                        "finish_reason": None,
                    }],
                }
                deltas.append(delta)

        return deltas

    # Final channel: user-visible assistant content
    if channel == "final" and delta_text:
        state.has_real_content = True  # Mark that we have real content

        # Build delta - only include role in first chunk (OpenAI spec)
        delta_content = {"content": delta_text}
        if not state.emitted_role:
            delta_content["role"] = "assistant"
            state.emitted_role = True

        delta = {
            "id": chunk_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "delta": delta_content,
                "finish_reason": None,
            }],
        }
        deltas.append(delta)
        return deltas

    return deltas


class HarmonyAccumulated:
    """
    Accumulate Harmony parser output for non-streaming responses.
    """
    def __init__(self):
        self.final_content = []
        self.tool_calls = []  # List of (name, args) tuples - preferred (from commentary channel)
        self.analysis_tool_calls = []  # Fallback tool calls from analysis channel

    def add_from_parser(self, parser: StreamableParser):
        """Extract and accumulate data from parser's completed messages."""
        for msg in parser.messages:
            channel = msg.channel
            recipient = msg.recipient

            # Get text content
            text = ""
            for c in msg.content:
                if hasattr(c, "text"):
                    text = c.text
                    break

            if channel == "final":
                self.final_content.append(text)
            elif recipient and recipient.startswith("functions."):
                fn_name = sanitize_function_name(recipient.split(".", 1)[1])
                if channel == "analysis":
                    # Analysis channel tool calls are fallback (likely hallucinated)
                    self.analysis_tool_calls.append((fn_name, text))
                else:
                    # Commentary channel tool calls are preferred
                    self.tool_calls.append((fn_name, text))

    def get_effective_tool_calls(self):
        """Get tool calls to use: prefer commentary, fall back to analysis if no other content."""
        if self.tool_calls:
            return self.tool_calls
        if self.final_content:
            return []  # Have final content, don't use analysis tool calls
        # No real content, use analysis tool calls as fallback
        return self.analysis_tool_calls


def harmony_state_to_openai_final(acc: HarmonyAccumulated, model: str) -> dict:
    """
    Build a non-streaming OpenAI chat completion from accumulated Harmony data.
    """
    import time

    message = {
        "role": "assistant",
        "content": "".join(acc.final_content) if acc.final_content else None,
    }
    finish_reason = "stop"

    # Use effective tool calls (prefers commentary, falls back to analysis if no other content)
    effective_tool_calls = acc.get_effective_tool_calls()
    if effective_tool_calls:
        message["tool_calls"] = []
        for fn_name, args in effective_tool_calls:
            # Sanitize arguments to handle GPT-OSS hallucination of tool responses
            clean_args = sanitize_tool_arguments(args)
            message["tool_calls"].append({
                "id": f"call_{uuid.uuid4().hex[:24]}",
                "type": "function",
                "function": {
                    "name": fn_name,
                    "arguments": clean_args,
                },
            })
        finish_reason = "tool_calls"

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish_reason,
        }],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        },
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    # Check if LM Studio is available
    lm_studio_status = "unknown"
    try:
        async with httpx.AsyncClient(timeout=2) as client:
            resp = await client.get(f"{LM_STUDIO_BASE}/v1/models")
            lm_studio_status = "running" if resp.status_code == 200 else "error"
    except Exception:
        lm_studio_status = "not_running"

    # Check if the MLX server is available
    mlx_status = "running" if await check_mlx_available() else "not_running"

    return {
        "status": "healthy",
        "harmony_models": list(HARMONY_MODELS),
        "llama_swap_base": LLAMA_SWAP_BASE,
        "lm_studio_base": LM_STUDIO_BASE,
        "lm_studio_status": lm_studio_status,
        "mlx_base": MLX_BASE,
        "mlx_status": mlx_status,
    }


# ============================================================================
# HTTP Endpoints
# ============================================================================

async def proxy_to_backend(base_url: str, path: str, body: dict, stream: bool):
    """
    Transparent passthrough to a backend (llama-swap, LM Studio, etc).
    Preserves request/response byte-for-byte.
    """
    url = f"{base_url}{path}"

    if stream:
        async def iter_stream():
            response_log = REQUEST_LOGGER.response_log_path(body.get("model", "unknown"))

            async with httpx.AsyncClient(timeout=None) as client:
                async with client.stream("POST", url, json=body, timeout=None) as resp:
                    if response_log is None:
                        async for chunk in resp.aiter_raw():
                            yield chunk
                        return
                    with open(response_log, "a") as f:
                        async for chunk in resp.aiter_raw():
                            f.write(chunk.decode("utf-8", errors="replace"))
                            yield chunk
                    logger.info(f"Logged streaming response to {response_log}")
        return StreamingResponse(iter_stream(), media_type="text/event-stream")
    else:
        async with httpx.AsyncClient(timeout=None) as client:
            resp = await client.post(url, json=body, timeout=None)
            return json_response_from_backend(resp)


def json_response_from_backend(resp) -> JSONResponse:
    """
    Build a JSONResponse from a backend reply, tolerating non-JSON bodies.

    Backends can return plain-text errors (e.g. llama-swap mid-reload); parsing
    those with resp.json() used to crash the proxy with a 500. Wrap them in an
    OpenAI-style error object instead, preserving the backend's status code.
    """
    try:
        return JSONResponse(content=resp.json(), status_code=resp.status_code)
    except (json.JSONDecodeError, ValueError):
        detail = resp.text[:500] if resp.text else "empty response from backend"
        status = resp.status_code if resp.status_code >= 400 else 502
        return JSONResponse(
            content={"error": {"message": f"Backend returned non-JSON response: {detail}", "type": "server_error"}},
            status_code=status,
        )


async def proxy_openai_endpoint(path: str, body: dict, stream: bool):
    """
    Transparent passthrough to llama-swap for non-Harmony models.
    Preserves request/response byte-for-byte.
    """
    return await proxy_to_backend(LLAMA_SWAP_BASE, path, body, stream)


# OpenAI-request sampling fields passed to Ollama as options of the same name.
REQUEST_SAMPLING_OPTIONS = (
    "temperature", "top_p", "top_k", "min_p", "seed", "stop",
    "presence_penalty", "frequency_penalty", "repeat_penalty",
)


def ollama_messages(messages: list) -> list:
    """OpenAI chat messages -> Ollama /api/chat messages (copies; the input is unchanged).

    OpenAI clients send an assistant message's tool_calls[].function.arguments as a JSON
    string; Ollama's native API requires an object and rejects the whole request (400)
    otherwise. Arguments that aren't valid JSON are passed on as sent, so Ollama's own
    error reaches the client. Everything else, including role "tool" results, is unchanged.
    """
    converted = []
    for message in messages:
        if message.get("role") == "assistant" and message.get("tool_calls"):
            message = {**message, "tool_calls": [ollama_tool_call(tc) for tc in message["tool_calls"]]}
        converted.append(message)
    return converted


def ollama_tool_call(tool_call: dict) -> dict:
    function = tool_call.get("function") or {}
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError:
            return tool_call
        return {**tool_call, "function": {**function, "arguments": arguments}}
    return tool_call


def ollama_error_response(status_code: int, raw_body: bytes) -> JSONResponse:
    """Ollama's error, passed on with its status instead of an empty 200 reply."""
    text = raw_body.decode("utf-8", errors="replace")
    try:
        detail = json.loads(text).get("error") or text
    except (json.JSONDecodeError, AttributeError):
        detail = text
    logger.warning(f"Ollama returned {status_code}: {detail[:300]}")
    return JSONResponse(
        content={"error": {"message": f"Ollama: {detail}", "type": "upstream_error"}},
        status_code=status_code,
    )


def build_ollama_chat_body(body: dict, stream: bool) -> dict:
    """Translate an OpenAI chat request into an Ollama native /api/chat request."""
    model = body.get("model", "")
    ollama_body = {
        "model": get_ollama_model_name(model),
        "messages": ollama_messages(body.get("messages", [])),
        "stream": stream,
        "think": False,
        "keep_alive": OLLAMA_KEEP_ALIVE_SECONDS,
        "options": {"num_ctx": get_model_ctx_size(model), **get_model_sampler_options(model)},
    }
    for key in ("max_tokens", "max_completion_tokens"):  # OpenAI's old and new names
        if key in body:
            ollama_body["options"]["num_predict"] = body[key]
    # Pass through tools for function calling
    if "tools" in body:
        ollama_body["tools"] = body["tools"]
    # OpenAI response_format -> Ollama format ("json", or a JSON schema object)
    response_format = body.get("response_format") or {}
    if response_format.get("type") == "json_object":
        ollama_body["format"] = "json"
    elif response_format.get("type") == "json_schema":
        ollama_body["format"] = response_format.get("json_schema", {}).get("schema", "json")
    # Sampling fields the client sends win over the route's defaults. Test presence,
    # not truthiness: an explicit 0 (temperature 0, seed 0) is a real setting.
    for key in REQUEST_SAMPLING_OPTIONS:
        if key in body:
            ollama_body["options"][key] = body[key]
    return ollama_body


def openai_tool_calls(ollama_tool_calls: list, first_index: Optional[int] = None) -> list:
    """Ollama message.tool_calls -> OpenAI tool_calls.

    Streamed deltas must carry each call's position in the reply; pass first_index
    (the number of calls already sent) to number them.
    """
    converted = []
    for position, tc in enumerate(ollama_tool_calls):
        call = {
            "id": tc.get("id", f"call_{uuid.uuid4().hex[:8]}"),
            "type": "function",
            "function": {
                "name": tc["function"]["name"],
                "arguments": json.dumps(tc["function"]["arguments"]),
            },
        }
        if first_index is not None:
            call["index"] = first_index + position
        converted.append(call)
    return converted


async def handle_ollama_chat(body: dict, stream: bool):
    """
    Route chat completions through Ollama's native /api/chat endpoint.

    Uses native API instead of /v1/chat/completions because:
    - Supports think:false to disable reasoning mode
    - Supports num_ctx to override Ollama's default 2048 context
    Converts Ollama's response format to OpenAI format.
    """
    model = body.get("model", "")
    ollama_body = build_ollama_chat_body(body, stream)
    ollama_model = ollama_body["model"]

    url = f"{OLLAMA_BASE}/api/chat"
    chat_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"
    created = int(datetime.now().timestamp())

    # Log the options actually sent (route defaults plus the client's overrides)
    logger.info(f"Ollama chat: {model} -> {ollama_model}, options={ollama_body['options']}")

    def sse_chunk(delta: dict, finish_reason: Optional[str]) -> str:
        data = json.dumps({
            "id": chat_id, "object": "chat.completion.chunk",
            "created": created, "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        })
        return f"data: {data}\n\n"

    if stream:
        # Open the stream before answering, so an Ollama error can still be
        # returned with its own status instead of an empty 200 event stream.
        client = httpx.AsyncClient(timeout=None)
        resp = await client.send(client.build_request("POST", url, json=ollama_body), stream=True)
        if resp.status_code != 200:
            raw_error = await resp.aread()
            await resp.aclose()
            await client.aclose()
            return ollama_error_response(resp.status_code, raw_error)

        async def iter_sse():
            tool_call_count = 0
            try:
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    msg = chunk.get("message", {})
                    content = msg.get("content", "")

                    if msg.get("tool_calls"):
                        # Ollama sends each tool call whole, in one chunk
                        deltas = openai_tool_calls(msg["tool_calls"], first_index=tool_call_count)
                        tool_call_count += len(deltas)
                        yield sse_chunk({"tool_calls": deltas}, None)
                    if content:
                        yield sse_chunk({"content": content}, None)
                    if chunk.get("done", False):
                        yield sse_chunk({}, "tool_calls" if tool_call_count else "stop")
                        yield "data: [DONE]\n\n"
            finally:
                await resp.aclose()
                await client.aclose()
        return StreamingResponse(iter_sse(), media_type="text/event-stream")
    else:
        async with httpx.AsyncClient(timeout=None) as client:
            resp = await client.post(url, json=ollama_body, timeout=None)
        if resp.status_code != 200:
            return ollama_error_response(resp.status_code, resp.content)
        data = resp.json()

        msg = data.get("message", {})
        prompt_tokens = data.get("prompt_eval_count", 0)
        completion_tokens = data.get("eval_count", 0)

        # Build OpenAI-format message
        openai_msg = {"role": "assistant", "content": msg.get("content", "")}
        if "tool_calls" in msg:
            openai_msg["tool_calls"] = openai_tool_calls(msg["tool_calls"])

        finish_reason = data.get("done_reason", "stop")
        if "tool_calls" in msg:
            finish_reason = "tool_calls"

        openai_resp = {
            "id": chat_id, "object": "chat.completion",
            "created": created, "model": model,
            "choices": [{
                "index": 0,
                "message": openai_msg,
                "finish_reason": finish_reason,
            }],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }
        return JSONResponse(content=openai_resp)


async def handle_chat_with_harmony(body: dict, stream: bool, backend: Optional[str] = None):
    """
    Handle chat completions for Harmony models (GPT-OSS).
    Converts OpenAI format to Harmony, calls backend, converts back.

    Routes to:
    - LM Studio if backend="lm_studio" (uses /v1/completions)
    - Ollama for MXFP4 models (llama.cpp doesn't support MXFP4)
    - llama-swap for all other Harmony models
    """
    model = body.get("model", "")

    # Determine backend if not explicitly specified
    if backend is None:
        backend = get_model_backend(model)

    use_ollama = backend == "ollama" or is_mxfp4_model(model)
    use_lm_studio = backend == "lm_studio"

    # Convert OpenAI request to Harmony format
    convo = build_conversation(body)
    harmony_prompt = render_harmony_prompt(convo)

    # Debug: log the Harmony prompt (first 500 chars)
    logger.debug(f"Harmony prompt (first 500 chars): {harmony_prompt[:500]}")

    if use_ollama:
        # Ollama backend - use /api/generate with raw mode
        # CRITICAL: Override stop sequences - Ollama's default stops at Harmony tokens
        # which breaks streaming. We need full Harmony output for parsing.
        ollama_model = get_ollama_model_name(model)
        ctx_size = get_model_ctx_size(model)
        sampler_opts = get_model_sampler_options(model)
        backend_req = {
            "model": ollama_model,
            "prompt": harmony_prompt,
            "stream": True,
            "raw": True,
            "keep_alive": OLLAMA_KEEP_ALIVE_SECONDS,
            "options": {
                "stop": [],
                "repeat_penalty": 1.1,
                "repeat_last_n": 64,
                "num_ctx": ctx_size,
                **sampler_opts,
            },
        }
        logger.info(f"Ollama request: num_ctx={ctx_size}, sampler_opts={sampler_opts}")
        if "max_tokens" in body:
            backend_req["options"]["num_predict"] = body["max_tokens"]
        if "temperature" in body:
            backend_req["options"]["temperature"] = body["temperature"]
        if "repeat_penalty" in body:
            backend_req["options"]["repeat_penalty"] = body["repeat_penalty"]
        url = f"{OLLAMA_BASE}/api/generate"
        logger.info(f"Routing MXFP4 model {model} -> {ollama_model} to Ollama: {url}")
    elif use_lm_studio:
        # LM Studio backend - use /v1/completions (OpenAI-compatible)
        lm_studio_model = get_lm_studio_model_name(model)
        sampler_opts = get_model_sampler_options(model)

        backend_req = {
            "model": lm_studio_model,
            "prompt": harmony_prompt,
            "stream": True,
        }

        # Apply sampler options from config (LM Studio uses standard OpenAI param names)
        # Supported: temperature, top_p, top_k, repeat_penalty, min_p
        for key in ("temperature", "top_p", "top_k", "min_p", "repeat_penalty"):
            if key in sampler_opts:
                backend_req[key] = sampler_opts[key]

        # Request body overrides config settings
        for key in ("max_tokens", "temperature", "top_p", "top_k", "min_p", "repeat_penalty", "stop"):
            if key in body:
                backend_req[key] = body[key]

        url = f"{LM_STUDIO_BASE}/v1/completions"
        logger.info(f"Routing Harmony model {model} -> {lm_studio_model} to LM Studio: {url}")
        logger.info(f"LM Studio request sampler_opts: {sampler_opts}")
    else:
        # llama-swap backend - use /v1/completions
        backend_req = {
            "model": model,
            "prompt": harmony_prompt,
            "stream": True,
        }
        for key in ("max_tokens", "temperature", "top_p", "stop"):
            if key in body:
                backend_req[key] = body[key]
        url = f"{LLAMA_SWAP_BASE}/v1/completions"

    if stream:
        # Streaming response - client must be created inside generator
        # to avoid closing before iteration starts
        async def iter_sse():
            import time
            parser = StreamableParser(ENC, role=Role.ASSISTANT)
            state = HarmonySessionState()
            harmony_parse_failed = False
            chunk_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
            created = int(time.time())
            chunks_received = 0
            deltas_emitted = 0
            accumulated_raw = []  # For debugging if nothing is emitted

            logger.info(f"Starting streaming request to {url}")
            async with httpx.AsyncClient(timeout=None) as client:
                async with client.stream("POST", url, json=backend_req, timeout=None) as resp:
                    logger.info(f"Upstream response status: {resp.status_code}")

                    # Handle upstream errors (e.g., context length exceeded)
                    if resp.status_code != 200:
                        error_body = await resp.aread()
                        error_text = error_body.decode("utf-8", errors="replace")
                        logger.error(f"Upstream error {resp.status_code}: {error_text[:500]}")

                        # Return error as assistant message so Goose knows what happened
                        error_chunk = {
                            "id": chunk_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "delta": {"role": "assistant", "content": f"Error from model server: {error_text[:200]}"},
                                "finish_reason": None,
                            }],
                        }
                        yield f"data: {json.dumps(error_chunk)}\n\n"
                        stop_chunk = {
                            "id": chunk_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        }
                        yield f"data: {json.dumps(stop_chunk)}\n\n"
                        yield "data: [DONE]\n\n"
                        return

                    async for line in resp.aiter_lines():
                        if not line:
                            continue

                        # Parse line based on backend format
                        if use_ollama:
                            # Ollama: NDJSON format {"response": "...", "done": false}
                            try:
                                chunk = json.loads(line)
                                if chunk.get("done"):
                                    break
                                content = chunk.get("response", "")
                            except json.JSONDecodeError:
                                continue
                        else:
                            # llama-swap: SSE format "data: {...}"
                            if not line.startswith("data: "):
                                continue
                            data = line[6:]
                            if data == "[DONE]":
                                break
                            try:
                                chunk = json.loads(data)
                                content = chunk.get("choices", [{}])[0].get("text", "")
                            except json.JSONDecodeError:
                                continue

                        chunks_received += 1
                        if content:
                            accumulated_raw.append(content)
                            if harmony_parse_failed:
                                # After Harmony parse failure, DO NOT stream raw content.
                                # The decoded content contains structural garbage (role names,
                                # channel names, recipients) that should not be shown to users.
                                # Limit accumulation to prevent waiting forever on hallucinating model.
                                if len(accumulated_raw) > 100:
                                    logger.warning("Harmony parse failed and accumulated 100+ chunks, breaking to avoid indefinite wait")
                                    break
                                continue
                            else:
                                try:
                                    tokens = ENC.encode(content, allowed_special='all')
                                    for token in tokens:
                                        parser.process(token)
                                        deltas = harmony_state_to_openai_deltas(parser, model, state, chunk_id, created)
                                        for delta in deltas:
                                            deltas_emitted += 1
                                            yield f"data: {json.dumps(delta)}\n\n"
                                        # Check if we should stop streaming (tool call JSON complete)
                                        if state.suppress_remaining_output:
                                            logger.info("Suppression triggered, breaking out of stream to avoid waiting for hallucination")
                                            break
                                    # Also need to break outer loop
                                    if state.suppress_remaining_output:
                                        break
                                except Exception as e:
                                    logger.warning(f"Harmony parse error in stream, falling back to accumulate-only: {e}")
                                    logger.debug(f"Raw content that failed Harmony parse: {content[:200]}")
                                    harmony_parse_failed = True
                                    # DO NOT stream raw content - it contains structural garbage.
                                    # The content will be accumulated for debugging in the logs.

            # Finalize parsing by sending <|end|> if we're still in Harmony mode
            if not harmony_parse_failed:
                try:
                    tokens = ENC.encode("<|end|>", allowed_special='all')
                    for token in tokens:
                        parser.process(token)
                        deltas = harmony_state_to_openai_deltas(parser, model, state, chunk_id, created)
                        for delta in deltas:
                            yield f"data: {json.dumps(delta)}\n\n"
                except Exception:
                    pass  # Ignore finalization errors in streaming

            # Emit deferred analysis tool calls if we have no other content
            # These are likely hallucinated chain-of-thought, but better than nothing
            if not state.has_real_content and state.deferred_analysis_tool_calls:
                logger.info(f"Emitting {len(state.deferred_analysis_tool_calls)} deferred analysis tool call(s) as fallback")
                for deferred in state.deferred_analysis_tool_calls:
                    # Emit tool call header
                    header_delta = {
                        "id": chunk_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "delta": {
                                "role": "assistant",
                                "tool_calls": [{
                                    "index": 0,
                                    "id": deferred["tool_call_id"],
                                    "type": "function",
                                    "function": {
                                        "name": deferred["fn_name"],
                                        "arguments": "",
                                    },
                                }],
                            },
                            "finish_reason": None,
                        }],
                    }
                    yield f"data: {json.dumps(header_delta)}\n\n"
                    deltas_emitted += 1

                    # Emit arguments (sanitized to handle GPT-OSS hallucination)
                    if deferred["arguments"]:
                        clean_args = sanitize_tool_arguments(deferred["arguments"])
                        args_delta = {
                            "id": chunk_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "delta": {
                                    "tool_calls": [{
                                        "index": 0,
                                        "function": {
                                            "arguments": clean_args,
                                        },
                                    }],
                                },
                                "finish_reason": None,
                            }],
                        }
                        yield f"data: {json.dumps(args_delta)}\n\n"
                        deltas_emitted += 1

                    state.has_tool_calls = True

            # Log parser state if we emitted nothing (helps debug)
            if deltas_emitted == 0:
                raw_text = "".join(accumulated_raw)
                logger.warning(f"No deltas emitted! Raw content ({len(raw_text)} chars): {raw_text[:500]}")
                logger.warning(f"Parser state: messages={len(parser.messages)}, "
                             f"current_channel={parser.current_channel}, current_recipient={parser.current_recipient}")
                for i, msg in enumerate(parser.messages):
                    logger.warning(f"  Message {i}: channel={msg.channel}, recipient={msg.recipient}")

                # Determine appropriate error message
                if chunks_received == 0 or len(raw_text) == 0:
                    # Model returned empty response - likely context overflow
                    error_msg = "Model returned empty response. This usually means the conversation context exceeded the model's limit. Try starting a new conversation or reducing the context size."
                    logger.error(f"Empty response from model (context overflow?): chunks_received={chunks_received}")
                elif harmony_parse_failed:
                    error_msg = "Model generated malformed output (Harmony parse failure). This may happen with complex prompts or many tools. Try simplifying the request or using a different model."
                    logger.error(f"Harmony parse failure with no output")
                else:
                    # Model generated something but we couldn't extract content
                    error_msg = "Model generated output but no usable content was extracted. The model may be confused. Try rephrasing your request."
                    logger.error(f"No content extracted from model output")

                error_chunk = {
                    "id": chunk_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "delta": {"role": "assistant", "content": error_msg},
                        "finish_reason": None,
                    }],
                }
                yield f"data: {json.dumps(error_chunk)}\n\n"
                deltas_emitted += 1

            # Emit final chunk with appropriate finish_reason
            logger.info(f"Stream complete: chunks_received={chunks_received}, deltas_emitted={deltas_emitted}, has_tool_calls={state.has_tool_calls}")
            finish_reason = "tool_calls" if state.has_tool_calls else "stop"
            stop_chunk = {
                "id": chunk_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{
                    "index": 0,
                    "delta": {},
                    "finish_reason": finish_reason,
                }],
            }
            yield f"data: {json.dumps(stop_chunk)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(iter_sse(), media_type="text/event-stream")
    else:
        # Non-streaming response
        parser = StreamableParser(ENC, role=Role.ASSISTANT)
        raw_content = []  # Fallback if Harmony parsing fails
        harmony_parse_failed = False

        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream("POST", url, json=backend_req, timeout=None) as resp:
                # Handle upstream errors (e.g., context length exceeded)
                if resp.status_code != 200:
                    error_body = await resp.aread()
                    error_text = error_body.decode("utf-8", errors="replace")
                    logger.error(f"Upstream error {resp.status_code}: {error_text[:500]}")

                    return JSONResponse(
                        content={
                            "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
                            "object": "chat.completion",
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "message": {"role": "assistant", "content": f"Error from model server: {error_text[:200]}"},
                                "finish_reason": "stop",
                            }],
                            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                        },
                        status_code=resp.status_code,
                    )

                async for line in resp.aiter_lines():
                    if not line:
                        continue

                    # Parse line based on backend format
                    if use_ollama:
                        # Ollama: NDJSON format {"response": "...", "done": false}
                        try:
                            chunk = json.loads(line)
                            if chunk.get("done"):
                                break
                            content = chunk.get("response", "")
                        except json.JSONDecodeError:
                            continue
                    else:
                        # llama-swap: SSE format "data: {...}"
                        if not line.startswith("data: "):
                            continue
                        data = line[6:]
                        if data == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data)
                            content = chunk.get("choices", [{}])[0].get("text", "")
                        except json.JSONDecodeError:
                            continue

                    if content:
                        raw_content.append(content)
                        if harmony_parse_failed:
                            # Limit accumulation to prevent waiting forever
                            if len(raw_content) > 100:
                                logger.warning("Harmony parse failed and accumulated 100+ chunks, breaking")
                                break
                        else:
                            try:
                                tokens = ENC.encode(content, allowed_special='all')
                                for token in tokens:
                                    parser.process(token)
                            except Exception as e:
                                logger.warning(f"Harmony parse error, falling back to accumulate-only: {e}")
                                harmony_parse_failed = True

        if harmony_parse_failed:
            # Return error message - raw content is structural garbage, not usable
            error_msg = "Model generated malformed output (Harmony parse failure). This may happen with complex prompts or many tools. Try simplifying the request or using a different model."
            logger.error(f"Non-streaming Harmony parse failed, returning error to client")
            return JSONResponse(content={
                "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
                "object": "chat.completion",
                "model": model,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": error_msg},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            })

        # Finalize parsing by adding <|end|> if content doesn't end with it
        raw_text = "".join(raw_content)
        if raw_text and not raw_text.rstrip().endswith("<|end|>"):
            try:
                tokens = ENC.encode("<|end|>", allowed_special='all')
                for token in tokens:
                    parser.process(token)
            except Exception as e:
                logger.warning(f"Failed to finalize Harmony parsing: {e}")

        # Log what we actually received and parsed
        logger.info(f"Raw content received: {len(raw_text)} chars, first 200: {raw_text[:200]}")
        logger.info(f"Parser messages count: {len(parser.messages)}")
        for i, msg in enumerate(parser.messages):
            logger.info(f"Parser message {i}: channel={getattr(msg, 'channel', None)}, recipient={getattr(msg, 'recipient', None)}")

        # Accumulate and return final response
        acc = HarmonyAccumulated()
        acc.add_from_parser(parser)
        logger.info(f"Accumulated: final_content={len(acc.final_content)}, tool_calls={len(acc.tool_calls)}")
        return JSONResponse(content=harmony_state_to_openai_final(acc, model))


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    """
    OpenAI-compatible chat completions endpoint.

    Routes requests based on model configuration:
    - Harmony models (GPT-OSS): Harmony encoding via our proxy
    - LM Studio models: Direct passthrough (LM Studio handles tool calls natively)
    - Default (llama-swap): Direct passthrough
    """
    try:
        body = await request.json()
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    body, err_resp = resolve_default_model_body(body)
    if err_resp is not None:
        return err_resp

    model = body.get("model", "")
    stream = body.get("stream", False)

    # Log request for debugging
    user_agent = request.headers.get("user-agent", "unknown")
    log_request("/v1/chat/completions", body, source=user_agent)

    remote = REMOTE_BACKENDS.resolve_model(model)
    if remote is not None:
        remote_backend, upstream_model = remote
        logger.info(
            f"Chat completion request: model={model}, stream={stream}, "
            f"backend=remote:{remote_backend.name}, upstream_model={upstream_model}"
        )
        return await REMOTE_BACKENDS.proxy_request(
            remote_backend,
            upstream_model,
            "/v1/chat/completions",
            body,
            stream,
            json_response_from_backend,
            REQUEST_LOGGER.response_log_path(model) if stream else None,
        )

    backend = get_model_backend(model)
    logger.info(f"Chat completion request: model={model}, stream={stream}, backend={backend}, harmony={is_harmony_model(model)}")

    # Route based on backend and model type
    if backend == "lm_studio":
        # LM Studio backend - check if server is available
        if not await check_lm_studio_available():
            return JSONResponse(
                content={"error": {"message": "LM Studio is not running. Please start LM Studio GUI and enable the local server (Developer tab > Local Server).", "type": "server_error"}},
                status_code=503,
            )
        # GPT-OSS models still need our Harmony encoding (LM Studio's is unreliable)
        if is_harmony_model(model):
            return await handle_chat_with_harmony(body, stream, backend="lm_studio")

        # Non-Harmony models: apply config settings then passthrough to LM Studio
        # LM Studio uses standard OpenAI parameter names (top_p, temperature, etc.)
        sampler_opts = get_model_sampler_options(model)
        lm_body = {**body, "model": get_lm_studio_model_name(model)}

        # Apply sampler options from config (only if not already in request body)
        for key in ("temperature", "top_p", "top_k", "min_p", "repeat_penalty"):
            if key in sampler_opts and key not in body:
                lm_body[key] = sampler_opts[key]

        logger.info(f"LM Studio passthrough sampler_opts: {sampler_opts}")
        return await proxy_to_backend(LM_STUDIO_BASE, "/v1/chat/completions", lm_body, stream)

    # MLX backend (mlx_lm.server) - OpenAI-compatible passthrough
    if backend == "mlx":
        if not await check_mlx_available():
            return JSONResponse(
                content={"error": {"message": f"MLX server is not running at {MLX_BASE}. Start the stack with ./model start (requires mlx-lm: uv tool install mlx-lm).", "type": "server_error"}},
                status_code=503,
            )
        sampler_opts = get_model_sampler_options(model)
        mlx_body = {**body, "model": get_mlx_model_name(model)}

        # Apply sampler options from config (only if not already in request body)
        # mlx_lm.server uses OpenAI names, except repeat_penalty -> repetition_penalty
        for key in ("temperature", "top_p", "top_k", "min_p"):
            if key in sampler_opts and key not in body:
                mlx_body[key] = sampler_opts[key]
        if "repeat_penalty" in sampler_opts and "repetition_penalty" not in body:
            mlx_body["repetition_penalty"] = sampler_opts["repeat_penalty"]

        logger.info(f"MLX passthrough sampler_opts: {sampler_opts}")
        return await proxy_to_backend(MLX_BASE, "/v1/chat/completions", mlx_body, stream)

    # Ollama backend - use native /api/chat (supports think:false and num_ctx)
    if backend == "ollama":
        return await handle_ollama_chat(body, stream)

    # Harmony models (GPT-OSS): use Harmony encoding/decoding
    if is_harmony_model(model):
        return await handle_chat_with_harmony(body, stream)

    # Default: passthrough to llama-swap
    return await proxy_openai_endpoint("/v1/chat/completions", body, stream)


# ============================================================================
# Passthrough Endpoints (non-Harmony)
# ============================================================================

@app.post("/v1/completions")
async def completions(request: Request):
    """Legacy completions endpoint - passthrough only."""
    body = await request.json()
    body, err_resp = resolve_default_model_body(body)
    if err_resp is not None:
        return err_resp
    model = body.get("model", "")
    stream = body.get("stream", False)
    remote = REMOTE_BACKENDS.resolve_model(model)
    if remote is not None:
        remote_backend, upstream_model = remote
        return await REMOTE_BACKENDS.proxy_request(
            remote_backend,
            upstream_model,
            "/v1/completions",
            body,
            stream,
            json_response_from_backend,
            REQUEST_LOGGER.response_log_path(model) if stream else None,
        )
    return await proxy_openai_endpoint("/v1/completions", body, stream)


@app.post("/v1/embeddings")
async def embeddings(request: Request):
    """Embeddings endpoint - routes embedding models to Ollama."""
    body = await request.json()
    body, err_resp = resolve_default_model_body(body)
    if err_resp is not None:
        return err_resp
    model = body.get("model", "")

    remote = REMOTE_BACKENDS.resolve_model(model)
    if remote is not None:
        remote_backend, upstream_model = remote
        return await REMOTE_BACKENDS.proxy_request(
            remote_backend,
            upstream_model,
            "/v1/embeddings",
            body,
            False,
            json_response_from_backend,
        )

    if is_embedding_model(model):
        # Route embedding models to Ollama
        ollama_model = get_ollama_model_name(model)
        ollama_body = {**body, "model": ollama_model}
        logger.info(f"Routing embedding request: {model} -> {ollama_model} via Ollama")
        async with httpx.AsyncClient(timeout=60) as client:
            try:
                resp = await client.post(f"{OLLAMA_BASE}/v1/embeddings", json=ollama_body)
                return json_response_from_backend(resp)
            except Exception as e:
                logger.error(f"Ollama embeddings request failed: {e}")
                return JSONResponse(
                    content={"error": {"message": str(e), "type": "server_error"}},
                    status_code=500
                )
    else:
        # Non-embedding models passthrough to llama-swap
        return await proxy_openai_endpoint("/v1/embeddings", body, stream=False)


# Decision models (Jev): POST /v1/systemone, forwarded to Ollama
app.include_router(create_decision_router(
    ollama_base=OLLAMA_BASE,
    keep_alive_seconds=OLLAMA_KEEP_ALIVE_SECONDS,
    map_model_name=get_ollama_model_name,
    to_response=json_response_from_backend,
    logger=logger,
))


@app.get("/v1/models")
async def list_models():
    """List available models: llama-swap's, installed Ollama routes, and configured remote backends."""
    created = int(datetime.now().timestamp())
    async with httpx.AsyncClient(timeout=30) as client:
        try:
            resp = await client.get(f"{LLAMA_SWAP_BASE}/v1/models")
        except httpx.HTTPError as e:
            # e.g. llama-swap restarting after ./model pull or sync
            logger.warning(f"llama-swap model list unavailable: {e}")
            return JSONResponse(
                content={"error": {"message": f"llama-swap unavailable: {e}", "type": "server_error"}},
                status_code=502,
            )
        if resp.status_code != 200:
            return json_response_from_backend(resp)
        try:
            tags = await client.get(f"{OLLAMA_BASE}/api/tags")
            tags.raise_for_status()
            installed = installed_ollama_models(tags.json())
        except (httpx.HTTPError, ValueError) as e:
            logger.warning(f"Ollama model list unavailable, listing other backends only: {e}")
            installed = None
    extra = (
        ollama_routed_model_entries(CUSTOM_MODELS, installed, MODEL_PREFIX, created)
        if installed is not None
        else []
    )
    remote_entries = await REMOTE_BACKENDS.discover_models(created)
    default_entry = DEFAULT_MODEL.model_entry(created)
    if default_entry is not None:
        extra = [default_entry, *extra]
    return JSONResponse(content=merge_model_lists(resp.json(), extra + remote_entries))


# ============================================================================
# Anthropic Messages API (passthrough only)
# ============================================================================

@app.post("/v1/messages")
async def anthropic_messages(request: Request):
    """
    Anthropic Messages API - always passthrough, no Harmony conversion.

    Harmony is designed for OpenAI message format, not Anthropic's format.
    Mixing them would risk undefined behavior.

    Preserves Anthropic-specific SSE event types:
    - message_start, content_block_delta, content_block_stop
    - message_delta, message_stop
    """
    body = await request.json()
    body, err_resp = resolve_default_model_body(body)
    if err_resp is not None:
        return err_resp
    model = body.get("model", "")
    stream = body.get("stream", False)

    remote = REMOTE_BACKENDS.resolve_model(model)
    if remote is not None:
        remote_backend, upstream_model = remote
        logger.info(
            f"Anthropic messages request: model={model}, stream={stream}, "
            f"backend=remote:{remote_backend.name}, upstream_model={upstream_model}"
        )
        return await REMOTE_BACKENDS.proxy_request(
            remote_backend,
            upstream_model,
            "/v1/messages",
            body,
            stream,
            json_response_from_backend,
            REQUEST_LOGGER.response_log_path(model) if stream else None,
        )

    logger.info(f"Anthropic messages request: model={model}, stream={stream}")

    url = f"{LLAMA_SWAP_BASE}/v1/messages"
    async with httpx.AsyncClient(timeout=None) as client:
        if stream:
            # Stream raw bytes to preserve Anthropic SSE format
            async def iter_stream():
                async with client.stream("POST", url, json=body, timeout=None) as resp:
                    async for chunk in resp.aiter_raw():
                        yield chunk
            return StreamingResponse(iter_stream(), media_type="text/event-stream")
        else:
            resp = await client.post(url, json=body, timeout=None)
            return json_response_from_backend(resp)
