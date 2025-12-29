# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

This is an OpenAI-compatible LLM router built with FastAPI that consolidates multiple LLM providers (OpenAI, Anthropic, Ollama, llama.cpp, OpenRouter, Qwen) behind a single `/v1` API surface. The router handles request transformation, provider-specific authentication, and response normalization to maintain OpenAI API compatibility.

## Development Commands

### Running the API

```bash
# Development mode with auto-reload
uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload

# Production mode
uvicorn src.main:app --host 0.0.0.0 --port 8000
```

### Docker

```bash
# Build and run with docker-compose
docker-compose up --build

# Run in background
docker-compose up -d
```

### Testing

```bash
# Run tests
pytest tests/

# Run specific test file
pytest tests/test_router.py

# Run with coverage
pytest --cov=src tests/
```

## Architecture

### Core Components

1. **src/main.py** - FastAPI application entry point
   - Defines HTTP endpoints (`/v1/chat/completions`, `/v1/models`, `/health`)
   - Handles API key authentication via Bearer tokens
   - Manages streaming and non-streaming responses

2. **src/router.py** - ModelRouter class (central routing logic)
   - Builds model-to-provider mapping from config
   - Resolves model names to provider instances
   - Supports auto-discovery fallback for unknown models
   - Manages shared httpx.AsyncClient connection pool

3. **src/config.py** - Configuration loader
   - Loads `config/providers.yaml`
   - Substitutes environment variables using `${VAR_NAME}` syntax
   - Validates against duplicate model names across providers
   - Pydantic models: Config, ProviderConfig, ModelConfig, ServerConfig

4. **src/providers/** - Provider adapters
   - **base.py** - BaseProvider abstract class defining the interface
   - Each provider implements `chat_completion()` and `chat_completion_stream()`
   - Providers transform OpenAI-compatible requests to provider-specific formats
   - Anthropic provider converts responses back to OpenAI format

### Provider System

All providers inherit from `BaseProvider` and must implement:
- `async chat_completion(provider_model_id, messages, params)` - non-streaming
- `async chat_completion_stream(provider_model_id, messages, params)` - SSE streaming
- `async list_models()` - optional, for auto-discovery support

Providers currently supported:
- **OpenAI** (openai.py) - Direct OpenAI API passthrough
- **Anthropic** (anthropic.py) - Transforms messages (system message handling) and responses
- **Ollama** (ollama.py) - Local Ollama server
- **llama.cpp** (llama_cpp.py) - llama.cpp server with auto model discovery
- **OpenRouter** (openrouter.py) - OpenRouter proxy service
- **Qwen** (qwen.py) - Alibaba Qwen/DashScope API

### Model Resolution Flow

1. Client requests model name (e.g., "gpt-4" or "claude-sonnet-4-5")
2. Router checks `_model_map` (built from config at startup)
3. If found, returns cached (provider, provider_model_id) tuple
4. If not found, queries providers with `auto_list_models: true`
5. If discovered, caches result and returns provider
6. If still not found, raises ValueError with available models list

### Configuration System

Models are configured in `config/providers.yaml`:

```yaml
providers:
  provider_name:
    type: "openai|anthropic|ollama|llama_cpp|openrouter|qwen"
    base_url: "https://api.example.com"
    api_key: "${ENV_VAR}"  # Environment variable substitution
    enabled: true
    timeout: 60
    max_retries: 2
    auto_list_models: false  # Enable auto-discovery
    models:
      - name: "user-facing-name"
        provider_model_id: "provider-internal-id"
        aliases: ["alias1", "alias2"]
```

**auto_list_models feature**:
- When `true`, provider dynamically lists all available models
- When `false`, only manually configured models are exposed
- Reduces maintenance when providers add new models
- Models can be resolved at runtime via fallback discovery

### Request Flow

1. FastAPI receives POST to `/v1/chat/completions`
2. Optional API key verification (if configured)
3. Router resolves model name to provider instance
4. Request parameters extracted and filtered (temperature, top_p, etc.)
5. Provider transforms request to its native format
6. For streaming: StreamingResponse with SSE chunks
7. For non-streaming: Direct JSON response
8. Errors converted to OpenAI error format

### Response Normalization

Anthropic provider normalizes responses to OpenAI format:
- `anthropic_response["content"][0]["text"]` → `choices[0].message.content`
- Token usage: `input_tokens`/`output_tokens` → `prompt_tokens`/`completion_tokens`
- Stream chunks: Anthropic events → OpenAI SSE format

## Configuration Notes

- Environment variables in config use `${VARIABLE}` syntax (not `$VARIABLE`)
- The `base_url` field is required for all providers
- Model names must be unique across all enabled providers
- Aliases can duplicate model names (pointing to the same provider_model_id)
- Empty `api_keys` list in server config disables authentication

## API Endpoints

- `POST /v1/chat/completions` - Main chat endpoint (OpenAI-compatible)
- `GET /v1/models` - Lists all unique models (deduplicated)
- `GET /v1/models/all` - Lists all configured models with provider metadata
- `GET /health` - Health check with provider status

## Adding a New Provider

1. Create `src/providers/new_provider.py` inheriting from `BaseProvider`
2. Implement `chat_completion()` and `chat_completion_stream()`
3. Optionally implement `list_models()` for auto-discovery
4. Add provider instantiation in `src/router.py` `_initialize_providers()`
5. Update `config/providers.yaml` with provider configuration
6. Set environment variables for API keys
