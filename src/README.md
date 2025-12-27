# Model Router Documentation

## Overview

The Model Router is a flexible system for routing requests between multiple AI model providers with customizable load balancing and fallback strategies.

## Provider Configuration

Each provider in your configuration can now optionally enable automatic listing of all available models through the `auto_list_models` flag. This allows you to expose every model supported by a provider, rather than manually specifying which models should be available.

### Configuration Structure

```yaml
providers:
  # Provider name
  openai_provider: 
    type: "openai"  # or "anthropic", "google", etc.
    api_key: "your-api-key"
    
    # Optional: Enable automatic listing of all available models
    auto_list_models: true
    
    # Optional: Manually specify subset of models (ignored if auto_list_models is true)
    # models:
    #   - "gpt-4-turbo"
    #   - "gpt-3.5-turbo"
    
  anthropic_provider:
    type: "anthropic"
    api_key: "your-anthropic-key"
    
    # Optional: Disable auto-listing (default behavior)
    auto_list_models: false
    
    # Manually specify which models to expose
    models:
      - "claude-3-opus-20240229"
      - "claude-3-haiku-20240307"
      
  llama_cpp_provider:
    type: "llama_cpp"
    model_path: "./models"
    
    # Enable automatic discovery of all model files in the directory
    auto_list_models: true
    
    # Optional: Manually specify models (ignored if auto_list_models is true)
    # models:
    #   - "mistral-7b-instruct-v0.1.Q4_K_M.gguf"
    #   - "llama-2-7b-chat.Q5_K_M.gguf"
```

### Configuration Options

| Option | Type | Description | Default |
|--------|------|-------------|---------|
| `auto_list_models` | boolean | When true, automatically lists all available models from the provider. When false, only uses manually specified models (or none). | `false` |
| `models` | list | Manually specify which models to expose. Ignored if `auto_list_models: true`. | `[]` (empty) |

### Provider-Specific Behavior

#### OpenAI Provider
When `auto_list_models: true`, the router will call the OpenAI API to retrieve all available model IDs dynamically.

```yaml
openai:
  type: "openai"
  api_key: "sk-..."
  auto_list_models: true  # Automatically lists all OpenAI models
```

#### Anthropic Provider  
Anthropic doesn't have a direct model listing endpoint, so the system provides common available models as a fallback when `auto_list_models: true`.

```yaml
anthropic:
  type: "anthropic" 
  api_key: "sk-..."
  auto_list_models: false  # Only use manually specified models
  
  # Manually specify which Claude models to expose
  models:
    - "claude-3-opus-20240229"
    - "claude-3-haiku-20240307"
```

#### Llama.cpp Provider
When `auto_list_models: true`, the router will scan the specified `model_path` directory and all subdirectories for model files with common extensions (.gguf, .bin, .pt, .safetensors). This automatically discovers all available local models.

```yaml
llama_cpp:
  type: "llama_cpp"
  model_path: "/path/to/your/models"
  auto_list_models: true  # Automatically discovers all model files in directory
```

### Model Naming Convention

When using auto-listing, models will be prefixed with their provider name:

```bash
# Example output from router.list_models()
[
  {"name": "openai:gpt-4-turbo", "provider": "openai", "model": "gpt-4-turbo"},
  {"name": "anthropic:claude-3-opus-20240229", "provider": "anthropic", "model": "claude-3-opus-20240229"},
  {"name": "llama_cpp:mistral-7b-instruct-v0.1.Q4_K_M.gguf", "provider": "llama_cpp", "model": "mistral-7b-instruct-v0.1.Q4_K_M.gguf"}
]
```

### Use Cases

1. **Full Exposure**: Set `auto_list_models: true` to expose all available models from a provider
2. **Curated Selection**: Keep `auto_list_models: false` and manually specify only the models you want to support
3. **Hybrid Approach**: Mix providers with auto-listing enabled and disabled for different use cases

### Benefits

- **Dynamic Model Discovery**: Automatically discover new models as they become available
- **Reduced Maintenance**: No need to update configuration when providers add new models
- **Flexibility**: Choose per-provider whether to auto-list or manually curate model availability