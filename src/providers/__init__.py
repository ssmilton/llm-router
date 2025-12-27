from .base_provider import BaseProvider
from .openai_provider import OpenAIProvider
from .anthropic_provider import AnthropicProvider
from .llama_cpp_provider import LlamaCppProvider

# Provider registry
PROVIDER_REGISTRY = {
    "openai": OpenAIProvider,
    "anthropic": AnthropicProvider,
    "llama_cpp": LlamaCppProvider,
}