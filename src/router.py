from __future__ import annotations

from typing import Dict, List, Tuple

import httpx

from .config import Config
from .providers.anthropic import AnthropicProvider
from .providers.base import BaseProvider
from .providers.llama_cpp import LlamaCppProvider
from .providers.ollama import OllamaProvider
from .providers.openai import OpenAIProvider
from .providers.openrouter import OpenRouterProvider
from .providers.qwen import QwenProvider


class ModelRouter:
    """Core routing logic mapping models to providers."""

    def __init__(self, config: Config):
        self.config = config
        self._model_map = self._build_model_map()
        self._http_client = httpx.AsyncClient(
            limits=httpx.Limits(max_keepalive_connections=100, max_connections=200)
        )
        self._providers = self._initialize_providers()

    def _build_model_map(self) -> dict:
        model_map = {}

        for provider_name, provider_config in self.config.providers.items():
            if not provider_config.enabled:
                continue

            for model_config in provider_config.models:
                model_map[model_config.name] = (
                    provider_name,
                    model_config.provider_model_id,
                    model_config,
                )

                for alias in model_config.aliases:
                    model_map[alias] = (
                        provider_name,
                        model_config.provider_model_id,
                        model_config,
                    )

        return model_map

    def _initialize_providers(self) -> dict:
        providers: dict[str, BaseProvider] = {}

        for provider_name, provider_config in self.config.providers.items():
            if not provider_config.enabled:
                continue

            provider_type = provider_config.type
            if provider_type == "openai":
                providers[provider_name] = OpenAIProvider(
                    provider_config, self._http_client
                )
            elif provider_type == "anthropic":
                providers[provider_name] = AnthropicProvider(
                    provider_config, self._http_client
                )
            elif provider_type == "ollama":
                providers[provider_name] = OllamaProvider(
                    provider_config, self._http_client
                )
            elif provider_type == "llama_cpp":
                providers[provider_name] = LlamaCppProvider(
                    provider_config, self._http_client
                )
            elif provider_type == "openrouter":
                providers[provider_name] = OpenRouterProvider(
                    provider_config, self._http_client
                )
            elif provider_type == "qwen":
                providers[provider_name] = QwenProvider(provider_config, self._http_client)
            else:
                raise ValueError(f"Unknown provider type: {provider_type}")

        return providers

    async def resolve_model(self, model_name: str) -> Tuple[BaseProvider, str]:
        if model_name in self._model_map:
            provider_name, provider_model_id, _ = self._model_map[model_name]
            provider = self._providers[provider_name]
            return provider, provider_model_id

        # Fallback: query providers that support auto model discovery.
        for provider_name, provider_config in self.config.providers.items():
            if not provider_config.enabled or not provider_config.auto_list_models:
                continue

            provider = self._providers.get(provider_name)
            if provider is None:
                continue

            try:
                available_models = await provider.list_models()
            except Exception:
                continue

            if model_name in available_models:
                # Cache result for subsequent lookups
                self._model_map[model_name] = (provider_name, model_name, None)
                return provider, model_name

        available = sorted(self._model_map.keys())
        raise ValueError(
            f"Model '{model_name}' not found. Available models: {available}"
        )

    async def list_models(self) -> List[Dict]:
        """List all models from configured providers.

        Supports providers that auto-discover models (e.g., llama.cpp).
        """
        models: List[Dict] = []
        seen = set()

        for provider_name, provider_config in self.config.providers.items():
            if not provider_config.enabled:
                continue

            provider = self._providers.get(provider_name)
            provider_models: List[str] = []

            if provider_config.auto_list_models and provider is not None:
                try:
                    provider_models = await provider.list_models()
                except Exception as exc:
                    provider_models = []
                    # Defer logging to keep router output clean; provider already logs errors.

            if provider_models:
                for model_id in provider_models:
                    if model_id in seen:
                        continue
                    seen.add(model_id)
                    models.append(
                        {
                            "id": model_id,
                            "object": "model",
                            "created": 0,
                            "owned_by": provider_name,
                            "provider": provider_name,
                            "provider_type": provider_config.type,
                        }
                    )
                continue

            for model_config in provider_config.models:
                if model_config.name in seen:
                    continue
                seen.add(model_config.name)

                models.append(
                    {
                        "id": model_config.name,
                        "object": "model",
                        "created": 0,
                        "owned_by": provider_name,
                        "provider": provider_name,
                        "provider_type": provider_config.type,
                    }
                )

        return models

    def list_configured_models(self) -> List[Dict]:
        """Return all models configured for every enabled provider.

        Unlike :meth:`list_models`, this returns every configured model without
        deduplication and includes provider-specific metadata to aid
        introspection.
        """

        models = []

        for provider_name, provider_config in self.config.providers.items():
            if not provider_config.enabled:
                continue

            for model_config in provider_config.models:
                models.append(
                    {
                        "id": model_config.name,
                        "object": "model",
                        "created": 0,
                        "owned_by": provider_name,
                        "provider": provider_name,
                        "provider_type": provider_config.type,
                        "provider_model_id": model_config.provider_model_id,
                        "aliases": model_config.aliases,
                    }
                )

        return models

    async def close(self) -> None:
        await self._http_client.aclose()
