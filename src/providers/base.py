from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, AsyncIterator, Dict, List

import httpx


class BaseProvider(ABC):
    """Abstract base for provider adapters."""

    def __init__(self, config: Any, client: httpx.AsyncClient):
        self.config = config
        self.client = client
        self.auto_list_models = getattr(config, "auto_list_models", False)

    @abstractmethod
    async def chat_completion(
        self,
        provider_model_id: str,
        messages: list,
        params: dict,
    ) -> Dict[str, Any]:
        """Non-streaming chat completion."""

    @abstractmethod
    async def chat_completion_stream(
        self,
        provider_model_id: str,
        messages: list,
        params: dict,
    ) -> AsyncIterator[str]:
        """Streaming chat completion returning SSE chunks."""

    async def list_models(self) -> List[str]:
        """Return available models for the provider.

        Providers that support discovery should override this; default
        implementation uses configured models for backward compatibility.
        """
        return [model.name for model in getattr(self.config, "models", [])]
