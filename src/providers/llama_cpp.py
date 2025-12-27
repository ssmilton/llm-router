from __future__ import annotations

import logging
from typing import List

from .base import BaseProvider

logger = logging.getLogger(__name__)


class LlamaCppProvider(BaseProvider):
    async def chat_completion(self, provider_model_id: str, messages: list, params: dict):
        payload = {
            "model": provider_model_id,
            "messages": messages,
            **params,
        }

        response = await self.client.post(
            f"{self.config.base_url}/v1/chat/completions",
            json=payload,
            timeout=self.config.timeout,
        )
        response.raise_for_status()
        return response.json()

    async def chat_completion_stream(
        self, provider_model_id: str, messages: list, params: dict
    ):
        payload = {
            "model": provider_model_id,
            "messages": messages,
            "stream": True,
            **params,
        }

        async with self.client.stream(
            "POST",
            f"{self.config.base_url}/v1/chat/completions",
            json=payload,
            timeout=self.config.timeout,
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    yield line + "\n\n"

    async def list_models(self) -> List[str]:
        """List models from llama.cpp when auto discovery is enabled."""

        if not self.auto_list_models:
            return [model.name for model in getattr(self.config, "models", [])]

        try:
            response = await self.client.get(
                f"{self.config.base_url}/v1/models",
                timeout=self.config.timeout,
            )
            response.raise_for_status()
            data = response.json()
            models = data.get("data", [])
            return [
                model["id"]
                for model in models
                if isinstance(model, dict) and "id" in model
            ]
        except Exception as exc:
            logger.error("Failed to list llama.cpp models: %s", exc)
            return []
