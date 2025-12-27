from __future__ import annotations
from typing import List, Dict
import logging
from .base import BaseProvider
from anthropic import Anthropic

logger = logging.getLogger(__name__)

class AnthropicProvider(BaseProvider):
    def __init__(self, config: dict):
        super().__init__(config)
        self.api_key = config.get("api_key")
        
        kwargs = {
            "api_key": self.api_key,
        }
        self.client = Anthropic(**kwargs)

    async def list_models(self) -> List[str]:
        """List models available from this provider.
        
        Anthropic doesn't support dynamic model listing, so we return configured model names.
        """
        return [m['name'] for m in self.config.get("models", [])]

    async def get_model_info(self, model_name: str) -> dict:
        """Get detailed information about a specific Anthropic model."""
        for model in self.config.get("models", []):
            if model['name'] == model_name:
                return {
                    "id": model_name,
                    "created": 0,
                    "owned_by": "anthropic",
                    "context_length": 200000,
                }
        logger.error(f"Anthropic model '{model_name}' not found in config")
        return {"error": f"Model '{model_name}' not found"}
