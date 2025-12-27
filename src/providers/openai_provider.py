from __future__ import annotations
from typing import List
import logging
from .base import BaseProvider
from openai import AsyncOpenAI

logger = logging.getLogger(__name__)

class OpenAIProvider(BaseProvider):
    def __init__(self, config: dict):
        super().__init__(config)
        self.api_key = config.get("api_key")
        self.base_url = config.get("base_url", "https://api.openai.com/v1")
        
        kwargs = {
            "api_key": self.api_key,
            "base_url": self.base_url,
        }
        self.client = AsyncOpenAI(**kwargs)

    async def list_models(self) -> List[str]:
        """List all available models when auto_list_models is True, 
        otherwise return configured subset or empty list."""
        
        if not self.auto_list_models:
            # Return only manually configured models' names
            return [m['name'] for m in self.config.get("models", [])]
            
        try:
            response = await self.client.models.list()
            return [model.id for model in response.data]
        except Exception as e:
            logger.error(f"Failed to list OpenAI models: {e}")
            return []

    async def get_model_info(self, model_name: str) -> dict:
        try:
            model = await self.client.models.retrieve(model_name)
            return {
                "id": model.id,
                "created": model.created,
                "owned_by": model.owned_by,
                "context_length": getattr(model, 'context_length', None),
            }
        except Exception as e:
            logger.error(f"Failed to retrieve model info for {model_name}: {e}")
            return {"error": str(e)}
