from abc import ABC, abstractmethod
from typing import List, Dict

class BaseProvider(ABC):
    def __init__(self, config: dict):
        self.config = config
        self.auto_list_models = config.get("auto_list_models", False)

    @abstractmethod
    async def list_models(self) -> List[str]:
        """List models available from this provider.
        
        If auto_list_models is True, should return all available models.
        If False, may return only configured subset or empty list.
        """
        pass

    @abstractmethod
    async def get_model_info(self, model_name: str) -> dict:
        """Get detailed information about a specific model."""
        pass
