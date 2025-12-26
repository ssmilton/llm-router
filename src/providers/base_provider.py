from abc import ABC, abstractmethod


class BaseProvider(ABC):
    def __init__(self, config: dict):
        self.config = config
        self.auto_list_models = config.get("auto_list_models", False)
        # ... existing initialization ...

    @abstractmethod
    def list_models(self) -> List[str]:
        """List models available from this provider.
        
        If auto_list_models is True, should return all available models.
        If False, may return only configured subset or empty list.
        """
        pass

    @abstractmethod
    def get_model_info(self, model_name: str) -> dict:
        # ... existing method ...
        pass