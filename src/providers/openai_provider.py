class OpenAIProvider(BaseProvider):
    def __init__(self, config: dict):
        super().__init__(config)
        self.api_key = config.get("api_key")
        self.base_url = config.get("base_url", "https://api.openai.com/v1")
        
        # Initialize client with auto_list_models support
        if not hasattr(self, 'client'):
            import openai
            
            kwargs = {
                "api_key": self.api_key,
                "base_url": self.base_url,
            }
            
            # For local deployments or custom endpoints
            if self.base_url != "https://api.openai.com/v1":
                from openai import OpenAI
                self.client = OpenAI(**kwargs)
            else:
                self.client = openai.OpenAI(**kwargs)

    def list_models(self) -> List[str]:
        """List all available models when auto_list_models is True, 
        otherwise return configured subset or empty list."""
        
        if not self.auto_list_models:
            # Return only manually configured models if any
            return self.config.get("models", [])
            
        try:
            response = self.client.models.list()
            return [model.id for model in response.data]
        except Exception as e:
            logger.error(f"Failed to list OpenAI models: {e}")
            return []