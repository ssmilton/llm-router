class AnthropicProvider(BaseProvider):
    def __init__(self, config: dict):
        super().__init__(config)
        self.api_key = config.get("api_key")
        
        # Initialize client with auto_list_models support
        if not hasattr(self, 'client'):
            from anthropic import Anthropic
            
            kwargs = {
                "api_key": self.api_key,
            }
            
            self.client = Anthropic(**kwargs)

    def list_models(self) -> List[str]:
        """List all available models when auto_list_models is True."""
        
        if not self.auto_list_models:
            return self.config.get("models", [])
            
        try:
            # Note: Anthropic API doesn't have a direct model listing endpoint
            # Return commonly available models as fallback
            common_models = [
                "claude-3-5-sonnet-20240620",
                "claude-3-haiku-20240307", 
                "claude-3-opus-20240229",
                "claude-3-sonnet-20240229"
            ]
            
            # Filter by configured models if any
            configured = self.config.get("models", [])
            if configured:
                return [m for m in common_models if m in configured]
                
            return common_models
            
        except Exception as e:
            logger.error(f"Failed to list Anthropic models: {e}")
            return []