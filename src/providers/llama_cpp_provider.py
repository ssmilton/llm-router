import os
from typing import List
import logging
from pathlib import Path
from .base import BaseProvider

logger = logging.getLogger(__name__)

class LlamaCppProvider(BaseProvider):
    def __init__(self, config: dict):
        super().__init__(config)
        self.model_path = config.get("model_path", "./models")
        self.models = config.get("models", [])
        
        # Ensure model_path is absolute
        self.model_path = os.path.abspath(self.model_path)
        
        # Scan models on initialization
        self._scan_model_directory()

    def _scan_model_directory(self):
        """Scan the model directory for potential model files."""
        try:
            supported_extensions = {'.gguf', '.bin', '.pt', '.safetensors', '.pth'}
            self.model_files = []
            
            if not os.path.exists(self.model_path):
                logger.warning(f"Model path {self.model_path} does not exist")
                return
                
            # Walk through all subdirectories
            for root, dirs, files in os.walk(self.model_path):
                for file in files:
                    _, ext = os.path.splitext(file)
                    if ext.lower() in supported_extensions:
                        # Create relative path from model_path
                        full_path = os.path.join(root, file)
                        rel_path = os.path.relpath(full_path, self.model_path)
                        # Normalize path separators for consistency
                        rel_path = rel_path.replace(os.sep, '/')
                        self.model_files.append(rel_path)
                        
            logger.info(f"Discovered {len(self.model_files)} models in {self.model_path}")
            
        except Exception as e:
            logger.error(f"Error scanning model directory {self.model_path}: {e}")
            self.model_files = []

    def list_models(self) -> List[str]:
        """List all available models when auto_list_models is True,
        otherwise return configured subset or empty list."""
        
        if not self.auto_list_models:
            # Return only manually configured models
            return self.models
            
        # Always rescan when auto_list_models is True to catch newly added models
        self._scan_model_directory()
        return self.model_files

    def get_model_info(self, model_name: str) -> dict:
        """Get information about a specific model."""
        # Return basic info for llama.cpp models
        model_path = os.path.join(self.model_path, model_name)
        info = {
            "type": "llama_cpp",
            "provider": "llama_cpp",
        }
        
        if os.path.exists(model_path):
            info["size_bytes"] = os.path.getsize(model_path)
            info["format"] = os.path.splitext(model_name)[1].lstrip('.').lower()
            
        return info