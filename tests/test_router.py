def test_auto_list_models_feature():
    """Test that auto_list_models works correctly."""
    
    # Test configuration with auto_list_models enabled and disabled
    config_data = {
        "providers": {
            "openai_test": {
                "type": "openai",
                "api_key": "test-key",
                "auto_list_models": True,
                # No explicit models list - should auto-detect all
            },
            "anthropic_test": {
                "type": "anthropic", 
                "api_key": "test-key",
                "auto_list_models": False,
                "models": ["claude-3-opus-20240229"]  # Manual selection only
            }
        }
    }
    
    with tempfile.NamedTemporaryFile(mode='w', delete=False) as f:
        yaml.dump(config_data, f)
        config_path = f.name
    
    try:
        router = Router()
        router.load_config(config_path)
        
        models = router.list_models()
        
        # Should have OpenAI models (auto-listed) and Anthropic model (manual)
        assert len(models) > 0
        
        # Check that auto-listed flag is set correctly
        auto_list_flags = [model.get("auto Listed", False) for model in models]
        assert any(auto_list_flags)  # At least one auto-listed model
        assert not all(auto_list_flags)  # Not all should be auto-listed
        
    finally:
        os.unlink(config_path)