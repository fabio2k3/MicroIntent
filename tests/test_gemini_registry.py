from toolrouter import registry


def test_gemini_registry():
    assert "gemini" in registry.available("extractor")
    assert registry.build("extractor", "gemini").name == "gemini"  # no requiere API key