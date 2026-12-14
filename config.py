"""Model configuration for the DelphiAgent AutoGen clients."""

import os


class ModelConfig:
    """Provide validated model settings without exposing API credentials."""

    API_KEY_ENV = "CODECRAFT_API_KEY"

    def __init__(self):
        # Keep provider/model settings here. Read the API key when requested so
        # environment changes made after object creation are also respected.
        self.configs = {
            "claude-opus-4.8": {
                "base_url": "https://codecraftapi.com/v1",
                "model": "claude-opus-4.8",
                "cache_seed": 42,
                "price": [0.008303, 0.008303],
            }
        }

    def get_config(self, model_name):
        """Return a fresh AutoGen-compatible config for the requested model."""
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")

        model_name = model_name.strip()
        config = self.configs.get(model_name)
        if config is None:
            available = ", ".join(sorted(self.configs))
            raise ValueError(
                f"Configuration for model {model_name!r} not found. "
                f"Available models: {available or 'none'}."
            )

        api_key = os.environ.get(self.API_KEY_ENV, "").strip()
        if not api_key:
            raise ValueError(
                f"{self.API_KEY_ENV} environment variable is not set or is empty. "
                "Set it before starting DelphiAgent."
            )

        # Return a copy so callers cannot accidentally mutate the shared
        # configuration, especially the nested price list.
        result = dict(config)
        result["api_key"] = api_key
        if isinstance(config.get("price"), list):
            result["price"] = list(config["price"])

        return result
