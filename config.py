"""Model configuration for the DelphiAgent AutoGen clients."""

import getpass
import os
import sys


class ModelConfig:
    """Provide validated model settings without exposing API credentials."""

    API_KEY_ENV = "CEREBRAS_API_KEY"

    def __init__(self):
        # Cerebras supports the OpenAI-compatible chat completions API used by
        # the AutoGen clients in this project.
        self.configs = {
            "qwen-3.8-27b": {
                "base_url": "https://api.cerebras.ai/v1",
                "model": "qwen-3.8-27b",
            },
            "gpt-oss-120b": {
                "base_url": "https://api.cerebras.ai/v1",
                "model": "gpt-oss-120b",
            },
            "inkling-2-small": {
                "base_url": "https://api.cerebras.ai/v1",
                "model": "inkling-2-small",
            }
        }

    @classmethod
    def prompt_for_api_key(cls, stage_name):
        """Prompt securely and retain the key only in this process."""
        if not sys.stdin.isatty():
            raise RuntimeError(
                f"An interactive terminal is required to enter {cls.API_KEY_ENV}."
            )

        print(
            f"\n{stage_name}: API key required. "
            "Input is hidden and will not be saved.",
            flush=True,
        )
        api_key = getpass.getpass(
            f"{cls.API_KEY_ENV}: "
        ).strip()
        if not api_key:
            raise ValueError(f"{cls.API_KEY_ENV} cannot be empty.")

        os.environ[cls.API_KEY_ENV] = api_key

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
