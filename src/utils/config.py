"""
Configuration management via YAML files with environment-variable overrides.

Example
-------
>>> cfg = ConfigManager("configs/pipeline_config.yaml")
>>> lr = cfg.get("model.hyperparameters.learning_rate", default=1e-3)
"""
import os
from pathlib import Path
from typing import Any, Optional
import yaml


class ConfigManager:
    """
    Loads a YAML config and provides dot-notation access with optional
    environment-variable overrides (env vars take precedence).
    """

    def __init__(self, config_path: str | Path) -> None:
        self._path = Path(config_path)
        if not self._path.exists():
            raise FileNotFoundError(f"Config file not found: {self._path}")
        with open(self._path) as fh:
            self._cfg: dict = yaml.safe_load(fh) or {}

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def get(self, key: str, default: Any = None) -> Any:
        """
        Fetch a value using dot-notation (e.g. ``"model.lr"``).

        Environment variables are checked first, formatted as the uppercased
        key with dots replaced by underscores (e.g. ``MODEL_LR``).
        """
        env_key = key.upper().replace(".", "_")
        env_val = os.getenv(env_key)
        if env_val is not None:
            return self._cast(env_val)

        parts = key.split(".")
        node: Any = self._cfg
        for part in parts:
            if not isinstance(node, dict):
                return default
            node = node.get(part)
            if node is None:
                return default
        return node

    def get_section(self, section: str) -> dict:
        """Return a top-level config section as a dict."""
        return self._cfg.get(section, {})

    def as_dict(self) -> dict:
        """Return the full config as a plain dict."""
        return dict(self._cfg)

    def __repr__(self) -> str:
        return f"ConfigManager(path={self._path})"

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _cast(value: str) -> Any:
        """Attempt to cast an environment-variable string to a Python type."""
        for fn in (int, float):
            try:
                return fn(value)
            except (ValueError, TypeError):
                pass
        if value.lower() in ("true", "1", "yes"):
            return True
        if value.lower() in ("false", "0", "no"):
            return False
        return value


def load_yaml(path: str | Path) -> dict:
    """Thin convenience wrapper for loading any YAML file."""
    with open(path) as fh:
        return yaml.safe_load(fh) or {}


def save_yaml(data: dict, path: str | Path) -> None:
    """Persist a dict to a YAML file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        yaml.dump(data, fh, default_flow_style=False, sort_keys=False)
