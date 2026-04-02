"""Configuration management."""

import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).parent.parent


def load_config() -> dict:
    """Load configuration from YAML file."""
    with open(PROJECT_ROOT / "config" / "config.yaml") as f:
        return yaml.safe_load(f)
