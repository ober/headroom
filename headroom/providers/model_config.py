"""Shared model configuration loading for provider implementations.

Both ``AnthropicProvider`` and ``OpenAIProvider`` contained nearly
identical ``_load_custom_model_config`` and ``_warn_unknown_model``
functions.  This module extracts the common logic so each provider
delegates to a single implementation parameterised by the provider key
(``"anthropic"`` or ``"openai"``).
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

from headroom import paths as _paths

logger = logging.getLogger(__name__)

_UNKNOWN_MODEL_WARNINGS: set[str] = set()


def load_custom_model_config(
    provider_key: str,
    extra_fields: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Load custom model configuration from environment or config file.

    Checks (in order):
    1. ``HEADROOM_MODEL_LIMITS`` environment variable (JSON string or
       file path)
    2. ``~/.headroom/config/models.json`` (or the legacy
       ``~/.headroom/models.json``)

    Args:
        provider_key: Top-level key in the JSON to look up
            (``"anthropic"`` or ``"openai"``).
        extra_fields: Additional field names beyond ``"context_limits"``
            and ``"pricing"`` to merge (e.g. ``("encodings",)`` for
            OpenAI).

    Returns:
        Dict with ``"context_limits"``, ``"pricing"``, and any
        *extra_fields* keys.
    """
    config: dict[str, Any] = {"context_limits": {}, "pricing": {}}
    for f in extra_fields:
        config[f] = {}

    # -- Environment variable -------------------------------------------------
    env_config = os.environ.get("HEADROOM_MODEL_LIMITS", "")
    if env_config:
        try:
            if os.path.isfile(env_config):
                with open(env_config) as fh:
                    loaded = json.load(fh)
            else:
                loaded = json.loads(env_config)

            section = loaded.get(provider_key, loaded)
            if "context_limits" in section:
                config["context_limits"].update(section["context_limits"])
            if "pricing" in section:
                config["pricing"].update(section["pricing"])
            for f in extra_fields:
                if f in section:
                    config[f].update(section[f])

            logger.debug("Loaded custom %s model config from HEADROOM_MODEL_LIMITS", provider_key)
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Failed to load HEADROOM_MODEL_LIMITS: %s", exc)

    # -- Config file ----------------------------------------------------------
    config_file = _paths.models_config_path()
    if not config_file.exists():
        legacy_models = _paths.workspace_dir() / "models.json"
        if legacy_models.exists():
            config_file = legacy_models
    if config_file.exists():
        try:
            with open(config_file) as fh:
                loaded = json.load(fh)

            section = loaded.get(provider_key, {})
            if "context_limits" in section:
                for model, limit in section["context_limits"].items():
                    if model not in config["context_limits"]:
                        config["context_limits"][model] = limit
            if "pricing" in section:
                for model, pricing in section["pricing"].items():
                    if model not in config["pricing"]:
                        config["pricing"][model] = pricing
            for f in extra_fields:
                if f in section:
                    for model, val in section[f].items():
                        if model not in config[f]:
                            config[f][model] = val

            logger.debug("Loaded custom %s model config from %s", provider_key, config_file)
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Failed to load %s: %s", config_file, exc)

    return config


def warn_unknown_model(
    provider_label: str,
    model: str,
    limit: int,
    reason: str,
) -> None:
    """Emit a one-shot warning for an unrecognised model.

    Args:
        provider_label: Human-readable provider name shown in the
            warning (e.g. ``"Anthropic"`` or ``"OpenAI"``).
        model: Model identifier.
        limit: The fallback context limit being used.
        reason: Short explanation of why the fallback was chosen.
    """
    if model not in _UNKNOWN_MODEL_WARNINGS:
        _UNKNOWN_MODEL_WARNINGS.add(model)
        logger.warning(
            "Unknown %s model '%s': %s (%s tokens). "
            "To configure explicitly, set HEADROOM_MODEL_LIMITS env var or "
            "add to ~/.headroom/models.json",
            provider_label,
            model,
            reason,
            f"{limit:,}",
        )
