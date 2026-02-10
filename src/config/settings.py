"""
Pipeline configuration management.

Loads and validates configuration from YAML files or provides sensible defaults
for the ONNX Runtime inference pipeline.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class SessionConfig:
    """Configuration for ONNX Runtime session options."""

    graph_optimization_level: str = "ORT_ENABLE_ALL"
    enable_profiling: bool = False
    intra_op_num_threads: int = 0
    inter_op_num_threads: int = 0
    execution_mode: str = "ORT_SEQUENTIAL"
    log_severity_level: int = 2


@dataclass
class ProviderConfig:
    """Configuration for execution providers."""

    providers: list[str] = field(default_factory=lambda: ["CPUExecutionProvider"])


@dataclass
class PipelineConfig:
    """Top-level configuration for the inference pipeline.

    Attributes:
        model_path: Path to the ONNX model file.
        session: Session-level options (optimization, threading, profiling).
        provider: Execution provider configuration.
        output_names: Specific output names to retrieve, or None for all.
    """

    model_path: str = ""
    session: SessionConfig = field(default_factory=SessionConfig)
    provider: ProviderConfig = field(default_factory=ProviderConfig)
    output_names: list[str] | None = None

    def validate(self) -> None:
        """Validate configuration values.

        Raises:
            ValueError: If model_path is empty or the file does not exist.
        """
        if not self.model_path:
            raise ValueError("model_path must be specified")
        if not Path(self.model_path).exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")

        valid_opt_levels = {
            "ORT_DISABLE_ALL",
            "ORT_ENABLE_BASIC",
            "ORT_ENABLE_EXTENDED",
            "ORT_ENABLE_ALL",
        }
        if self.session.graph_optimization_level not in valid_opt_levels:
            raise ValueError(
                f"Invalid graph_optimization_level: {self.session.graph_optimization_level}. "
                f"Must be one of {valid_opt_levels}"
            )


def load_config(config_path: str | Path | None = None, **overrides: Any) -> PipelineConfig:
    """Load pipeline configuration from a YAML file with optional overrides.

    Args:
        config_path: Path to a YAML configuration file. If None, returns defaults.
        **overrides: Key-value overrides applied on top of the loaded config.
            Supports dot-notation for nested keys (e.g., ``session.enable_profiling=True``).

    Returns:
        A fully populated PipelineConfig instance.
    """
    config = PipelineConfig()

    if config_path is not None:
        config_path = Path(config_path)
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")

        try:
            import yaml  # noqa: PLC0415
        except ImportError:
            raise ImportError(
                "PyYAML is required to load YAML config files. "
                "Install it with: pip install pyyaml"
            )

        with open(config_path) as f:
            data = yaml.safe_load(f) or {}

        config = _dict_to_config(data)
        logger.info("Loaded configuration from %s", config_path)

    # Apply overrides
    for key, value in overrides.items():
        _set_nested_attr(config, key, value)

    return config


def _dict_to_config(data: dict[str, Any]) -> PipelineConfig:
    """Convert a dictionary to a PipelineConfig, handling nested sections."""
    session_data = data.get("session", {})
    provider_data = data.get("provider", {})

    session_cfg = SessionConfig(**{
        k: v for k, v in session_data.items() if k in SessionConfig.__dataclass_fields__
    })
    provider_cfg = ProviderConfig(**{
        k: v for k, v in provider_data.items() if k in ProviderConfig.__dataclass_fields__
    })

    return PipelineConfig(
        model_path=data.get("model_path", ""),
        session=session_cfg,
        provider=provider_cfg,
        output_names=data.get("output_names"),
    )


def _set_nested_attr(obj: Any, key: str, value: Any) -> None:
    """Set a nested attribute using dot-notation (e.g., 'session.enable_profiling')."""
    parts = key.split(".")
    for part in parts[:-1]:
        obj = getattr(obj, part)
    setattr(obj, parts[-1], value)
