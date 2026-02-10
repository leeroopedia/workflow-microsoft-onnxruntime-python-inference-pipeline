"""
Session management for ONNX Runtime inference.

Handles creation and configuration of SessionOptions and InferenceSession objects,
including graph optimization levels, threading, profiling, and execution providers.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import onnxruntime as ort

from src.config.settings import PipelineConfig, SessionConfig

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

# Mapping from string names to onnxruntime GraphOptimizationLevel enum values
_OPT_LEVEL_MAP = {
    "ORT_DISABLE_ALL": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
    "ORT_ENABLE_BASIC": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
    "ORT_ENABLE_EXTENDED": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
    "ORT_ENABLE_ALL": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
}

_EXECUTION_MODE_MAP = {
    "ORT_SEQUENTIAL": ort.ExecutionMode.ORT_SEQUENTIAL,
    "ORT_PARALLEL": ort.ExecutionMode.ORT_PARALLEL,
}


def create_session_options(session_config: SessionConfig | None = None) -> ort.SessionOptions:
    """Create and configure ONNX Runtime SessionOptions.

    Args:
        session_config: Configuration for session options. Uses defaults if None.

    Returns:
        A configured SessionOptions instance.

    Example:
        >>> from src.config.settings import SessionConfig
        >>> opts = create_session_options(SessionConfig(enable_profiling=True))
        >>> opts.enable_profiling
        True
    """
    if session_config is None:
        session_config = SessionConfig()

    options = ort.SessionOptions()

    # Graph optimization level
    opt_level = _OPT_LEVEL_MAP.get(session_config.graph_optimization_level)
    if opt_level is None:
        logger.warning(
            "Unknown optimization level '%s', defaulting to ORT_ENABLE_ALL",
            session_config.graph_optimization_level,
        )
        opt_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.graph_optimization_level = opt_level
    logger.info("Graph optimization level: %s", session_config.graph_optimization_level)

    # Profiling
    options.enable_profiling = session_config.enable_profiling
    if session_config.enable_profiling:
        logger.info("Profiling enabled — results will be written after session.end_profiling()")

    # Threading
    if session_config.intra_op_num_threads > 0:
        options.intra_op_num_threads = session_config.intra_op_num_threads
        logger.info("Intra-op threads: %d", session_config.intra_op_num_threads)

    if session_config.inter_op_num_threads > 0:
        options.inter_op_num_threads = session_config.inter_op_num_threads
        logger.info("Inter-op threads: %d", session_config.inter_op_num_threads)

    # Execution mode
    exec_mode = _EXECUTION_MODE_MAP.get(session_config.execution_mode)
    if exec_mode is not None:
        options.execution_mode = exec_mode

    # Log severity
    options.log_severity_level = session_config.log_severity_level

    return options


def create_session(config: PipelineConfig) -> ort.InferenceSession:
    """Create an ONNX Runtime InferenceSession from a PipelineConfig.

    This is the primary entry point for Step 1 (Configure Session Options) and
    Step 2 (Create Inference Session) of the inference pipeline.

    Args:
        config: Pipeline configuration containing model path, session options,
            and provider preferences.

    Returns:
        A ready-to-use InferenceSession.

    Raises:
        FileNotFoundError: If the model file does not exist.
        onnxruntime.capi.onnxruntime_pybind11_state.InvalidArgument: If the model is invalid.

    Example:
        >>> from src.config.settings import PipelineConfig
        >>> config = PipelineConfig(model_path="model.onnx")
        >>> session = create_session(config)
    """
    config.validate()

    logger.info("Loading model from: %s", config.model_path)
    options = create_session_options(config.session)

    # Resolve providers — fall back to available providers if requested ones aren't present
    requested_providers = config.provider.providers
    available_providers = ort.get_available_providers()

    providers = [p for p in requested_providers if p in available_providers]
    if not providers:
        providers = available_providers
        logger.warning(
            "None of the requested providers %s are available. Using: %s",
            requested_providers,
            providers,
        )
    else:
        logger.info("Using execution providers: %s", providers)

    session = ort.InferenceSession(
        config.model_path,
        sess_options=options,
        providers=providers,
    )
    logger.info("InferenceSession created successfully")

    return session
