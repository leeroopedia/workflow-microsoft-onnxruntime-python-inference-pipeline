"""
Inference execution and result processing.

Covers Steps 4–6 of the pipeline: preparing input data, executing inference
via ``session.run()``, and post-processing the output arrays.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import onnxruntime as ort

from src.inference.metadata import ModelMetadata, inspect_model_metadata

logger = logging.getLogger(__name__)

# Mapping from ONNX type strings to NumPy dtypes
_ONNX_TYPE_TO_NUMPY = {
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
    "tensor(double)": np.float64,
    "tensor(int32)": np.int32,
    "tensor(int64)": np.int64,
    "tensor(int8)": np.int8,
    "tensor(int16)": np.int16,
    "tensor(uint8)": np.uint8,
    "tensor(uint16)": np.uint16,
    "tensor(bool)": np.bool_,
    "tensor(string)": np.object_,
}


def prepare_inputs(
    metadata: ModelMetadata,
    data: dict[str, np.ndarray] | np.ndarray | None = None,
    batch_size: int = 1,
) -> dict[str, np.ndarray]:
    """Prepare input data for inference.

    If ``data`` is provided as a dictionary mapping input names to arrays, each
    array is cast to the expected dtype. If ``data`` is a single array and the
    model has exactly one input, it is mapped automatically. If ``data`` is None,
    random data matching the model schema is generated (useful for testing).

    Args:
        metadata: Model metadata from :func:`inspect_model_metadata`.
        data: Input data. Can be a dict mapping input names to arrays, a single
            array (when the model has one input), or None to generate random data.
        batch_size: Batch size used when generating random data for dynamic
            batch dimensions.

    Returns:
        A dictionary mapping input names to correctly typed NumPy arrays.

    Raises:
        ValueError: If a single array is provided but the model has multiple inputs.
        ValueError: If dict keys don't match expected input names.

    Example:
        >>> feeds = prepare_inputs(metadata, data={"input": my_array})
        >>> feeds = prepare_inputs(metadata)  # random data for testing
    """
    if data is None:
        logger.info("No input data provided — generating random data for testing")
        return _generate_random_inputs(metadata, batch_size)

    if isinstance(data, np.ndarray):
        if len(metadata.inputs) != 1:
            raise ValueError(
                f"A single array was provided, but the model has {len(metadata.inputs)} inputs. "
                "Provide a dict mapping input names to arrays."
            )
        data = {metadata.inputs[0].name: data}

    # Validate keys
    expected_names = {inp.name for inp in metadata.inputs}
    provided_names = set(data.keys())
    missing = expected_names - provided_names
    if missing:
        raise ValueError(f"Missing inputs: {missing}. Expected: {expected_names}")

    # Cast to expected dtypes
    feeds: dict[str, np.ndarray] = {}
    for inp in metadata.inputs:
        arr = data[inp.name]
        expected_dtype = _ONNX_TYPE_TO_NUMPY.get(inp.type, np.float32)
        if arr.dtype != expected_dtype:
            logger.debug(
                "Casting input '%s' from %s to %s", inp.name, arr.dtype, expected_dtype
            )
            arr = arr.astype(expected_dtype)
        feeds[inp.name] = arr

    return feeds


def _generate_random_inputs(
    metadata: ModelMetadata, batch_size: int = 1
) -> dict[str, np.ndarray]:
    """Generate random input arrays matching the model's expected schema."""
    feeds: dict[str, np.ndarray] = {}
    for inp in metadata.inputs:
        dtype = _ONNX_TYPE_TO_NUMPY.get(inp.type, np.float32)
        shape = _resolve_shape(inp.shape, batch_size)
        logger.debug("Generating random input '%s': shape=%s dtype=%s", inp.name, shape, dtype)

        if dtype == np.bool_:
            feeds[inp.name] = np.random.choice([True, False], size=shape).astype(dtype)
        elif np.issubdtype(dtype, np.integer):
            feeds[inp.name] = np.random.randint(0, 100, size=shape).astype(dtype)
        else:
            feeds[inp.name] = np.random.random(shape).astype(dtype)

    return feeds


def _resolve_shape(shape: list[int | str | None], batch_size: int) -> tuple[int, ...]:
    """Resolve dynamic dimensions (None or strings) to concrete values."""
    resolved = []
    for dim in shape:
        if dim is None or isinstance(dim, str):
            resolved.append(batch_size)
        else:
            resolved.append(int(dim))
    return tuple(resolved)


def run_inference(
    session: ort.InferenceSession,
    feeds: dict[str, np.ndarray],
    output_names: list[str] | None = None,
) -> list[np.ndarray]:
    """Execute inference on the ONNX model.

    Corresponds to Step 5 (Execute Inference) of the pipeline. Calls
    ``session.run()`` with the provided input feed dictionary.

    Args:
        session: An initialized ONNX Runtime InferenceSession.
        feeds: Dictionary mapping input names to NumPy arrays.
        output_names: Specific output names to retrieve. Pass None to get all.

    Returns:
        A list of NumPy arrays, one per requested output.

    Example:
        >>> results = run_inference(session, feeds)
        >>> predictions = results[0]
    """
    logger.info(
        "Running inference with %d input(s), requesting %s output(s)",
        len(feeds),
        len(output_names) if output_names else "all",
    )

    results = session.run(output_names, feeds)

    logger.info("Inference completed — received %d output(s)", len(results))
    for i, result in enumerate(results):
        if isinstance(result, np.ndarray):
            logger.debug("  Output[%d]: shape=%s dtype=%s", i, result.shape, result.dtype)
        else:
            logger.debug("  Output[%d]: type=%s", i, type(result).__name__)

    return results


def process_results(
    results: list[Any],
    task: str = "raw",
) -> dict[str, Any]:
    """Post-process inference outputs based on the task type.

    Corresponds to Step 6 (Process Results) of the pipeline.

    Args:
        results: Raw output list from :func:`run_inference`.
        task: Post-processing strategy. Options:

            - ``"raw"``: Return outputs as-is in a dict.
            - ``"classification"``: Apply argmax to the first output and
              return predicted class indices and probabilities.
            - ``"regression"``: Return the first output as predictions.

    Returns:
        A dictionary with processed results. Keys depend on the task type.

    Example:
        >>> processed = process_results(results, task="classification")
        >>> print(processed["predicted_classes"])
        [0, 2, 1]
    """
    if task == "classification":
        logits = results[0]
        if isinstance(logits, np.ndarray) and logits.ndim >= 2:
            predicted_classes = np.argmax(logits, axis=-1)
            # Softmax for probabilities
            exp_logits = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
            probabilities = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
            return {
                "predicted_classes": predicted_classes,
                "probabilities": probabilities,
                "raw_logits": logits,
            }
        return {"predicted_classes": logits, "raw_logits": logits}

    elif task == "regression":
        return {"predictions": results[0]}

    else:
        return {f"output_{i}": output for i, output in enumerate(results)}
