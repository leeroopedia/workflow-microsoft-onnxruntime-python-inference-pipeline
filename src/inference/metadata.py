"""
Model metadata inspection utilities.

Provides functions to query an InferenceSession for input/output names, shapes,
and types — corresponding to Step 3 (Inspect Model Metadata) of the pipeline.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import onnxruntime as ort

logger = logging.getLogger(__name__)


@dataclass
class TensorInfo:
    """Describes a single input or output tensor of an ONNX model.

    Attributes:
        name: The tensor name used in the model graph.
        shape: The tensor shape, where None indicates a dynamic dimension.
        type: The ONNX type string (e.g., ``tensor(float)``).
    """

    name: str
    shape: list[int | str | None]
    type: str

    def __repr__(self) -> str:
        return f"TensorInfo(name={self.name!r}, shape={self.shape}, type={self.type!r})"


@dataclass
class ModelMetadata:
    """Aggregated metadata for all model inputs and outputs.

    Attributes:
        inputs: List of TensorInfo for each model input.
        outputs: List of TensorInfo for each model output.
    """

    inputs: list[TensorInfo]
    outputs: list[TensorInfo]

    def input_names(self) -> list[str]:
        """Return a list of all input tensor names."""
        return [inp.name for inp in self.inputs]

    def output_names(self) -> list[str]:
        """Return a list of all output tensor names."""
        return [out.name for out in self.outputs]

    def summary(self) -> str:
        """Return a human-readable summary of the model interface."""
        lines = ["Model Metadata:"]
        lines.append("  Inputs:")
        for inp in self.inputs:
            lines.append(f"    - {inp.name}: shape={inp.shape}, type={inp.type}")
        lines.append("  Outputs:")
        for out in self.outputs:
            lines.append(f"    - {out.name}: shape={out.shape}, type={out.type}")
        return "\n".join(lines)


def _node_arg_to_tensor_info(node_arg: Any) -> TensorInfo:
    """Convert an onnxruntime NodeArg to a TensorInfo dataclass."""
    return TensorInfo(
        name=node_arg.name,
        shape=node_arg.shape,
        type=node_arg.type,
    )


def inspect_model_metadata(session: ort.InferenceSession) -> ModelMetadata:
    """Inspect the input and output metadata of a loaded ONNX model.

    Queries the InferenceSession for all input and output tensor names, shapes,
    and types. This information is needed to construct correctly shaped input
    data before running inference.

    Args:
        session: An initialized ONNX Runtime InferenceSession.

    Returns:
        A ModelMetadata instance containing input and output tensor descriptions.

    Example:
        >>> import onnxruntime as ort
        >>> session = ort.InferenceSession("model.onnx")
        >>> metadata = inspect_model_metadata(session)
        >>> print(metadata.input_names())
        ['input_0']
        >>> print(metadata.summary())
        Model Metadata:
          Inputs:
            - input_0: shape=[1, 3, 224, 224], type=tensor(float)
          Outputs:
            - output_0: shape=[1, 1000], type=tensor(float)
    """
    inputs = [_node_arg_to_tensor_info(inp) for inp in session.get_inputs()]
    outputs = [_node_arg_to_tensor_info(out) for out in session.get_outputs()]

    metadata = ModelMetadata(inputs=inputs, outputs=outputs)

    logger.info("Model has %d input(s) and %d output(s)", len(inputs), len(outputs))
    for inp in inputs:
        logger.debug("  Input: %s shape=%s type=%s", inp.name, inp.shape, inp.type)
    for out in outputs:
        logger.debug("  Output: %s shape=%s type=%s", out.name, out.shape, out.type)

    return metadata
