"""
Tests for the ONNX Runtime Python Inference Pipeline.

These tests use a small ONNX model generated with the onnx library to validate
the end-to-end pipeline without requiring external model files.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config.settings import PipelineConfig, SessionConfig, load_config
from src.inference.metadata import ModelMetadata, TensorInfo, inspect_model_metadata
from src.inference.predictor import prepare_inputs, process_results, run_inference


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def simple_model_path(tmp_path: Path) -> str:
    """Create a minimal ONNX model (Sigmoid) for testing."""
    try:
        import onnx
        from onnx import TensorProto, helper
    except ImportError:
        pytest.skip("onnx package required for test model generation")

    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [None, 4])
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [None, 4])

    sigmoid_node = helper.make_node("Sigmoid", inputs=["X"], outputs=["Y"])
    graph = helper.make_graph([sigmoid_node], "test_sigmoid", [X], [Y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8

    model_path = tmp_path / "test_sigmoid.onnx"
    onnx.save(model, str(model_path))
    return str(model_path)


@pytest.fixture
def metadata() -> ModelMetadata:
    """Create sample metadata for testing prepare_inputs and process_results."""
    return ModelMetadata(
        inputs=[TensorInfo(name="X", shape=[None, 4], type="tensor(float)")],
        outputs=[TensorInfo(name="Y", shape=[None, 4], type="tensor(float)")],
    )


# ---------------------------------------------------------------------------
# Config tests
# ---------------------------------------------------------------------------


class TestConfig:
    def test_default_config(self):
        config = PipelineConfig()
        assert config.session.graph_optimization_level == "ORT_ENABLE_ALL"
        assert config.provider.providers == ["CPUExecutionProvider"]

    def test_config_validation_empty_model(self):
        config = PipelineConfig()
        with pytest.raises(ValueError, match="model_path must be specified"):
            config.validate()

    def test_config_validation_missing_file(self, tmp_path: Path):
        config = PipelineConfig(model_path=str(tmp_path / "nonexistent.onnx"))
        with pytest.raises(FileNotFoundError):
            config.validate()

    def test_config_from_yaml(self, tmp_path: Path):
        yaml_content = """
model_path: "test.onnx"
session:
  graph_optimization_level: "ORT_ENABLE_BASIC"
  enable_profiling: true
provider:
  providers:
    - "CPUExecutionProvider"
"""
        config_file = tmp_path / "config.yaml"
        config_file.write_text(yaml_content)
        config = load_config(config_file)
        assert config.session.graph_optimization_level == "ORT_ENABLE_BASIC"
        assert config.session.enable_profiling is True


# ---------------------------------------------------------------------------
# Metadata tests
# ---------------------------------------------------------------------------


class TestMetadata:
    def test_inspect_metadata(self, simple_model_path: str):
        import onnxruntime as ort

        session = ort.InferenceSession(simple_model_path, providers=["CPUExecutionProvider"])
        metadata = inspect_model_metadata(session)

        assert len(metadata.inputs) == 1
        assert len(metadata.outputs) == 1
        assert metadata.inputs[0].name == "X"
        assert metadata.outputs[0].name == "Y"
        assert metadata.inputs[0].type == "tensor(float)"

    def test_input_output_names(self, metadata: ModelMetadata):
        assert metadata.input_names() == ["X"]
        assert metadata.output_names() == ["Y"]

    def test_summary(self, metadata: ModelMetadata):
        summary = metadata.summary()
        assert "X" in summary
        assert "Y" in summary


# ---------------------------------------------------------------------------
# Predictor tests
# ---------------------------------------------------------------------------


class TestPredictor:
    def test_prepare_inputs_random(self, metadata: ModelMetadata):
        feeds = prepare_inputs(metadata, batch_size=2)
        assert "X" in feeds
        assert feeds["X"].shape == (2, 4)
        assert feeds["X"].dtype == np.float32

    def test_prepare_inputs_with_data(self, metadata: ModelMetadata):
        data = {"X": np.ones((3, 4), dtype=np.float64)}
        feeds = prepare_inputs(metadata, data=data)
        assert feeds["X"].dtype == np.float32  # should be cast

    def test_prepare_inputs_single_array(self, metadata: ModelMetadata):
        data = np.ones((1, 4), dtype=np.float32)
        feeds = prepare_inputs(metadata, data=data)
        assert "X" in feeds

    def test_prepare_inputs_missing_key(self, metadata: ModelMetadata):
        with pytest.raises(ValueError, match="Missing inputs"):
            prepare_inputs(metadata, data={"wrong_name": np.zeros((1, 4))})

    def test_process_results_raw(self):
        results = [np.array([1.0, 2.0, 3.0])]
        processed = process_results(results, task="raw")
        assert "output_0" in processed

    def test_process_results_classification(self):
        logits = np.array([[1.0, 3.0, 2.0], [0.5, 0.1, 0.4]])
        results = [logits]
        processed = process_results(results, task="classification")
        assert "predicted_classes" in processed
        assert "probabilities" in processed
        np.testing.assert_array_equal(processed["predicted_classes"], [1, 0])

    def test_process_results_regression(self):
        preds = np.array([1.5, 2.5, 3.5])
        processed = process_results([preds], task="regression")
        np.testing.assert_array_equal(processed["predictions"], preds)


# ---------------------------------------------------------------------------
# End-to-end tests
# ---------------------------------------------------------------------------


class TestEndToEnd:
    def test_full_pipeline(self, simple_model_path: str):
        import onnxruntime as ort

        config = PipelineConfig(model_path=simple_model_path)
        from src.inference.session import create_session

        session = create_session(config)
        metadata = inspect_model_metadata(session)

        feeds = prepare_inputs(metadata, batch_size=2)
        results = run_inference(session, feeds)

        assert len(results) == 1
        assert results[0].shape == (2, 4)
        # Sigmoid output should be in [0, 1]
        assert np.all(results[0] >= 0) and np.all(results[0] <= 1)
