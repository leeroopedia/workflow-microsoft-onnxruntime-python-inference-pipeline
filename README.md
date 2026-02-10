# ONNX Runtime Python Inference Pipeline

> Load a pre-trained ONNX model and run inference predictions using the ONNX Runtime Python API.

## Overview

### What is this?

A structured, reusable pipeline for running inference on ONNX models using Microsoft's ONNX Runtime. It wraps the standard six-step inference process — configuring session options, loading the model, inspecting metadata, preparing inputs, executing inference, and processing results — into clean, composable Python modules.

### Why use this?

Running ONNX inference involves several steps that are easy to get wrong: mismatched input shapes, incorrect data types, provider misconfiguration, and missed optimization opportunities. This pipeline handles all of that behind well-tested functions so you can focus on your application logic rather than boilerplate.

### When to use this?

Use this when you have a model in ONNX format (exported from PyTorch, TensorFlow, scikit-learn, or any ONNX-compatible framework) and need to run inference in Python. It works for single predictions and batch processing, on both CPU and GPU.

**Example use cases:**

- Running a pre-trained image classification model on a batch of images
- Deploying a text model for real-time inference in a backend service
- Benchmarking model latency across different execution providers
- Profiling per-operator timing to identify bottlenecks

---

## Quick Start

### Prerequisites

- Python 3.10+
- An ONNX model file (`.onnx`)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-microsoft-onnxruntime-python-inference-pipeline.git
cd workflow-microsoft-onnxruntime-python-inference-pipeline
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run inference on a model (generates random input if none provided)
python scripts/run_inference.py --model path/to/model.onnx

# Run with a specific config file
python scripts/run_inference.py --model path/to/model.onnx --config config/default.yaml

# Run with GPU acceleration
python scripts/run_inference.py --model path/to/model.onnx --providers CUDAExecutionProvider CPUExecutionProvider

# Inspect model metadata without running inference
python scripts/inspect_model.py --model path/to/model.onnx

# Benchmark inference latency
python scripts/benchmark.py --model path/to/model.onnx --iterations 100
```

---

## Project Structure

```
workflow-microsoft-onnxruntime-python-inference-pipeline/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml           # Default CPU configuration
│   └── gpu.yaml               # GPU (CUDA) configuration
├── src/
│   ├── __init__.py
│   ├── config/
│   │   ├── __init__.py
│   │   └── settings.py        # Configuration dataclasses and YAML loader
│   ├── inference/
│   │   ├── __init__.py
│   │   ├── session.py         # SessionOptions and InferenceSession creation
│   │   ├── metadata.py        # Model input/output metadata inspection
│   │   └── predictor.py       # Input preparation, inference execution, result processing
│   └── utils/
│       ├── __init__.py
│       └── profiling.py       # Profiling data collection and summarization
├── scripts/
│   ├── run_inference.py       # Main entry point: full inference pipeline
│   ├── inspect_model.py       # Print model metadata and provider info
│   └── benchmark.py           # Latency and throughput benchmarking
├── examples/
│   ├── basic_inference.py     # Minimal self-contained example
│   └── profiling_example.py   # Profiling walkthrough
└── tests/
    ├── __init__.py
    └── test_pipeline.py       # Unit and integration tests
```

**Why this structure?** This is an inference/serving workflow, so the code is organized around the inference lifecycle: `config/` for runtime settings, `src/inference/` for the core pipeline stages, `src/utils/` for cross-cutting concerns like profiling, and `scripts/` for user-facing entry points. Each module maps to one or more of the six pipeline steps, making it straightforward to modify a single stage without touching the rest.

---

## Configuration

Configuration can be provided via YAML files, CLI arguments, or programmatically. CLI arguments override YAML values.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model_path` | Path to the ONNX model file | (required) |
| `session.graph_optimization_level` | Graph optimization: `ORT_DISABLE_ALL`, `ORT_ENABLE_BASIC`, `ORT_ENABLE_EXTENDED`, `ORT_ENABLE_ALL` | `ORT_ENABLE_ALL` |
| `session.enable_profiling` | Capture per-operator timing data | `false` |
| `session.intra_op_num_threads` | Threads for intra-op parallelism (0 = default) | `0` |
| `session.inter_op_num_threads` | Threads for inter-op parallelism (0 = default) | `0` |
| `provider.providers` | Execution providers in priority order | `["CPUExecutionProvider"]` |
| `output_names` | Specific outputs to retrieve (null = all) | `null` |

---

## Detailed Usage

### Step-by-Step Guide

The pipeline follows six sequential steps that mirror the ONNX Runtime inference API:

**Step 1 — Configure Session Options:** Set graph optimization level, threading, and profiling via `SessionOptions`. Higher optimization levels increase session creation time but reduce per-inference latency.

**Step 2 — Create Inference Session:** Load the ONNX model into an `InferenceSession` with the configured options and execution providers. The runtime places operators on the highest-priority available provider.

**Step 3 — Inspect Model Metadata:** Query `session.get_inputs()` and `session.get_outputs()` to get tensor names, shapes, and types. This tells you exactly what data the model expects.

**Step 4 — Prepare Input Data:** Construct NumPy arrays matching the model's schema. The `prepare_inputs()` function handles dtype casting and can generate random test data.

**Step 5 — Execute Inference:** Call `session.run()` with the input feed dictionary. Optionally specify which outputs to retrieve.

**Step 6 — Process Results:** Extract predictions from the output arrays. The `process_results()` function supports raw output, classification (argmax + softmax), and regression modes.

### Programmatic Usage

```python
from src.config.settings import PipelineConfig
from src.inference.session import create_session
from src.inference.metadata import inspect_model_metadata
from src.inference.predictor import prepare_inputs, run_inference, process_results

config = PipelineConfig(model_path="model.onnx")
session = create_session(config)
metadata = inspect_model_metadata(session)

feeds = prepare_inputs(metadata, data=my_numpy_array)
results = run_inference(session, feeds)
processed = process_results(results, task="classification")
print(processed["predicted_classes"])
```

### Advanced Options

```bash
# Classification post-processing (argmax + softmax)
python scripts/run_inference.py --model classifier.onnx --task classification

# Save output to file
python scripts/run_inference.py --model model.onnx --output results.npy

# Load input from file
python scripts/run_inference.py --model model.onnx --input data.npy

# Benchmark with profiling
python scripts/benchmark.py --model model.onnx --iterations 200 --warmup 20 --profile

# Generate random batched input
python scripts/run_inference.py --model model.onnx --batch-size 32
```

---

## Development

### Running Tests

```bash
pip install pytest onnx
pytest tests/ -v
```

### Code Style

The project uses type hints throughout and follows standard Python conventions. Run a linter with:

```bash
pip install ruff
ruff check src/ scripts/ tests/
```

---

## References

- [ONNX Runtime Documentation](https://onnxruntime.ai/docs/)
- [ONNX Runtime Python API Reference](https://onnxruntime.ai/docs/api/python/api_summary.html)
- [ONNX Runtime GitHub Repository](https://github.com/microsoft/onnxruntime)
- [ONNX Runtime Get Started with Python](https://onnxruntime.ai/docs/get-started/with-python.html)

---

## License

MIT License. See the [ONNX Runtime license](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) for the underlying runtime.
