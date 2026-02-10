#!/usr/bin/env python3
"""
Basic inference example using ONNX Runtime.

Demonstrates the core 6-step pipeline:
  1. Configure session options
  2. Create inference session
  3. Inspect model metadata
  4. Prepare input data
  5. Execute inference
  6. Process results

This example uses the built-in sigmoid test model from the onnxruntime
datasets module.
"""

import numpy as np
import onnxruntime as ort
from onnxruntime.datasets import get_example


def main():
    # -------------------------------------------------------------------------
    # Step 1: Configure Session Options
    # -------------------------------------------------------------------------
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    # -------------------------------------------------------------------------
    # Step 2: Create Inference Session
    # -------------------------------------------------------------------------
    model_path = get_example("sigmoid.onnx")
    session = ort.InferenceSession(
        model_path,
        sess_options=options,
        providers=ort.get_available_providers(),
    )
    print(f"Model loaded: {model_path}")
    print(f"Providers: {session.get_providers()}")

    # -------------------------------------------------------------------------
    # Step 3: Inspect Model Metadata
    # -------------------------------------------------------------------------
    input_meta = session.get_inputs()[0]
    output_meta = session.get_outputs()[0]

    print(f"\nInput:  name={input_meta.name}, shape={input_meta.shape}, type={input_meta.type}")
    print(f"Output: name={output_meta.name}, shape={output_meta.shape}, type={output_meta.type}")

    # -------------------------------------------------------------------------
    # Step 4: Prepare Input Data
    # -------------------------------------------------------------------------
    input_data = np.random.random((3, 4, 5)).astype(np.float32)
    feeds = {input_meta.name: input_data}

    # -------------------------------------------------------------------------
    # Step 5: Execute Inference
    # -------------------------------------------------------------------------
    results = session.run([output_meta.name], feeds)

    # -------------------------------------------------------------------------
    # Step 6: Process Results
    # -------------------------------------------------------------------------
    output = results[0]
    print(f"\nInput shape:  {input_data.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output range: [{output.min():.4f}, {output.max():.4f}]")
    print(f"(Sigmoid outputs are always in [0, 1])")


if __name__ == "__main__":
    main()
