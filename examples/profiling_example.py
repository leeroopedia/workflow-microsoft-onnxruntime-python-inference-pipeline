#!/usr/bin/env python3
"""
Profiling example for ONNX Runtime inference.

Shows how to enable profiling, run inference, and inspect per-operator
timing data. This is useful for identifying performance bottlenecks in
your ONNX model.
"""

import json

import numpy as np
import onnxruntime as ort
from onnxruntime.datasets import get_example


def main():
    # Enable profiling via SessionOptions
    options = ort.SessionOptions()
    options.enable_profiling = True
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    model_path = get_example("sigmoid.onnx")
    session = ort.InferenceSession(
        model_path,
        sess_options=options,
        providers=ort.get_available_providers(),
    )

    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    # Run inference multiple times to get stable profiling data
    for i in range(10):
        x = np.random.random((3, 4, 5)).astype(np.float32)
        session.run([output_name], {input_name: x})

    # End profiling and get the output file
    profile_file = session.end_profiling()
    print(f"Profile written to: {profile_file}")

    # Load and display profiling results
    with open(profile_file) as f:
        profile_data = json.load(f)

    if isinstance(profile_data, list):
        events = profile_data
    else:
        events = profile_data.get("traceEvents", [])

    print(f"\nTotal events: {len(events)}")
    print(f"\n{'Event Name':<40} {'Duration (us)':>15}")
    print("-" * 57)

    for event in events:
        name = event.get("name", "")
        dur = event.get("dur", 0)
        if dur > 0:
            print(f"{name:<40} {dur:>15}")


if __name__ == "__main__":
    main()
